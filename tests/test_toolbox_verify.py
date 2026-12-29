"""`verify.py`: an answer without its evidence is refused, and by code rather than by taste.

The tests are about refusals, because that is the only thing this script is for. A check
nobody ran must not read as one that passed, a single mesh must never satisfy `grid`, and
a drag still drifting must not be settled because its residuals are small.

    python3 -m pytest tests/test_toolbox_verify.py -q
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

TOOLBOX = Path(__file__).resolve().parents[1] / "openreynolds" / "toolbox"


@pytest.fixture(scope="module")
def verify():
    pytest.importorskip("matplotlib")
    pytest.importorskip("numpy")
    spec = importlib.util.spec_from_file_location("toolbox_verify", TOOLBOX / "verify.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def case_with(tmp_path: Path, name: str, cells: int, values: list[float], continuity: float = 1e-6,
              laminar: bool = True) -> Path:
    """A finished laminar 2D case whose drag history is dictated here."""
    case = tmp_path / name
    for d in ("0", "100", "system", "constant/polyMesh", "postProcessing/forceCoeffs/0"):
        (case / d).mkdir(parents=True, exist_ok=True)
    (case / "system" / "controlDict").write_text(
        "FoamFile { object controlDict; }\napplication simpleFoam;\nstartTime 0;\nendTime 100;\ndeltaT 1;\n")
    (case / "constant" / "turbulenceProperties").write_text(
        "simulationType %s;\n" % ("laminar" if laminar else "RAS"))
    (case / "constant" / "polyMesh" / "boundary").write_text(
        "FoamFile { class polyBoundaryMesh; object boundary; }\n2\n(\n  body { type wall; nFaces 4; startFace 0; }\n"
        "  sides { type empty; nFaces 8; startFace 4; }\n)\n")
    (case / "log.checkMesh").write_text(
        f"Mesh stats\n    points:           100\n    faces:            400\n    cells:            {cells}\n\n"
        "Checking geometry...\n    Mesh non-orthogonality Max: 12 average: 3\n    Non-orthogonality check OK.\n"
        "    Max skewness = 0.5 OK.\n    Max aspect ratio = 3 OK.\n\nMesh OK.\n\nEnd\n")
    rows = "\n".join(f"{i + 1}\t{v:.10g}" for i, v in enumerate(values))
    (case / "postProcessing" / "forceCoeffs" / "0" / "coefficient.dat").write_text(f"# Time\tCd\n{rows}\n")
    log = ["Create mesh for time = 0", ""]
    for i in range(60):
        r = 1e-2 * 0.8 ** i
        log += [f"Time = {i + 1}",
                f"smoothSolver:  Solving for Ux, Initial residual = {r:g}, Final residual = 1e-09, No Iterations 3",
                f"GAMG:  Solving for p, Initial residual = {r:g}, Final residual = 1e-08, No Iterations 5",
                f"time step continuity errors : sum local = 1e-3, global = {continuity:g}, cumulative = 1e-9",
                "ExecutionTime = 1 s  ClockTime = 1 s", ""]
    (case / "log.simpleFoam").write_text("\n".join(log + ["End"]) + "\n")
    return case


def flat(value: float, n: int = 100) -> list[float]:
    return [value * (1 + 0.5 * math.exp(-i / 5)) for i in range(n)]


def status(found: dict, name: str) -> str:
    return next(c["status"] for c in found["checks"] if c["check"] == name)


def test_one_mesh_is_never_verified(verify, tmp_path):
    """The gap people rightly point at: nothing about a run on one mesh says how much of
    its answer is the mesh. It is NOT DONE, which is not a pass."""
    found = verify.verify([case_with(tmp_path, "a", 4000, flat(1.4))], "Cd")
    assert status(found, "grid") == verify.NOT_DONE
    assert "grid" in found["missing"] and not found["verified"]


def test_three_meshes_that_agree_pass_the_grid_check(verify, tmp_path):
    cases = [case_with(tmp_path, n, c, flat(v)) for n, c, v in
             (("fine", 16000, 1.400), ("medium", 4000, 1.404), ("coarse", 1000, 1.420))]
    found = verify.verify(cases, "Cd")
    assert status(found, "grid") == verify.PASS, found
    assert status(found, "settled") == verify.PASS and status(found, "conservation") == verify.PASS


def test_three_meshes_that_disagree_fail_it(verify, tmp_path):
    cases = [case_with(tmp_path, n, c, flat(v)) for n, c, v in
             (("fine", 16000, 1.40), ("medium", 4000, 1.90), ("coarse", 1000, 2.60))]
    assert status(verify.verify(cases, "Cd"), "grid") == verify.FAIL


def test_an_oscillating_ladder_is_judged_on_its_spread(verify, tmp_path):
    cases = [case_with(tmp_path, n, c, flat(v)) for n, c, v in
             (("fine", 16000, 1.40), ("medium", 4000, 1.80), ("coarse", 1000, 1.38))]
    found = verify.verify(cases, "Cd")
    assert status(found, "grid") == verify.FAIL
    assert "spread" in next(c["said"] for c in found["checks"] if c["check"] == "grid")


def test_the_same_mesh_twice_is_not_a_grid_study(verify, tmp_path):
    cases = [case_with(tmp_path, n, 4000, flat(1.4)) for n in ("a", "b")]
    assert status(verify.verify(cases, "Cd"), "grid") != verify.PASS


def test_a_drag_still_drifting_is_not_settled_however_small_the_residuals(verify, tmp_path):
    case = case_with(tmp_path, "a", 4000, [1.0 + 0.01 * i for i in range(100)])
    assert status(verify.verify([case], "Cd"), "settled") == verify.FAIL


def test_mass_that_does_not_close_fails(verify, tmp_path):
    case = case_with(tmp_path, "a", 4000, flat(1.4), continuity=0.2)
    assert status(verify.verify([case], "Cd"), "conservation") == verify.FAIL


@pytest.mark.parametrize("rank", ["", "[1] ", "[3] [2] "])
def test_a_crashed_run_is_not_a_solution_on_any_number_of_ranks(verify, tmp_path, rank):
    """Under MPI, OpenFOAM starts every line of the error with the rank that wrote it. A
    two-rank icoFoam that died at t = 0.2 of 0.5 passed `solution`; its serial twin failed."""
    case = case_with(tmp_path, "a", 4000, flat(1.4))
    log = case / "log.simpleFoam"
    log.write_text(log.read_text().replace(
        "End\n", f"{rank}--> FOAM FATAL ERROR: (openfoam-2512)\n{rank}value (0.2) greater than upper bound (0.2)\n"))
    assert status(verify.verify([case], "Cd"), "solution") == verify.FAIL


def test_a_mesh_checkmesh_fails_is_a_failure_and_aspect_ratio_alone_is_not(verify, tmp_path):
    case = case_with(tmp_path, "a", 4000, flat(1.4))
    log = case / "log.checkMesh"
    ok = log.read_text()
    log.write_text(ok.replace("Mesh OK.", " ***High aspect ratio cells found, Max aspect ratio: 5000\nFailed 1 mesh checks."))
    assert status(verify.verify([case], "Cd"), "mesh") == verify.PASS
    log.write_text(ok.replace("Mesh OK.", " ***Number of non-orthogonality errors: 12.\nFailed 1 mesh checks."))
    assert status(verify.verify([case], "Cd"), "mesh") == verify.FAIL
    (case / "constant/polyMesh/owner").write_text('FoamFile { note "nPoints:1  nCells:9999  nFaces:1"; }')
    assert status(verify.verify([case], "Cd"), "mesh") == verify.NOT_DONE
    log.unlink()
    assert status(verify.verify([case], "Cd"), "mesh") == verify.NOT_DONE


def test_a_turbulent_wall_nobody_measured_is_not_a_pass(verify, tmp_path):
    case = case_with(tmp_path, "a", 4000, flat(1.4), laminar=False)
    assert status(verify.verify([case], "Cd"), "walls") != verify.PASS


def test_a_case_with_no_quantity_named_cannot_settle_anything(verify, tmp_path):
    found = verify.verify([case_with(tmp_path, "a", 4000, flat(1.4))])
    assert status(found, "settled") == verify.NOT_DONE and not found["verified"]


def test_a_published_value_is_held_to_its_tolerance(verify, tmp_path):
    case = case_with(tmp_path, "a", 4000, flat(1.4))
    assert status(verify.verify([case], "Cd", published=1.39, within=5), "reference") == verify.PASS
    assert status(verify.verify([case], "Cd", published=2.0, within=5), "reference") == verify.FAIL


def test_the_exit_code_is_the_answer_and_the_record_says_why(verify, tmp_path, capsys):
    case = case_with(tmp_path, "a", 4000, flat(1.4))
    out = tmp_path / "v.json"
    assert verify.main([str(case), "--quantity", "Cd", "--json", str(out)]) == 1
    assert "not verified: " in capsys.readouterr().out
    assert "grid" in json.loads(out.read_text())["missing"]
    assert verify.main([str(case), "--quantity", "Cd", "--require", "settled,conservation"]) == 0
    assert verify.main([str(case), "--require", "vibes"]) == 2
    assert verify.main([str(tmp_path / "nowhere")]) == 2


def test_the_command_runs_the_same_script(tmp_path):
    from click.testing import CliRunner

    from openreynolds.cli import main
    pytest.importorskip("matplotlib")
    case = case_with(tmp_path, "a", 4000, flat(1.4))
    r = CliRunner().invoke(main, ["verify", str(case), "--quantity", "Cd"])
    assert r.exit_code == 1 and "NOT DONE" in r.output and "grid" in r.output
