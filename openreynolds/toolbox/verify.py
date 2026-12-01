#!/usr/bin/env python3
"""Whether a finished case has the evidence an answer needs, judged by code.

    python3 verify.py FINE [MEDIUM COARSE ...] --quantity Cd
    python3 verify.py FINE MEDIUM COARSE --quantity Cd --reference 1.39 --within 5
    python3 verify.py CASE --quantity Cd --require solution,mesh,settled

The failure that matters in CFD is a run that finishes, looks right and is wrong, and a
picture does not catch it: a convincing contour plot of the wrong mesh is still
convincing. So nothing here looks at a picture, and no model is asked for an opinion. It
reads the case's own files and answers six questions, plus a seventh when there is a
published value to hold it to:

    solution      a time later than 0 was written, and the solver did not stop itself
    mesh          checkMesh passes this mesh (aspect ratio alone is named, not refused)
    walls         the y+ the run achieved is inside the range its wall treatment is for
    conservation  the last continuity error the solver printed is small
    settled       the quantity itself has stopped moving
    grid          the quantity on two or more meshes, with a discretisation band
    reference     the quantity against a published value (only with --reference)

**A check that was not done is not a pass.** One mesh gives `grid  NOT DONE`, and the exit
code is 1, which is the point: `openreynolds verify` in a CI job refuses an answer with no
mesh study behind it, whoever or whatever wrote the case. `--require` names the checks that
must pass; the default is all of them.

`settled` judges the quantity rather than the residuals on purpose. A steady solver on a
flow that sheds has residuals that plateau, and that plateau is the physics; a residual
that reached 1e-6 says nothing about a drag still drifting. The mean over the last tenth of
the history is compared with the tenth before it.

The instruments are the ones already here: explain.py, wall.py, log_digest.py and grid.py
each have one opinion and this has none of its own beyond the thresholds below, every one
of which is printed beside the number it was applied to.

Exit code: 0 when every required check passed, 1 when one did not, 2 when the case could
not be read. `--json` writes the same record for a machine.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import explain  # noqa: E402  (sibling scripts, not a package)
import grid  # noqa: E402
import log_digest  # noqa: E402
import results  # noqa: E402

PASS, FAIL, NOT_DONE = "pass", "FAIL", "NOT DONE"
CHECKS = ("solution", "mesh", "walls", "conservation", "settled", "grid")

CONTINUITY = 1e-3
"""The largest global (net) continuity error, as the solver prints it, that counts as closed."""
DRIFT_PCT = 1.0
"""How much the last tenth's mean may differ from the tenth before it."""
WINDOW = 10
"""The history is read in tenths."""
BAND_PCT = 5.0
"""The widest discretisation band (GCI, or the spread when the ladder oscillates)."""
REFINEMENT = 1.1
"""The least two meshes must differ in spacing to be two meshes: the same case listed
twice agrees with itself perfectly."""


def check(name: str, status: str, said: str) -> dict[str, str]:
    return {"check": name, "status": status, "said": " ".join(str(said).split())}


def _worst(name: str, notes: list[dict[str, str]]) -> dict[str, str]:
    """One check out of an instrument's notes. A caveat is not a pass: it is the
    instrument saying it could not settle the question."""
    for level, status in ((explain.STOP, FAIL), (explain.CAVEAT, NOT_DONE), (explain.CLEAR, PASS)):
        said = [n["said"] for n in notes if n["level"] == level]
        if said:
            return check(name, status, "; ".join(said))
    return check(name, NOT_DONE, "nothing in the case says")


def solution(case: Path, log: Path | None) -> dict[str, str]:
    written = explain.times(case)
    stopped = [n for n in explain.convergence(case, log)
               if n["level"] == explain.STOP] if log else [
        explain.note(explain.CAVEAT, "no solver log, so how the run ended is unknown")]
    return _worst("solution", written + stopped)


def mesh(case: Path) -> dict[str, str]:
    """checkMesh's own verdict. A failure of aspect ratio alone is what every boundary-layer
    mesh reports and is named rather than refused; any other failed check is a failure. A log
    from a different mesh is not evidence about this one."""
    log = case / "log.checkMesh"
    if not log.is_file():
        return check("mesh", NOT_DONE, "no log.checkMesh (checkMesh > log.checkMesh)")
    text = log.read_text(encoding="utf-8", errors="replace")
    cells = re.search(r"^\s*cells:\s+(\d+)", text, re.M)
    owner = case / "constant" / "polyMesh" / "owner"
    if owner.is_file() and cells:
        head = re.search(rb"nCells:\s*(\d+)", owner.read_bytes()[:2000])
        if head and int(head[1]) != int(cells[1]):
            return check("mesh", NOT_DONE, f"log.checkMesh describes {int(cells[1]):,} cells and the mesh has "
                                           f"{int(head[1]):,}: it is from another mesh")
    if re.search(r"^Mesh OK\.", text, re.M):
        return check("mesh", PASS, "checkMesh: Mesh OK")
    failed = [line.strip(" *") for line in text.splitlines() if line.strip().startswith("***")]
    if not failed:
        return check("mesh", NOT_DONE, "log.checkMesh holds no verdict")
    only_aspect = all("aspect ratio" in line.lower() for line in failed)
    return check("mesh", PASS if only_aspect else FAIL, "checkMesh: " + "; ".join(failed))


def walls(case: Path, laminar: bool) -> dict[str, str]:
    """The y+ the run achieved beside the range each wall condition is written for, as
    wall.py pairs them. Out of range is a failure here, where explain.py calls it a caveat:
    the question is whether the evidence is there, and it is there and it is against."""
    if laminar:
        return check("walls", PASS, "laminar: no wall treatment to be outside the range of")
    try:
        import wall  # noqa: PLC0415 - matplotlib at its module level, so loaded lazily
        rows = wall.findings(wall.measure(case))
    except Exception as exc:  # noqa: BLE001 - a case with no wall data is not a crash
        return check("walls", NOT_DONE, f"no achieved y+ could be read ({exc})")
    for statuses, mine in ((("fail", "warn"), FAIL), (("skipped",), NOT_DONE), (("ok",), PASS)):
        said = [explain._brief(f"{r.measured} -- {r.meaning}") for r in rows if r.status in statuses]
        if said:
            return check("walls", mine, "; ".join(said))
    return check("walls", NOT_DONE, "nothing in this case says what y+ the walls reached")


def is_laminar(case: Path) -> bool:
    for name in ("turbulenceProperties", "momentumTransport"):
        p = case / "constant" / name
        if p.is_file():
            words = p.read_text(encoding="utf-8", errors="replace").split()
            return any(a == "simulationType" and b.rstrip(";") == "laminar" for a, b in zip(words, words[1:]))
    return False


def conservation(log: Path | None) -> dict[str, str]:
    if log is None:
        return check("conservation", NOT_DONE, "no solver log")
    last = log_digest.digest(log).get("continuity")
    if not last:
        return check("conservation", NOT_DONE, f"{log.name} prints no continuity error")
    net = abs(last[1])
    return check("conservation", PASS if net <= CONTINUITY else FAIL,
                 f"last global continuity error {net:.3g}, limit {CONTINUITY:g}")


def settled(case: Path, quantity: str | None) -> dict[str, str]:
    if not quantity:
        return check("settled", NOT_DONE, "no --quantity, so nothing to watch")
    whole = grid.quantity_from_case(case, quantity)
    if whole["value"] is None:
        return check("settled", NOT_DONE, whole["note"])
    n = whole["rows"] // WINDOW
    if n < 5:
        return check("settled", NOT_DONE, f"{whole['rows']} rows of {quantity} are too few to tell")
    last = grid.quantity_from_case(case, quantity, n)["value"]
    before = 2 * grid.quantity_from_case(case, quantity, 2 * n)["value"] - last
    scale = max(abs(last), abs(before))
    drift = 0.0 if scale == 0 else 100 * abs(last - before) / scale
    return check("settled", PASS if drift <= DRIFT_PCT else FAIL,
                 f"{quantity} moved {drift:.2g}% between the last two tenths of {whole['rows']} rows, "
                 f"limit {DRIFT_PCT:g}%")


def rungs(cases: list[Path], quantity: str | None) -> tuple[list[dict[str, Any]], list[str]]:
    out, dropped = [], []
    for case in cases:
        count, where = grid.cells_from_case(case)
        dimension, route = grid.dimension_from_case(case)
        found = grid.quantity_from_case(case, quantity) if quantity else {"value": None, "note": "no --quantity"}
        if count is None or dimension is None or found["value"] is None:
            dropped.append(f"{case.name}: " + (where if count is None else route if dimension is None else found["note"]))
            continue
        n = max(1, found["rows"] // WINDOW)
        value = grid.quantity_from_case(case, quantity, n)["value"]
        out.append({"h": grid.representative_spacing(count, dimension), "value": value, "label": case.name,
                    "cells": count, "rows": found["rows"], "rows_averaged": n})
    return out, dropped


def grid_study(cases: list[Path], quantity: str | None) -> dict[str, str]:
    if len(cases) < 2:
        return check("grid", NOT_DONE, "one mesh was given, so how much of the answer is the mesh is unknown")
    found, dropped = rungs(cases, quantity)
    if len(found) < 2:
        return check("grid", NOT_DONE, "fewer than two meshes could be read: " + "; ".join(dropped))
    hs = sorted(g["h"] for g in found)
    if any(b / a < REFINEMENT for a, b in zip(hs, hs[1:])):
        return check("grid", NOT_DONE, "two of the meshes are within %g of each other in spacing, so they are one mesh: "
                     % REFINEMENT + ", ".join(f"{g['label']} {g['cells']:,} cells" for g in found))
    primary = grid.analyse(found)["primary"]
    kind = primary.get("convergence") or primary.get("mode")
    if kind == "no refinement":
        return check("grid", NOT_DONE, primary["note"])
    values = [g["value"] for g in found]
    band = primary.get("gci_fine_percent")
    how = "GCI"
    if band is None:
        # No order could be measured (an oscillating or unchanged ladder): the spread of
        # the values is the interval the ladder supports, and it is the honest band.
        scale = max(abs(v) for v in values)
        band, how = (100 * (max(values) - min(values)) / scale if scale else 0.0), "spread"
    said = (f"{quantity} on {len(found)} meshes, " + ", ".join(f"{g['cells']:,} cells {g['value']:.5g}" for g in
            sorted(found, key=lambda g: g["h"], reverse=True)) + f": {how} {band:.2g}%, limit {BAND_PCT:g}%")
    if dropped:
        said += "; not read: " + "; ".join(dropped)
    return check("grid", PASS if band <= BAND_PCT else FAIL, said)


def reference(case: Path, quantity: str | None, published: float, within: float) -> dict[str, str]:
    found = grid.quantity_from_case(case, quantity) if quantity else {"value": None, "note": "no --quantity"}
    if found["value"] is None:
        return check("reference", NOT_DONE, found["note"])
    value = grid.quantity_from_case(case, quantity, max(1, found["rows"] // WINDOW))["value"]
    off = 100 * (value - published) / abs(published)
    return check("reference", PASS if abs(off) <= within else FAIL,
                 f"{quantity} {value:.5g} against {published:.5g}, {off:+.2f}%, limit {within:g}%")


def verify(cases: list[Path], quantity: str | None = None, published: float | None = None,
           within: float = 5.0, required: tuple[str, ...] | None = None) -> dict[str, Any]:
    """The record. `cases[0]` is the answer; the rest are its grid study, in any order."""
    case = Path(cases[0])
    log = results.find_solver_log(case)
    log = Path(log) if log else None
    checks = [solution(case, log), mesh(case), walls(case, is_laminar(case)), conservation(log),
              settled(case, quantity), grid_study([Path(c) for c in cases], quantity)]
    names = CHECKS
    if published is not None:
        checks.append(reference(case, quantity, published, within))
        names += ("reference",)
    required = names if required is None else required
    missing = [c["check"] for c in checks if c["check"] in required and c["status"] != PASS]
    return {"case": str(case), "quantity": quantity, "checks": checks, "required": list(required),
            "missing": missing, "verified": not missing}


def report(found: dict[str, Any]) -> str:
    out = [f"verify {Path(found['case']).name}", ""]
    for c in found["checks"]:
        need = "" if c["check"] in found["required"] else "  (not required)"
        out.append(f"  {c['status']:<9} {c['check']:<13} {c['said']}{need}")
    out.append("")
    out.append("  verified: every required check passed" if found["verified"]
               else "  not verified: " + ", ".join(found["missing"]))
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", nargs="+", type=Path, help="the case, then the other meshes of its grid study")
    parser.add_argument("--quantity", help="the column in postProcessing the answer is read from, as grid.py takes it")
    parser.add_argument("--reference", type=float, help="a published value of the quantity")
    parser.add_argument("--within", type=float, default=5.0, help="how close to --reference, percent (default 5)")
    parser.add_argument("--require", help="comma-separated checks that must pass (default: all of them)")
    parser.add_argument("--json", type=Path, help="write the record here too")
    opts = parser.parse_args(argv)
    for case in opts.cases:
        if not case.is_dir():
            print(f"verify: {case} is not a directory", file=sys.stderr)
            return 2
    required = None
    if opts.require:
        required = tuple(r.strip() for r in opts.require.split(",") if r.strip())
        unknown = set(required) - set(CHECKS) - ({"reference"} if opts.reference is not None else set())
        if unknown:
            print("verify: no such check: " + ", ".join(sorted(unknown)), file=sys.stderr)
            return 2
    found = verify(opts.cases, opts.quantity, opts.reference, opts.within, required)
    print(report(found))
    if opts.json:
        opts.json.write_text(json.dumps(found, indent=2) + "\n", encoding="utf-8")
    return 0 if found["verified"] else 1


if __name__ == "__main__":
    sys.exit(main())
