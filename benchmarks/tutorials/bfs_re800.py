#!/usr/bin/env python3
"""Gartling's backward-facing step at Re 800, written, measured and tabulated.

    python3 bfs_re800.py write CASE --cells 80     # the OpenFOAM case, 80 cells across H
    (cd CASE && blockMesh && simpleFoam)           # wherever there is an OpenFOAM
    python3 bfs_re800.py measure CASE              # the three positions, off the wall shear
    python3 bfs_re800.py table                     # the recorded grids and their limit

`bfs_re800.txt` beside this file is the same case as a prompt, and the one run of it on
record is a worked units failure: it solved Gartling's geometry scaled by two at the same
viscosity, so at Re 1600, never converged, and compared 6.42 step heights against 6.1
channel heights. Issue #205 asks for the case to be run again at Re 800 on the channel
height, and for the upper-wall bubble to be measured, which nothing here had done. This
is that run with no agent in it, so that the setup is a file and not a transcript.

the case, in Gartling's own normalisation

The downstream channel is `-0.5 <= y <= 0.5`, so its height `H` is 1 and it is the unit
of every length here. The inlet is the upper half of the left boundary, `0 < y <= 0.5`,
carrying `u = 24 y (0.5 - y)`: peak 1.5, mean over the opening exactly 1. The lower half
of the left boundary is the step face, so the step height is `H/2`. There is no inlet
channel; the parabola is imposed at the step. The channel is 30 `H` long. `Re = u_mean H
/ nu = 800` on the **downstream channel height**, so `nu = 1/800`.

That is his normalisation as his paper states it: p. 954 sets the downstream channel to
unit height `H`, the step to `H/2`, the length to `30 H` and `Re = u_avg H / nu`.
`README.md` beside this file quotes the pages. What this file adds is a run: on that
reading, three numbers of his come back together from one solve -- the lower-wall
reattachment and both ends of the upper-wall bubble.

what is measured, and by what

`measure` runs `openreynolds/toolbox/reattach.py` on each wall and reads the sign changes
of the wall shear it reports. Nothing is measured twice or by eye: the lower-wall number
is the downstream end of the longest reversed run on `lowerWall`, and the upper-wall
bubble is the one reversed run on `upperWall`. Positions are in `H`, and printed in step
heights beside it because that factor of two is what this case is kept for.

what `table` is

`bfs_re800.json` holds what `measure` printed on each grid that was run, with the
iteration count and the residuals the solve stopped at. `table` prints those rows and a
Richardson limit from the three finest, with the order it observed rather than an order
it assumed. The finest grid is the number to quote; the limit is there to show which way
the finest grid is still moving and by how much.

It runs no solver. `write` creates a directory, `measure` reads one, `table` reads the
record. The solver settings are the ones in the record, and they are ordinary: steady
`simpleFoam`, SIMPLEC, second-order upwind convection, linear everything else, a uniform
grid of square cells.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REATTACH = HERE.parents[1] / "openreynolds" / "toolbox" / "reattach.py"
RECORD = HERE / "bfs_re800.json"

CHANNEL_HEIGHT = 1.0
STEP_HEIGHT = 0.5
LENGTH = 30.0
MEAN_VELOCITY = 1.0
REYNOLDS = 800.0
VISCOSITY = MEAN_VELOCITY * CHANNEL_HEIGHT / REYNOLDS

GARTLING = {"lower_reattachment": 6.10, "upper_separation": 4.85, "upper_reattachment": 10.48}
"""Gartling (1990), *Int. J. Numer. Methods Fluids* **11**, 953-967, in channel heights,
read from the paper: Table II (p. 960), the lower-wall recirculation length L1 = 6.10 on
meshes D and E; Table III, the upper-wall separation point (4.85, 0.50) and reattachment
point (10.48, 0.50) on meshes C to E. x is measured from the step corner."""

QUANTITIES = (
    ("lower_reattachment", "lower wall, reattachment"),
    ("upper_separation", "upper wall, separation"),
    ("upper_reattachment", "upper wall, reattachment"),
)

HEADER = "FoamFile {{ version 2.0; format ascii; class {cls}; object {name}; }}\n"


def inlet_velocity(y: float) -> float:
    """Gartling's inlet profile: a parabola over `0 < y <= 0.5`, zero below it."""
    return 24.0 * y * (0.5 - y) if 0.0 < y <= 0.5 else 0.0


def grid(cells: int) -> tuple[int, int]:
    """`(nx, ny)` for square cells with `cells` of them across the channel height."""
    if cells < 4 or cells % 2:
        raise ValueError(
            f"{cells} cells across the channel: it has to be even, because the step "
            "corner is at mid-height and has to sit on a cell face, and at least 4")
    return round(LENGTH * cells / CHANNEL_HEIGHT), cells


def files(cells: int, iterations: int) -> dict[str, tuple[str, str]]:
    """The case as `{relative path: (class, body)}`. Two blocks, split at `y = 0`, so
    the left face of the upper one is the inlet and the left face of the lower one is
    the step: one block could not give the two halves of that boundary different names."""
    nx, ny = grid(cells)
    half, top, bottom = ny // 2, CHANNEL_HEIGHT / 2, -CHANNEL_HEIGHT / 2
    return {
        "system/blockMeshDict": ("dictionary", f"""
scale 1;
vertices (
    (0 {bottom} 0) ({LENGTH} {bottom} 0) ({LENGTH} 0 0) (0 0 0)
    (0 {bottom} 0.1) ({LENGTH} {bottom} 0.1) ({LENGTH} 0 0.1) (0 0 0.1)
    ({LENGTH} {top} 0) (0 {top} 0) ({LENGTH} {top} 0.1) (0 {top} 0.1)
);
blocks (
    hex (0 1 2 3 4 5 6 7) ({nx} {half} 1) simpleGrading (1 1 1)
    hex (3 2 8 9 7 6 10 11) ({nx} {half} 1) simpleGrading (1 1 1)
);
boundary (
    inlet {{ type patch; faces ((3 7 11 9)); }}
    step {{ type wall; faces ((0 4 7 3)); }}
    outlet {{ type patch; faces ((1 2 6 5) (2 8 10 6)); }}
    lowerWall {{ type wall; faces ((0 1 5 4)); }}
    upperWall {{ type wall; faces ((9 11 10 8)); }}
    frontAndBack {{ type empty; faces ((0 3 2 1) (3 9 8 2) (4 5 6 7) (7 6 10 11)); }}
);
"""),
        "0/U": ("volVectorField", """
dimensions [0 1 -1 0 0 0 0];
internalField uniform (0 0 0);
boundaryField {
    inlet {
        type exprFixedValue; value uniform (0 0 0);
        valueExpr "vector(24*pos().y()*(0.5-pos().y()), 0, 0)";
    }
    outlet { type zeroGradient; }
    "(step|lowerWall|upperWall)" { type noSlip; }
    frontAndBack { type empty; }
}
"""),
        "0/p": ("volScalarField", """
dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField {
    inlet { type zeroGradient; }
    outlet { type fixedValue; value uniform 0; }
    "(step|lowerWall|upperWall)" { type zeroGradient; }
    frontAndBack { type empty; }
}
"""),
        "constant/transportProperties": (
            "dictionary", f"\ntransportModel Newtonian;\nnu {VISCOSITY};\n"),
        "constant/turbulenceProperties": ("dictionary", "\nsimulationType laminar;\n"),
        "system/controlDict": ("dictionary", f"""
application simpleFoam;
startFrom latestTime; startTime 0; stopAt endTime; endTime {iterations};
deltaT 1; writeControl timeStep; writeInterval 1000; purgeWrite 3;
writeFormat ascii; writePrecision 10; timePrecision 6; runTimeModifiable true;
functions {{
    wallShearStress {{
        type wallShearStress; libs (fieldFunctionObjects);
        patches (lowerWall upperWall); writeControl writeTime;
    }}
}}
"""),
        "system/fvSchemes": ("dictionary", """
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes {
    default none;
    div(phi,U) bounded Gauss linearUpwind grad(U);
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
"""),
        "system/fvSolution": ("dictionary", """
solvers {
    p { solver GAMG; smoother GaussSeidel; tolerance 1e-10; relTol 0.01; }
    U { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-12; relTol 0.1; }
}
SIMPLE {
    consistent yes; nNonOrthogonalCorrectors 0;
    residualControl { p 2e-8; U 2e-8; }
}
relaxationFactors { equations { U 0.9; } fields { p 1; } }
"""),
    }


def write(case: Path, cells: int, iterations: int) -> tuple[int, int]:
    for relative, (cls, body) in files(cells, iterations).items():
        path = case / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(HEADER.format(cls=cls, name=path.name) + body, encoding="utf-8")
    return grid(cells)


def crossings(case: Path, patch: str) -> list[dict]:
    """The wall-shear sign changes `reattach.py` finds on `patch`, in channel heights."""
    done = subprocess.run(
        [sys.executable, str(REATTACH), str(case), "--patch", patch, "--json", "--no-stamp"],
        capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"reattach.py on {patch}: {done.stderr.strip() or done.stdout.strip()}")
    return json.loads(done.stdout)["result"]["crossings"]


def positions(lower: list[dict], upper: list[dict]) -> dict[str, float]:
    """The three numbers, from the two walls' sign changes.

    The lower wall's first reattachment past the corner is the primary one: the corner
    eddy at the foot of the step is a separation a few hundredths of `H` downstream of
    the face, and the reversed run that follows it is the bubble. The upper wall has
    one bubble and its two ends are both wanted. Anything else on either wall is a
    different flow from the one this file is about, and is refused rather than read."""
    lower_back = [c["x"] for c in lower if c["kind"] == "reattachment"]
    upper_off = [c["x"] for c in upper if c["kind"] == "separation"]
    upper_back = [c["x"] for c in upper if c["kind"] == "reattachment"]
    if len(lower_back) != 1 or len(upper_off) != 1 or len(upper_back) != 1:
        raise SystemExit(
            f"expected one reattachment on the lower wall and one bubble on the upper, "
            f"and found {len(lower_back)} and {len(upper_off)} to {len(upper_back)}: "
            "this is not the steady Re 800 solution, or it is not converged")
    return {"lower_reattachment": lower_back[0], "upper_separation": upper_off[0],
            "upper_reattachment": upper_back[0]}


def richardson(coarse: float, medium: float, fine: float, ratio: float = 2.0,
               ) -> tuple[float, float]:
    """`(limit, observed order)` from three grids refined by `ratio` each time.

    The order is the one the three numbers show, not one assumed for the scheme. Where
    the two differences have opposite signs or the second is not the smaller there is
    no order to observe, and that is an error rather than a limit."""
    first, second = medium - coarse, fine - medium
    if second == 0:
        return fine, math.inf
    if first / second <= 1:
        raise ValueError(
            f"{coarse}, {medium}, {fine} are not converging monotonically, so there is "
            "no observed order and no limit to extrapolate to")
    order = math.log(first / second) / math.log(ratio)
    return fine + second / (ratio ** order - 1), order


def _percent(value: float, reference: float) -> str:
    """Signed, to a tenth, and never `-0.0%`."""
    return f"{round(100 * (value / reference - 1), 1) + 0.0:+.1f}%"


def record() -> dict:
    return json.loads(RECORD.read_text(encoding="utf-8"))


def table() -> str:
    data = record()
    grids = sorted(data["grids"], key=lambda g: g["cells"])
    lines = [
        f"Re {REYNOLDS:.0f} on the channel height H, lengths in H "
        f"({data['solver']}, {data['schemes']})",
        "",
        "cells across H    cells   iterations   lower x_r   upper sep   upper x_r",
    ]
    for g in grids:
        lines.append(
            f"{g['cells']:>14}  {g['cells'] * g['cells'] * int(LENGTH):>7}   {g['iterations']:>10}   "
            f"{g['lower_reattachment']:>9.3f}   {g['upper_separation']:>9.3f}   "
            f"{g['upper_reattachment']:>9.3f}")
    finest = grids[-1]
    lines += ["", "against Gartling (1990), Tables II and III, finest grid and Richardson limit:"]
    for key, label in QUANTITIES:
        quoted = GARTLING[key]
        line = f"  {label:<26} {finest[key]:.3f}  ({_percent(finest[key], quoted)} on {quoted:.2f})"
        if len(grids) >= 3:
            limit, order = richardson(*(g[key] for g in grids[-3:]))
            line += f";  limit {limit:.3f} ({_percent(limit, quoted)}), observed order {order:.1f}"
        lines.append(line)
    lines.append(
        f"  lower reattachment in step heights: {finest['lower_reattachment'] / STEP_HEIGHT:.2f}, "
        f"against {GARTLING['lower_reattachment'] / STEP_HEIGHT:.1f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    writing = commands.add_parser("write", help="write the OpenFOAM case")
    writing.add_argument("case", type=Path)
    writing.add_argument("--cells", type=int, default=80,
                         help="cells across the channel height, even (default 80)")
    writing.add_argument("--iterations", type=int, default=100000,
                         help="the most the solve may take; it stops on its residuals")
    measuring = commands.add_parser("measure", help="read the three positions off a solved case")
    measuring.add_argument("case", type=Path)
    measuring.add_argument("--json", action="store_true")
    commands.add_parser("table", help="the recorded grids and their Richardson limit")
    args = parser.parse_args(argv)

    if args.command == "write":
        nx, ny = write(args.case, args.cells, args.iterations)
        print(f"{args.case}: {nx} x {ny} square cells of side {CHANNEL_HEIGHT / ny:g} H, "
              f"nu = {VISCOSITY:g}, Re = {REYNOLDS:.0f} on H.  blockMesh, then simpleFoam.")
    elif args.command == "measure":
        found = positions(crossings(args.case, "lowerWall"), crossings(args.case, "upperWall"))
        if args.json:
            print(json.dumps(found, indent=2))
        else:
            for key, label in QUANTITIES:
                print(f"{label:<26} {found[key]:.4f} H = {found[key] / STEP_HEIGHT:.4f} step "
                      f"heights   (Gartling, Tables II and III: {GARTLING[key]:.2f} H)")
    else:
        print(table())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
