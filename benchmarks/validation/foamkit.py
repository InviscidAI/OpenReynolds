"""In-image helpers for a case's build script: dictionaries, runs, sampling.

    import sys; sys.path.insert(0, "..")   # run.py packs this file beside the case
    import foamkit as fk

Nothing here knows about any case. It writes ordinary OpenFOAM dictionaries so that what
a case ran can be read off the disk, and it raises when a solver did not finish.
"""
from __future__ import annotations

import os, re, subprocess
from pathlib import Path

CORES = int(os.environ.get("CORES", "1"))

HEAD = "FoamFile {{ version 2.0; format ascii; class {cls}; object {obj}; }}\n"


def write(path, body: str, cls: str = "dictionary") -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(HEAD.format(cls=cls, obj=p.name) + body)


def field(path, dims: str, internal: str, patches: dict[str, str], vector: bool = False) -> None:
    """`patches` maps a patch name (or quoted regex) to the body of its entry."""
    b = "\n".join(f"  {k} {{ {v} }}" for k, v in patches.items())
    write(path, f"dimensions {dims};\ninternalField {internal};\nboundaryField {{\n{b}\n}}\n",
          "volVectorField" if vector else "volScalarField")


def sh(cmd: str, log: str | None = None, check: bool = True) -> str:
    """Run a command; its output goes to out/<log> tail and comes back as text."""
    # Straight to the log file, so a killed run still leaves the log it got as far as.
    path = log or "log.sh"
    with open(path, "w") as f:
        rc = subprocess.run(["bash", "-c", "set -o pipefail; " + cmd], stdout=f, stderr=subprocess.STDOUT).returncode
    out = Path(path).read_text(errors="replace")
    if check and (rc or "FOAM FATAL" in out):
        print(out[-6000:])
        raise SystemExit(f"failed ({rc}): {cmd}")
    return out


def solve(solver: str, parallel: bool | None = None, log: str | None = None) -> str:
    """Run a solver, decomposed over $CORES when that is more than one."""
    n = CORES
    if parallel is None:
        parallel = n > 1
    log = log or f"log.{solver.split()[0]}"
    if not parallel:
        return sh(solver, log)
    write("system/decomposeParDict", f"numberOfSubdomains {n};\nmethod scotch;\n")
    sh("rm -rf processor*; decomposePar -force", "log.decomposePar")
    out = sh(f"mpirun --allow-run-as-root --oversubscribe --bind-to none -np {n} {solver} -parallel", log)
    sh("reconstructPar -latestTime" if "Simple" in solver or "simple" in solver else "reconstructPar", "log.reconstructPar")
    return out


def cells() -> int:
    m = re.search(r"cells:\s+(\d+)", sh("checkMesh -constant", "log.checkMesh", check=False))
    return int(m.group(1)) if m else 0


def mesh_ok() -> bool:
    return "Mesh OK" in Path("log.checkMesh").read_text()


def final_residuals(log: str) -> dict[str, float]:
    """Last initial residual of every field in a solver log."""
    out = {}
    for m in re.finditer(r"Solving for (\w+), Initial residual = ([\d.eE+-]+)", Path(log).read_text()):
        out[m.group(1)] = float(m.group(2))
    return out


def turbulence(model: str = "kOmegaSST", sim: str = "RAS") -> None:
    if model == "laminar":
        write("constant/turbulenceProperties", "simulationType laminar;\n")
    else:
        write("constant/turbulenceProperties",
              f"simulationType {sim};\n{sim} {{ {sim}Model {model}; turbulence on; printCoeffs on; }}\n")


def transport(nu: float) -> None:
    write("constant/transportProperties", f"transportModel Newtonian;\nnu {nu:.8g};\n")


def control(app: str, end: float, dt: float = 1, write_every: float | None = None, functions: str = "",
            extra: str = "", write_control: str | None = None) -> None:
    w = write_every if write_every is not None else end
    wc = write_control or ("timeStep" if dt == 1 else "adjustableRunTime")
    write("system/controlDict", f"""application {app}; startFrom startTime; startTime 0; stopAt endTime;
endTime {end:g}; deltaT {dt:g}; writeControl {wc}; writeInterval {w:g}; purgeWrite 2;
writeFormat binary; writePrecision 10; timeFormat general; timePrecision 8; runTimeModifiable false;
{extra}
functions {{ {functions} }}
""")


STEADY_SCHEMES = """ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; limited cellLimited Gauss linear 1; grad(U) $limited; grad(k) $limited; grad(omega) $limited; }
divSchemes { default none;
  div(phi,U) bounded Gauss linearUpwind grad(U);
  div(phi,k) bounded Gauss linearUpwind grad(k); div(phi,omega) bounded Gauss linearUpwind grad(omega);
  div(phi,epsilon) bounded Gauss limitedLinear 1; div(phi,nuTilda) bounded Gauss limitedLinear 1;
  div(phi,T) bounded Gauss limitedLinear 1; div(phi,R) bounded Gauss limitedLinear 1;
  div(phi,gammaInt) bounded Gauss limitedLinear 1; div(phi,ReThetat) bounded Gauss limitedLinear 1;
  div((nuEff*dev2(T(grad(U))))) Gauss linear; div(nonlinearStress) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
wallDist { method meshWave; }
"""

STEADY_SOLUTION = """solvers {{
  p {{ solver GAMG; smoother GaussSeidel; tolerance 1e-9; relTol 0.05; }}
  "(U|k|omega|epsilon|nuTilda|T|gammaInt|ReThetat)" {{ solver smoothSolver; smoother symGaussSeidel; tolerance 1e-11; relTol 0.05; }}
}}
SIMPLE {{ nNonOrthogonalCorrectors {nonorth}; consistent yes; pRefCell 0; pRefValue 0;
  residualControl {{ p {tol:g}; U {tol:g}; "(k|omega|epsilon|nuTilda|T)" {tol:g}; }} }}
relaxationFactors {{ fields {{ p {rp}; }} equations {{ U {rU}; ".*" {rt}; }} }}
"""


def steady(tol: float = 1e-6, nonorth: int = 0, rp: float = 1.0, rU: float = 0.9, rt: float = 0.7) -> None:
    write("system/fvSchemes", STEADY_SCHEMES)
    write("system/fvSolution", STEADY_SOLUTION.format(tol=tol, nonorth=nonorth, rp=rp, rU=rU, rt=rt))


def sample_lines(name: str, lines: dict[str, tuple], fields: list[str], n: int = 400,
                 axis: str = "distance", solver: str = "simpleFoam", compressible: bool = False, interp: str = "cellPoint") -> dict:
    """Sample `fields` on straight lines at the latest time. Returns {line: rows} with
    columns = position (per `axis`: distance, x, y, z, xyz) then each field's components, in the order
    OpenFOAM's raw file carries them: scalars before vectors, whatever order was asked."""
    sets = "\n".join(
        f"  {k} {{ type uniform; axis {axis}; start ({' '.join(repr(float(v)) for v in a)}); end ({' '.join(repr(float(v)) for v in b)}); nPoints {n}; }}"
        for k, (a, b) in lines.items())
    write(f"system/{name}", f"""type sets; libs (sampling); interpolationScheme {interp}; setFormat raw;
writeControl writeTime; fields ({' '.join(fields)}); sets {{ {sets} }}
""")
    sh(f"postProcess -func {name} -latestTime", f"log.{name}")
    import numpy as np
    t = sorted((p for p in Path(f"postProcessing/{name}").iterdir()), key=lambda p: float(p.name))[-1]
    out = {}
    for k in lines:
        blocks = [np.loadtxt(f, comments="#", ndmin=2) for f in sorted(t.glob(f"{k}_*.xy")) or sorted(t.glob(f"{k}*"))]
        out[k] = blocks[0] if len(blocks) == 1 else np.hstack([blocks[0]] + [b[:, 1:] for b in blocks[1:]])
    return out


def wall_shear(patch: str, solver: str) -> "object":
    """(x, y, z, tau_x, tau_y, tau_z) on a patch at the latest time, as OpenFOAM's
    wallShearStress writes it: kinematic for an incompressible solver, and pointing
    AGAINST the flow (so cf = -tau_x/(0.5 U^2))."""
    import numpy as np
    write("system/surf", f"""type surfaces; libs (sampling); interpolationScheme cell; surfaceFormat raw;
writeControl writeTime; fields (wallShearStress); surfaces {{ {patch} {{ type patch; patches ({patch}); interpolate false; }} }}
""")
    sh(f"{solver} -postProcess -func wallShearStress -latestTime", "log.wss")
    sh("postProcess -func surf -latestTime", "log.surf")
    t = sorted(Path("postProcessing/surf").iterdir(), key=lambda p: float(p.name))[-1]
    f = next(t.glob(f"wallShearStress_{patch}*"), None) or next(t.glob(f"{patch}/*wallShearStress*"), None) or next(t.glob("*wallShear*"))
    a = np.loadtxt(f, comments="#", ndmin=2)
    return a[np.argsort(a[:, 0])]


def csv(path: str, header: str, cols) -> None:
    import numpy as np
    Path(path).parent.mkdir(exist_ok=True)
    np.savetxt(path, np.column_stack(cols), delimiter=",", header=header, comments="", fmt="%.7g")


def meta(**kw) -> None:
    """out/meta.json: cells, residuals, anything the grader or the page quotes."""
    import json
    Path("out").mkdir(exist_ok=True)
    Path("out/meta.json").write_text(json.dumps(kw, indent=1, sort_keys=True) + "\n")
