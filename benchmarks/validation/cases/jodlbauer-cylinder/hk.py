"""Set-up shared by the heat-transfer cases (copied into each, so a case stands alone)."""
import os, sys, multiprocessing as mp
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import foamkit as fk


def _go(a):
    fn, name, job = a
    os.makedirs(f"run/{name}", exist_ok=True)
    os.chdir(f"run/{name}")
    try:
        return fn(*job)
    except BaseException as e:      # SystemExit in a Pool worker would hang the map
        raise RuntimeError(f"{name}: {e}")


def pool(fn, jobs: dict, n=None):
    """{name: args} -> {name: fn(*args)}, each in run/<name>, one core each, side by side."""
    with mp.get_context("fork").Pool(min(n or fk.CORES, len(jobs)), maxtasksperchild=1) as p:
        return dict(zip(jobs, p.map(_go, [(fn, k, v) for k, v in jobs.items()], chunksize=1)))


def ratio(n, first, length):
    """Last/first cell ratio for n geometric cells filling `length` from a first cell `first`."""
    lo, hi = 1e-9, 2.0
    f = lambda r: first * (n if abs(r - 1) < 1e-12 else (r**n - 1) / (r - 1))
    for _ in range(200):
        r = (lo + hi) / 2
        lo, hi = (r, hi) if f(r) < length else (lo, r)
    return r ** (n - 1)


def wall(patch, field="T"):
    """(centres, grad) on a patch at the latest time; the normal part of grad is the solver's own snGrad."""
    fk.write("system/wg", f"""type surfaces; libs (sampling); interpolationScheme cell; surfaceFormat raw;
writeControl writeTime; fields (grad({field})); surfaces {{ w {{ type patch; patches ({patch}); interpolate false; }} }}
""")
    fk.sh(f"rm -rf postProcessing/wg; postProcess -func 'grad({field})' -latestTime; postProcess -func wg -latestTime", "log.wg")
    f = next(Path("postProcessing/wg").rglob("*grad*"))
    a = np.loadtxt(f, comments="#", ndmin=2)
    return a[:, :3], a[:, 3:6]


def resid(log):
    """Last initial residuals, for out/meta.json."""
    return fk.final_residuals(log)


def scalar_fo(pr, prt=0.85):
    """Temperature as a passive scalar solved with the flow: Deff = nu/Pr + nut/Prt."""
    return (f"sT {{ type scalarTransport; libs (solverFunctionObjects); field T; alphaD {1/pr:.8g}; alphaDt {1/prt:.8g}; "
            "nCorr 0; bounded01 false; resetOnStartUp false; writeControl writeTime; }")


def mesh_note():
    """What checkMesh objected to, if anything (high aspect ratio is expected in wall layers)."""
    import re
    return re.findall(r"\*\*\*(.*)", Path("log.checkMesh").read_text())


def tight():
    """Krylov solves for the transport equations: symGaussSeidel leaves thin wall layers unconverged."""
    p = Path("system/fvSolution")
    p.write_text(p.read_text().replace("solver smoothSolver; smoother symGaussSeidel; tolerance 1e-11; relTol 0.05;",
                                       "solver PBiCGStab; preconditioner DILU; tolerance 1e-12; relTol 0.01;"))
