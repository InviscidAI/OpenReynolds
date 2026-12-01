"""One constant-volume chemFoam reactor per measured shock: the Marinov 1995 hydrogen mechanism shipped with OpenFOAM's h2 tutorial, adiabatic."""
import sys; sys.path.insert(0, "..")
import os, re, shutil, subprocess
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import foamkit as fk

TUT = Path(os.environ["FOAM_TUTORIALS"]) / "combustion/chemFoam/h2"
MIX = dict(H2=.2958, O2=.1479, N2=.5563)

def reactor(d, mix, T, p, end, dtmax, tol):
    d = Path(d).resolve(); shutil.rmtree(d, ignore_errors=True)
    for s in ("constant", "system", "chemkin"):
        shutil.copytree("base/" + s, d / s)
    fk.write(d / "constant/initialConditions", "constantProperty volume; fractionBasis mole;\nfractions { %s }\np %g; T %g;\n"
             % (" ".join(f"{k} {v};" for k, v in mix.items()), p, T))
    fk.write(d / "constant/chemistryProperties", "chemistryType { solver ode; } chemistry on; initialChemicalTimeStep 1e-9;\nodeCoeffs { solver rodas23; absTol 1e-12; relTol %g; }\n" % tol)
    fk.write(d / "system/controlDict", "application chemFoam; startFrom startTime; startTime 0; stopAt endTime; endTime %g; deltaT 1e-9; maxDeltaT %g; adjustTimeStep on;\nwriteControl adjustable; writeInterval 1e9; timeFormat general; timePrecision 10; runTimeModifiable no; DebugSwitches { SolverPerformance 0; }\n" % (end, dtmax))
    r = subprocess.run(["chemFoam"], cwd=d, stdout=subprocess.DEVNULL)
    if r.returncode:
        raise RuntimeError(f"chemFoam failed in {d}")
    a = np.loadtxt(d / "chemFoam.out", comments="#")
    shutil.rmtree(d)
    return a[:, 0], a[:, 2]

def delay(t, p):
    """Time of the largest dp/dt, and the pressure ratio reached."""
    keep = np.r_[True, np.diff(t) > 0]; t, p = t[keep], p[keep]
    g = np.diff(p) / np.diff(t); i = int(np.argmax(g))
    return .5 * (t[i] + t[i + 1]), p.max() / p[0]

def one(a):
    key, T, p, tol, res = a
    for end in (1e-4, 1e-3, 1e-2, 1e-1):
        t, q = reactor(f"r{key}", MIX, T, p, end, end / 400, 1e-3)
        t0, rise = delay(t, q)
        if rise > 1.5 and t0 < 0.7 * end:
            break
    else:
        raise RuntimeError(f"no ignition within {end} s: {a}")
    t, q = reactor(f"r{key}", MIX, T, p, 1.6 * t0, t0 / res, tol)
    return delay(t, q) + (T, p)

if __name__ == "__main__":
    shutil.copytree(TUT, "base", dirs_exist_ok=True)
    ref = np.genfromtxt("reference/points.csv", delimiter=",", skip_header=3)
    n = len(ref)
    jobs = [(f"a{i}", r[0], r[1], 1e-4, 500) for i, r in enumerate(ref)]
    jobs += [(f"b{i}", r[0], r[1], 1e-6, 2000) for i, r in enumerate(ref) if i % 4 == 0]      # tolerance and step check
    jobs += [(f"c{i}", T, 202650.0, 1e-4, 500) for i, T in enumerate(1000 / np.linspace(1000 / 1200, 1000 / 975, 20))]
    with Pool(fk.CORES) as P:
        o = np.array(P.map(one, jobs, 1))
    fk.csv("out/points.csv", "T_K,p_Pa,tau_us,p_rise", [ref[:, 0], ref[:, 1], o[:n, 0] * 1e6, o[:n, 1]])
    k = len([j for j in jobs if j[0][0] == "b"]); ib = np.arange(n)[::4]
    fk.csv("out/refined.csv", "T_K,tau_us,tau_refined_us", [ref[ib, 0], o[ib, 0] * 1e6, o[n:n + k, 0] * 1e6])
    c = o[n + k:]; fk.csv("out/curve.csv", "T_K,tau_us", [c[:, 2], c[:, 0] * 1e6])
    fk.meta(reactors=len(jobs), species=10, reactions=27, refinement_max_change_pct=float(100 * np.max(np.abs(o[n:n + k, 0] / o[ib, 0] - 1))), solver_version="OpenFOAM v2512")
