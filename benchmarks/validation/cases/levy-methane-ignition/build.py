"""One constant-volume chemFoam reactor per measured shock: GRI-Mech 3.0, adiabatic."""
import sys; sys.path.insert(0, "..")
import os, re, shutil, subprocess
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import foamkit as fk

TUT = Path(os.environ["FOAM_TUTORIALS"]) / "combustion/chemFoam/gri"
MIX = {1: dict(CH4=.0364, O2=.0731, AR=.8905), 2: dict(CH4=.0224, O2=.154, N2=.528, AR=.296),
       3: dict(CH4=.04, O2=.06, N2=.9), 4: dict(CH4=.03, O2=.1499, N2=.8201)}

def reactor(d, mix, T, p, end, dtmax, tol):
    d = Path(d).resolve(); shutil.rmtree(d, ignore_errors=True)
    for s in ("constant", "system"):
        shutil.copytree("base/" + s, d / s)
    fk.write(d / "constant/initialConditions", "constantProperty volume; fractionBasis mole;\nfractions { %s }\np %g; T %g;\n"
             % (" ".join(f"{k} {v};" for k, v in mix.items()), p, T))
    fk.write(d / "constant/chemistryProperties", "chemistryType { solver ode; } chemistry on; initialChemicalTimeStep 1e-9;\nodeCoeffs { solver seulex; absTol 1e-14; relTol %g; }\n" % tol)
    fk.write(d / "system/controlDict", "application chemFoam; startFrom startTime; startTime 0; stopAt endTime; endTime %g; deltaT 1e-9; maxDeltaT %g; adjustTimeStep on;\nwriteControl adjustable; writeInterval 1e9; timeFormat general; timePrecision 10; runTimeModifiable no; DebugSwitches { SolverPerformance 0; }\n" % (end, dtmax))
    r = subprocess.run(["chemFoam"], cwd=d, stdout=subprocess.DEVNULL)
    if r.returncode:
        raise RuntimeError(f"chemFoam failed in {d}")
    a = np.loadtxt(d / "chemFoam.out", comments="#")
    shutil.rmtree(d)
    return a[:, 0], a[:, 2]

def delay(t, p):
    """Time where the tangent at the largest dp/dt meets the initial pressure, and the time of the largest dp/dt."""
    g = np.diff(p) / np.diff(t); i = int(np.argmax(g)); tm, pm = .5 * (t[i] + t[i + 1]), .5 * (p[i] + p[i + 1])
    return tm - (pm - p[0]) / g[i], tm, p.max() / p[0]

def one(a):
    key, m, T, p, tol, res = a
    # pass 1 locates the ignition, pass 2 resolves it with `res` steps
    for end in (5e-4, 3e-3, 2e-2, 2e-1):
        t, q = reactor(f"r{key}", MIX[m], T, p, end, end / 200, 1e-3)
        _, t0, rise = delay(t, q)
        if rise > 1.2 and t0 < 0.8 * end:
            break
    else:
        raise RuntimeError(f"no ignition within {end} s: {a}")
    t, q = reactor(f"r{key}", MIX[m], T, p, 1.6 * t0, t0 / res, tol)
    return delay(t, q) + (len(t),)

if __name__ == "__main__":
    shutil.copytree(TUT, "base", dirs_exist_ok=True)
    fk.sh("cd base && chemkinToFoam chemkin/chem.inp chemkin/therm.dat chemkin/transportProperties constant/reactions constant/thermo", "log.chemkin")
    ref = np.genfromtxt("reference/points.csv", delimiter=",", skip_header=4)
    if len(sys.argv) > 1:
        ref = ref[::30]
    n = len(ref)
    jobs = [(f"a{i}", int(r[0]), r[1], r[2], 1e-4, 500) for i, r in enumerate(ref)]
    jobs += [(f"b{i}", int(r[0]), r[1], r[2], 1e-6, 2000) for i, r in enumerate(ref) if i % 6 == 0]      # tolerance and step check
    pm = {m: np.mean(ref[ref[:, 0] == m, 2]) for m in MIX if (ref[:, 0] == m).any()}
    cur = [(m, T, pm[m]) for m in pm for T in np.linspace(ref[ref[:, 0] == m, 1].min(), ref[ref[:, 0] == m, 1].max(), 12)]
    jobs += [(f"c{i}", m, T, p, 1e-4, 500) for i, (m, T, p) in enumerate(cur)]
    with Pool(fk.CORES) as P:
        o = np.array(P.map(one, jobs, 1))
    fk.csv("out/points.csv", "mix,T_K,p_Pa,tau_us,tau_dpdt_us,p_rise", [ref[:, 0], ref[:, 1], ref[:, 2], o[:n, 0] * 1e6, o[:n, 1] * 1e6, o[:n, 2]])
    k = len([j for j in jobs if j[0][0] == "b"]); ib = np.arange(n)[::6]
    fk.csv("out/refined.csv", "mix,T_K,tau_us,tau_refined_us", [ref[ib, 0], ref[ib, 1], o[ib, 0] * 1e6, o[n:n + k, 0] * 1e6])
    c = np.array(cur); fk.csv("out/curve.csv", "mix,T_K,p_Pa,tau_us", [c[:, 0], c[:, 1], c[:, 2], o[n + k:, 0] * 1e6])
    fk.meta(reactors=len(jobs), species=53, reactions=325, refinement_max_change_pct=float(100 * np.max(np.abs(o[n:n + k, 0] / o[ib, 0] - 1))), solver_version="OpenFOAM v2512")
