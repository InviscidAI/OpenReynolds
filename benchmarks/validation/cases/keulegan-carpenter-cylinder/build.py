import sys, json, re
import ogrid as A
from ogrid import fk, np
from pathlib import Path
RUNS = {9: (2.7, 8100), 8: (3.6, 10600), 7: (4.3, 12500), 5: (5.7, 16900), 4: (6.7, 19600), 2: (8.2, 23900), 1: (9.9, 29300), 10: (10.8, 22900), 16: (14.5, 19600), 21: (23.6, 18800), 26: (35.6, 20600)}
JOBS = [f"{r}_f" for r in (26, 21, 16, 10, 1, 2, 4, 5, 7, 8, 9)] + ["4_c", "4_m"]
G = {"c": .42, "m": .6, "f": .85}

def run(job):
    r, g = job.split("_"); f = G[g]; KC, Re = RUNS[int(r)]; nu = 1 / Re
    n, nj = 2 * int(100 * f), int(130 * f)
    th = np.linspace(0, -2 * np.pi, n, endpoint=False)
    circ = 0.5 * np.column_stack([np.cos(th), np.sin(th)])
    h0 = 8e-4 / f
    P = np.stack([circ * (1 + 2 * s) for s in A.geom_points(h0, 40.0, nj)], axis=1)
    fk.steady(); fk.control("pimpleFoam", 1, .1)
    A.write_mesh(P, wall="cyl")
    nc, ok = fk.cells(), fk.mesh_ok()
    em = {"sides": "type empty;"}; k0 = 1.5e-4; w0 = k0 / nu
    io = lambda v: f"type inletOutlet; inletValue uniform {v:g}; value uniform {v:g};"
    # the small uniform cross flow is only an initial disturbance: the outer boundary stays at rest
    fk.field("0/U", "[0 1 -1 0 0 0 0]", "uniform (0 0.05 0)", {**em, "far": "type inletOutlet; inletValue uniform (0 0 0); value uniform (0 0 0);", "cyl": "type movingWallVelocity; value uniform (0 0 0);"}, True)
    fk.field("0/p", "[0 2 -2 0 0 0 0]", "uniform 0", {**em, "far": "type fixedValue; value uniform 0;", "cyl": "type zeroGradient;"})
    fk.field("0/k", "[0 2 -2 0 0 0 0]", f"uniform {k0:g}", {**em, "far": io(k0), "cyl": "type fixedValue; value uniform 1e-14;"})
    fk.field("0/omega", "[0 0 -1 0 0 0 0]", f"uniform {w0:g}", {**em, "far": io(w0), "cyl": f"type omegaWallFunction; value uniform {w0:g};"})
    fk.field("0/nut", "[0 2 -1 0 0 0 0]", f"uniform {nu:g}", {**em, "far": f"type calculated; value uniform {nu:g};", "cyl": "type calculated; value uniform 0;"})
    fk.transport(nu); fk.turbulence("kOmegaSST")
    T, om = KC, 2 * np.pi / KC; amp = 1 / om
    cyc = 16 if KC < 12 else 8
    dt = min(.015, T / 800); dt = T / round(T / dt)
    # body displacement -A sin(om t): the fluid moves past it at U = cos(om t)
    fk.write("constant/dynamicMeshDict", f"dynamicFvMesh dynamicMotionSolverFvMesh; motionSolverLibs (fvMotionSolvers); motionSolver solidBody; solidBodyMotionFunction oscillatingLinearMotion; oscillatingLinearMotionCoeffs {{ amplitude ({-amp:.10g} 0 0); omega {om:.10g}; }}")
    fk.control("pimpleFoam", cyc * T, dt, write_every=cyc * T, functions=f"""fc {{ type forceCoeffs; libs (forces); patches (cyl); rho rhoInf; rhoInf 1; log false; writeControl timeStep; writeInterval 4;
 liftDir (0 1 0); dragDir (1 0 0); pitchAxis (0 0 1); CofR (0 0 0); magUInf 1; lRef 1; Aref {A.SPAN}; }}
 yp {{ type yPlus; libs (fieldFunctionObjects); writeControl timeStep; writeInterval {max(1, int(T / dt / 8))}; writeFields no; }}""")
    fk.write("system/fvSchemes", """ddtSchemes { default backward; } gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) Gauss linearUpwind grad(U); div(phi,k) Gauss limitedLinear 1; div(phi,omega) Gauss limitedLinear 1; div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; } interpolationSchemes { default linear; } snGradSchemes { default corrected; } wallDist { method meshWave; }""")
    fk.write("system/fvSolution", """solvers { p { solver GAMG; smoother DICGaussSeidel; tolerance 1e-6; relTol 0.02; } pFinal { $p; relTol 0.01; } "pcorr.*" { $p; relTol 0; tolerance 1e-5; }
 "(U|k|omega).*" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-9; relTol 0.01; } }
PIMPLE { nOuterCorrectors 2; nCorrectors 2; nNonOrthogonalCorrectors 0; correctPhi no; moveMeshOuterCorrectors no; checkMeshCourantNo no; }
relaxationFactors { equations { ".*" 1; } }""")
    log = fk.solve("pimpleFoam", parallel=False)
    fn = sorted(Path("postProcessing/fc").glob("*/coefficient*.dat"))[-1]
    names = [l for l in open(fn) if l.startswith("#")][-1][1:].split(); a = np.loadtxt(fn, comments="#")
    t, cx, cy = (a[:, names.index(c)] for c in ("Time", "Cd", "Cl"))
    Cd, Ca = [], []
    for c in range(cyc // 4, cyc):
        q = (t > c * T) & (t <= (c + 1) * T); w = om * t[q]
        d = np.gradient(w)
        Cd.append(3 / 4 * np.sum(cx[q] / 2 * np.cos(w) * d))                       # F/(rho U^2 D) = cx/2
        Ca.append(-2 * KC / np.pi**3 * np.sum(cx[q] / 2 * np.sin(w) * d))          # U' = -om sin
    q = t > (cyc - 3) * T
    i = np.where(q)[0][:: max(1, int(q.sum() / 400))]
    fk.csv(f"out/force_{job}.csv", "t_T,cx,cy", [t[i] / T, cx[i], cy[i]])
    yp = [float(l.split("max =")[1].split(",")[0]) for l in log.splitlines() if "patch cyl y+" in l]
    co = [float(x) for x in re.findall(r"Courant Number mean: [\d.e+-]+ max: ([\d.e+-]+)", log)]
    json.dump({"run": int(r), "g": g, "KC": KC, "Re": Re, "cells": nc, "ok": ok, "Cd": float(np.mean(Cd)), "Cm": float(1 + np.mean(Ca)), "Cd_cycle_std": float(np.std(Cd)), "Cm_cycle_std": float(np.std(Ca)), "cycles": len(Cd),
               "lift_rms": float(np.sqrt(np.mean(cy[t > cyc / 4 * T] ** 2))), "yplus_max": max(yp), "courant_max": max(co[20:]), "steps": len(co), "res": fk.final_residuals("log.pimpleFoam")}, open("r.json", "w"))

if sys.argv[1] == "list":
    print("\n".join(JOBS))
elif sys.argv[1] == "collect":
    import shutil
    R = {j: json.load(open(f"../w/{j}/r.json")) for j in JOBS}
    f = sorted((r for r in R.values() if r["g"] == "f"), key=lambda r: r["KC"])
    cols = ("run", "KC", "Re", "Cd", "Cm", "Cd_cycle_std", "Cm_cycle_std", "lift_rms")
    fk.csv("out/coeffs.csv", ",".join(cols), [[r[c] for r in f] for c in cols])
    g = [R[j] for j in ("4_c", "4_m", "4_f")]
    fk.csv("out/grid.csv", "cells,Cd,Cm", [[r[c] for r in g] for c in ("cells", "Cd", "Cm")])
    for r in (9, 1, 21):
        shutil.copy(f"../w/{r}_f/out/force_{r}_f.csv", "out/")
    fk.meta(cells=g[-1]["cells"], runs=R, solver_version="OpenFOAM v2512")
else:
    run(sys.argv[1])
