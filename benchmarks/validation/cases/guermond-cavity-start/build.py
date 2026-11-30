"""Lid-driven cavity 1 x 1 x 2 started from rest at Re = 1000; half the span, symmetry at z = 0.
x runs with the lid (the paper's 1/2 - x), y up to the lid at y = 1/2."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, foamkit as fk
JOBS = ["32", "48", "72"]
a = sys.argv[1]
if a == "list":
    print("\n".join(JOBS))
elif a == "collect":
    import shutil
    R = [json.load(open(f"w/{j}/r.json")) for j in JOBS]
    fk.csv("out/grid.csv", "cells,u_min_t12,v_min_t12,v_max_t12", [[r[k] for r in R] for k in ("cells", "umin", "vmin", "vmax")])
    for p in fk.Path("w/72/out").glob("*.csv"): shutil.copy(p, "out/" + p.name)
    fk.meta(cells=R[-1]["cells"], mesh_ok=all(r["ok"] for r in R), max_courant=max(r["Co"] for r in R), solver_version="OpenFOAM v2512", dt=R[-1]["dt"])
else:
    N = int(a); h = N // 2; dt = .25 / N
    fk.control("pimpleFoam", 12, dt); fk.steady()
    g = "((.5 .5 3) (.5 .5 0.33333333))"
    fk.write("system/blockMeshDict", f"""scale 1; vertices ((-.5 -.5 0) (.5 -.5 0) (.5 .5 0) (-.5 .5 0) (-.5 -.5 1) (.5 -.5 1) (.5 .5 1) (-.5 .5 1));
blocks (hex (0 1 2 3 4 5 6 7) ({N} {N} {N}) simpleGrading ({g} {g} 0.33333333)); edges ();
boundary (lid {{ type wall; faces ((3 2 6 7)); }} walls {{ type wall; faces ((0 1 5 4) (0 3 7 4) (1 2 6 5) (4 5 6 7)); }} sym {{ type symmetryPlane; faces ((0 1 2 3)); }}); mergePatchPairs ();""")
    fk.sh("blockMesh", "log.blockMesh"); n, ok = fk.cells(), fk.mesh_ok()
    fk.field("0/U", "[0 1 -1 0 0 0 0]", "uniform (0 0 0)", {"lid": "type fixedValue; value uniform (1 0 0);", "walls": "type noSlip;", "sym": "type symmetryPlane;"}, vector=True)
    fk.field("0/p", "[0 2 -2 0 0 0 0]", "uniform 0", {"lid": "type zeroGradient;", "walls": "type zeroGradient;", "sym": "type symmetryPlane;"})
    fk.transport(1e-3); fk.turbulence("laminar")
    fk.write("system/fvSchemes", """ddtSchemes { default backward; } gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) Gauss linear; div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; } interpolationSchemes { default linear; } snGradSchemes { default corrected; }""")
    fk.write("system/fvSolution", """solvers { p { solver GAMG; smoother GaussSeidel; tolerance 1e-6; relTol 0.02; } pFinal { $p; relTol 0; }
 "(U|UFinal)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0; } }
PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; }""")
    fk.control("pimpleFoam", 12, dt, write_every=12, functions="""prof { type sets; libs (sampling); interpolationScheme cellPoint; setFormat raw; fields (U); writeControl adjustableRunTime; writeInterval 2;
  sets { cv { type uniform; axis y; start (0 -.49999 1e-5); end (0 .49999 1e-5); nPoints 401; } ch { type uniform; axis x; start (-.49999 0 1e-5); end (.49999 0 1e-5); nPoints 401; } } }""", write_control="adjustableRunTime")
    log = fk.solve("pimpleFoam", parallel=False)
    for d in fk.Path("postProcessing/prof").iterdir():
        t = int(round(float(d.name)))
        if t < 4: continue
        u = np.loadtxt(next(d.glob("cv*")))[:, :2]; v = np.loadtxt(next(d.glob("ch*")))[:, [0, 2]]
        fk.csv(f"out/u_t{t}.csv", "y,u", [u[:, 0], u[:, 1]]); fk.csv(f"out/v_t{t}.csv", "x,v", [v[:, 0], v[:, 1]])
        if t == 12: um, vm = u, v
    import re
    json.dump({"cells": n, "ok": ok, "dt": dt, "umin": float(um[:, 1].min()), "vmin": float(vm[:, 1].min()), "vmax": float(vm[:, 1].max()),
               "Co": max(float(x) for x in re.findall(r"Courant Number mean: \S+ max: (\S+)", log))}, open("r.json", "w"))
