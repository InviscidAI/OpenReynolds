import sys, json, glob
sys.path.insert(0, "/w")
sys.path.insert(0, "..")
import foamkit as fk, numpy as np
AL = np.radians(2.5)
LAM = [3.6, 3.75, 3.9, 4.05, 4.4, 4.8, 5.1, 5.3, 5.5]
TUR = [5.5, 5.6, 5.7, 5.8, 5.9, 6.0, 6.07, 6.14]
JOBS = [f"lam_{x}_2" for x in LAM] + [f"tur_{x}_2" for x in TUR] + [f"{m}_{x}_{g}" for m, x in (("lam", 4.05), ("tur", 6.0)) for g in (0, 1)]
G = {0: 0.5, 1: 0.72, 2: 1.0}

def mesh(Re, turb, f):
    dl = 1 / np.sqrt(Re)
    h1 = (0.5 / (0.055 * Re) if turb else 0.05 * dl) / f          # first cell centre at y+ about 0.25 / 20 cells per length scale
    Z, R = 6.0, 6.0
    # geometric series filling Z with first cell h1 and ratio q
    q = 1 + 0.075 / f
    nz = int(np.ceil(np.log(1 + Z * (q - 1) / h1) / np.log(q)))
    gz = q ** (nz - 1)
    nr, no = int(110 * f), int(80 * f)
    c, s = np.cos(AL), np.sin(AL)
    V = ["(0 0 0)", f"(0 0 {Z})"]
    for r in (1.0, R):
        for z in (0, Z):
            V += [f"({r*c} {-r*s} {z})", f"({r*c} {r*s} {z})"]
    # 0 axis0 1 axisZ ; r=1: z0 f2 b3, zZ f4 b5 ; r=R: z0 f6 b7, zZ f8 b9
    fk.write("system/blockMeshDict", f"""scale 1; vertices ({' '.join(V)});
blocks (
 hex (0 2 3 0 1 4 5 1) ({nr} 1 {nz}) simpleGrading (0.25 1 {gz})
 hex (2 6 7 3 4 8 9 5) ({no} 1 {nz}) simpleGrading (12 1 {gz}));
boundary (
 disk {{ type wall; faces ((0 3 2 0)); }}
 mid {{ type symmetryPlane; faces ((2 3 7 6)); }}
 far {{ type patch; faces ((1 4 5 1) (4 8 9 5) (6 7 9 8)); }}
 front {{ type wedge; faces ((0 2 4 1) (2 6 8 4)); }}
 back {{ type wedge; faces ((0 1 5 3) (3 5 9 7)); }});
""")
    fk.sh("blockMesh", "log.blockMesh")

def run(model, logR, g):
    Re, turb, f = 10 ** logR, model == "tur", G[g]
    nu = 1 / Re
    fk.control("simpleFoam", 6000 if turb else 4000, 1, functions="""
 forces { type forces; libs (forces); patches (disk); rho rhoInf; rhoInf 1; CofR (0 0 0); writeControl timeStep; writeInterval 20; log no; }
 yPlus { type yPlus; libs (fieldFunctionObjects); writeControl writeTime; }""")
    fk.steady(tol=2e-7, rU=0.8, rt=0.7, rp=0.7)
    s = open("system/fvSolution").read().replace("consistent yes;", "consistent no;").replace("p 0.7;", "p 0.4;").replace("U 0.8;", "U 0.7;")
    open("system/fvSolution", "w").write(s)
    fk.transport(nu); fk.turbulence("kOmegaSST" if turb else "laminar")
    mesh(Re, turb, f)
    n, ok = fk.cells(), fk.mesh_ok()
    w = {"front": "type wedge;", "back": "type wedge;", "mid": "type symmetryPlane;"}
    fk.field("0/U", "[0 1 -1 0 0 0 0]", "uniform (0 0 0)", {**w, "disk": "type rotatingWallVelocity; origin (0 0 0); axis (0 0 1); omega constant 1; value uniform (0 0 0);", "far": "type pressureInletOutletVelocity; value uniform (0 0 0);"}, True)
    fk.field("0/p", "[0 2 -2 0 0 0 0]", "uniform 0", {**w, "disk": "type zeroGradient;", "far": "type totalPressure; p0 uniform 0; value uniform 0;"})
    if turb:
        k = 1e-6; om = k / nu
        fk.field("0/k", "[0 2 -2 0 0 0 0]", f"uniform {k}", {**w, "disk": "type fixedValue; value uniform 1e-14;", "far": f"type inletOutlet; inletValue uniform {k}; value uniform {k};"})
        fk.field("0/omega", "[0 0 -1 0 0 0 0]", f"uniform {om}", {**w, "disk": f"type omegaWallFunction; value uniform {om};", "far": f"type inletOutlet; inletValue uniform {om}; value uniform {om};"})
        fk.field("0/nut", "[0 2 -1 0 0 0 0]", "uniform 0", {**w, "disk": "type calculated; value uniform 0;", "far": "type calculated; value uniform 0;"})
    log = fk.solve("simpleFoam", parallel=False)
    a = np.array([[float(x) for x in l.replace("(", " ").replace(")", " ").split()] for l in open(glob.glob("postProcessing/forces/0/moment.dat")[0]) if l[0] != "#"])
    mz = a[:, 3]                                                  # total moment about z on the wedge face
    area = np.sin(AL) * np.cos(AL)
    cm = 2 * abs(mz) * (np.pi / area) / 0.5
    yp = 0
    for l in log.splitlines():
        if "patch disk y+" in l:
            yp = float(l.split("max =")[1].split(",")[0])
    tail = cm[-25:]
    json.dump({"model": model, "logR": logR, "grid": g, "cells": n, "ok": ok, "cm": float(tail.mean()), "spread": float(np.ptp(tail) / tail.mean()), "yplus": yp,
               "its": int(a[-1, 0]), "res": fk.final_residuals("log.simpleFoam")}, open("r.json", "w"))

if sys.argv[1] == "list":
    print("\n".join(JOBS))
elif sys.argv[1] == "collect":
    R = [json.load(open(f"../w/{j}/r.json")) for j in JOBS]
    for m in ("lam", "tur"):
        f = sorted((r for r in R if r["model"] == m and r["grid"] == 2), key=lambda r: r["logR"])
        fk.csv(f"out/{m}.csv", "logR,cm,cells,yplus,spread", [[r[k] for r in f] for k in ("logR", "cm", "cells", "yplus", "spread")])
        x = 4.05 if m == "lam" else 6.0
        g = sorted((r for r in R if r["model"] == m and r["logR"] == x), key=lambda r: r["grid"])
        fk.csv(f"out/grid_{m}.csv", "cells,cm", [[r["cells"] for r in g], [r["cm"] for r in g]])
    fk.meta(cells=max(r["cells"] for r in R), mesh_ok=all(r["ok"] for r in R), yplus_max=max(r["yplus"] for r in R), residuals={f"{r['model']}_{r['logR']}_{r['grid']}": r["res"] for r in R}, iterations={f"{r['model']}_{r['logR']}_{r['grid']}": r["its"] for r in R}, solver_version="OpenFOAM v2512")
else:
    m, x, g = sys.argv[1].split("_")
    run(m, float(x), int(g))
