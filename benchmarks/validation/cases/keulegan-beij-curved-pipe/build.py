"""Fully developed flow in a torus: axisymmetric about the coil axis (x), one cell of a 1 degree
wedge, half the bore (x >= 0). Bore 1, nu 1; the azimuthal pressure gradient G = 32 Re_s is a body
force, Re_s being the Reynolds number the same gradient would drive in a straight pipe, so that
lambda_c / lambda_s = Re_s / Re. The 1/r variation of the gradient over the bore is below 0.5%."""
import sys, os, json, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, foamkit as fk
K43, K22 = 43.0e-4, 22.4e-4
# target Dean numbers and the ratio expected, only to choose Re_s
T = [(18, 1.02), (25, 1.06), (35, 1.13), (45, 1.2), (60, 1.28), (80, 1.39), (100, 1.48), (130, 1.61), (170, 1.75), (215, 1.9), (260, 2.04), (310, 2.19), (365, 2.34)]
N = {"c": 10, "m": 16, "f": 24}
JOBS = [f"f_43.0_{d}_{r}" for d, r in T] + [f"f_22.4_{d}_{r}" for d, r in T if d in (45, 100, 215)] + ["c_43.0_260_2.04", "m_43.0_260_2.04", "f_0.001_0.5_1"]

def mesh(Rc, n):
    c, o, al = .17, .5 / math.sqrt(2), math.radians(.5)
    P = [(0, -c), (c, -c), (c, c), (0, c), (o, -o), (o, o), (0, .5), (0, -.5)]
    v = [(x, (Rc + s) * math.cos(al), z * (Rc + s) * math.sin(al)) for z in (-1, 1) for x, s in P]
    hx = lambda a, b, d, e, n1, n2, g: f"hex ({a} {b} {d} {e} {a+8} {b+8} {d+8} {e+8}) ({n1} {n2} 1) simpleGrading ({g} 1)"
    arc = lambda a, b, x, s: "".join(f"arc {a+8*k} {b+8*k} ({x:.12g} {(Rc+s)*math.cos(al):.12g} {z*(Rc+s)*math.sin(al):.12g}) " for k, z in ((0, -1), (1, 1)))
    q = lambda a, b: f"({a} {b} {b+8} {a+8})"
    f = lambda a, b, d, e: f"({a} {b} {d} {e}) ({a+8} {b+8} {d+8} {e+8})"
    B = [(0, 1, 2, 3), (1, 4, 5, 2), (3, 2, 5, 6), (7, 4, 1, 0)]
    fk.control("simpleFoam", 1); fk.steady()
    fk.write("system/blockMeshDict", "scale 1; vertices (%s); blocks (%s %s %s %s); edges (%s); boundary (wall { type wall; faces (%s); } sym { type symmetryPlane; faces (%s); } front { type wedge; faces (%s); } back { type wedge; faces (%s); }); mergePatchPairs ();" % (
        " ".join("(%.14g %.14g %.14g)" % p for p in v),
        hx(*B[0], n, 2 * n, "1 1"), hx(*B[1], int(1.5 * n), 2 * n, ".25 1"), hx(*B[2], n, int(1.5 * n), "1 .25"), hx(*B[3], n, int(1.5 * n), "1 4"),
        arc(4, 5, .5, 0) + arc(5, 6, .5 * math.sin(math.pi / 8), .5 * math.cos(math.pi / 8)) + arc(7, 4, .5 * math.sin(math.pi / 8), -.5 * math.cos(math.pi / 8)),
        " ".join((q(4, 5), q(5, 6), q(7, 4))), " ".join((q(0, 3), q(3, 6), q(7, 0))),
        " ".join("(%d %d %d %d)" % tuple(i + 8 for i in b) for b in B), " ".join("(%d %d %d %d)" % b for b in B)))
    fk.sh("blockMesh", "log.blockMesh")

a = sys.argv[1]
if a == "list":
    print("\n".join(JOBS))
elif a == "collect":
    R = [json.load(open(f"w/{j}/r.json")) for j in JOBS]
    f = [r for r in R if r["job"][0] == "f" and r["k"] > 1e-5]
    fk.csv("out/ratio.csv", "d_D_e4,Dean,ratio,Re,drift_pct", [[r[k] for r in f] for k in ("k4", "De", "ratio", "Re", "drift")])
    g = sorted((r for r in R if "_260_" in r["job"]), key=lambda r: r["cells"])
    fk.csv("out/grid.csv", "cells,Dean,ratio", [[r[k] for r in g] for k in ("cells", "De", "ratio")])
    fk.meta(cells=f[0]["cells"], mesh_ok=all(r["ok"] for r in R if r["k"] > 1e-5), residuals={r["job"]: r["res"] for r in R}, straight_pipe_check=R[-1]["ratio"], solver_version="OpenFOAM v2512")
else:
    g, k4, de, rt = a.split("_"); k = float(k4) * 1e-4
    Rs = float(de) / math.sqrt(k) * float(rt)
    mesh(.5 / k, N[g])
    n, ok = fk.cells(), fk.mesh_ok()
    side = {"sym": "type symmetryPlane;", "front": "type wedge;", "back": "type wedge;"}
    fk.field("0/U", "[0 1 -1 0 0 0 0]", f"uniform (0 0 {Rs/float(rt):.8g})", {"wall": "type noSlip;", **side}, vector=True)
    fk.field("0/p", "[0 2 -2 0 0 0 0]", "uniform 0", {"wall": "type zeroGradient;", **side})
    fk.transport(1.0); fk.turbulence("laminar"); fk.steady(tol=1e-12, rU=.9)
    fk.write("constant/fvOptions", f"bf {{ type vectorSemiImplicitSource; active yes; selectionMode all; volumeMode specific; injectionRateSuSp {{ U ((0 0 {32*Rs:.10g}) 0); }} }}")
    fk.control("simpleFoam", 4000, functions="um { type volFieldValue; libs (fieldFunctionObjects); fields (U); operation volAverage; regionType all; writeFields false; writeControl timeStep; writeInterval 50; log false; }")
    fk.solve("simpleFoam", parallel=False)
    h = [float(l.split()[-1].strip("()")) for l in open("postProcessing/um/0/volFieldValue.dat") if not l.startswith("#")]
    Re = h[-1]
    json.dump({"job": a, "k": k, "k4": float(k4), "Re": Re, "De": Re * math.sqrt(k), "ratio": Rs / Re, "drift": 100 * (h[-1] / h[-10] - 1), "cells": n, "ok": ok, "res": fk.final_residuals("log.simpleFoam")}, open("r.json", "w"))
