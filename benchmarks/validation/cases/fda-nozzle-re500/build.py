"""FDA benchmark nozzle, sudden expansion, throat Reynolds number 500. Axisymmetric, steady, laminar,
SI units, flow along +x with the expansion at x = 0."""
import sys, os, json, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, foamkit as fk
RHO, MU, Q = 1056.0, 0.0035, 5.20624e-6
NU = MU / RHO
XI, XC, XT, XO = -.125, -.062685, -.04, .5      # inlet, cone start, throat start, outlet
Z = [.008, .016, .024, .032, .06, .08]
JOBS = ["0.5", "0.7", "1"]

def grading(n, first, length):
    lo, hi = 1.0000001, 3.0
    for _ in range(100):
        r = (lo + hi) / 2
        lo, hi = (r, hi) if first * (r**n - 1) / (r - 1) < length else (lo, r)
    return r ** (n - 1)

def mesh(f):
    n = lambda v: int(round(v * f))
    al = math.radians(2.5); c, s = math.cos(al), math.sin(al)
    ax = [XI, XC, XT, 0, .12, XO]; R = [.006, .006, .002, .002, .002, .002]
    V = [(x, 0, 0) for x in ax] + [(x, r * c, -r * s) for x, r in zip(ax, R)] + [(x, r * c, r * s) for x, r in zip(ax, R)]
    V += [(x, .006 * c, sg * .006 * s) for sg in (-1, 1) for x in ax[3:]]     # 18..20 back, 21..23 front
    nx = [n(60), n(60), n(110), n(260), n(140)]
    gx = [1 / grading(nx[0], (XT - XC) / nx[1], XC - XI), 1, 1 / 1, grading(nx[3], .00012 / f, .12), 1]
    d = .12 / nx[3] * 1.0
    gx[2] = 1 / grading(nx[2], .00012 / f, .04)
    last = .00012 / f * gx[3]; gx[4] = grading(nx[4], last, XO - .12)
    nr, na = n(36), n(44); gr = .25
    B, axis, back, front, wall = [], [], [], [], []
    for i in range(5):
        a, b, p, q, P, Q_ = i, i + 1, 6 + i, 7 + i, 12 + i, 13 + i
        B.append(f"hex ({a} {b} {q} {p} {a} {b} {Q_} {P}) ({nx[i]} {nr} 1) simpleGrading ({gx[i]:.8g} {gr} 1)")
        back.append(f"({a} {b} {q} {p})"); front.append(f"({a} {b} {Q_} {P})")
        if i < 3: wall.append(f"({p} {q} {Q_} {P})")
    ga = 1 / grading(na // 2, .002 * 2 * .25 / (nr * 1.25) * .6, .002)
    for i in (3, 4):
        p, q, P, Q_ = 6 + i, 7 + i, 12 + i, 13 + i
        o, u, O, U = 18 + i - 3, 19 + i - 3, 21 + i - 3, 22 + i - 3
        B.append(f"hex ({p} {q} {u} {o} {P} {Q_} {U} {O}) ({nx[i]} {2 * (na // 2)} 1) simpleGrading ({gx[i]:.8g} ((.5 .5 {1/ga:.6g}) (.5 .5 {ga:.6g})) 1)")
        back.append(f"({p} {q} {u} {o})"); front.append(f"({P} {Q_} {U} {O})"); wall.append(f"({o} {u} {U} {O})")
    wall.append("(9 18 21 15)")
    fk.control("simpleFoam", 1); fk.steady()
    fk.write("system/blockMeshDict", "scale 1; vertices (%s); blocks (%s); edges (); boundary (wall { type wall; faces (%s); } inlet { type patch; faces ((0 6 12 0)); } outlet { type patch; faces ((5 11 17 5) (11 20 23 17)); } back { type wedge; faces (%s); } front { type wedge; faces (%s); }); mergePatchPairs ();" % (
        " ".join("(%.10g %.10g %.10g)" % v for v in V), "\n".join(B), " ".join(wall), " ".join(back), " ".join(front)))
    fk.sh("blockMesh", "log.blockMesh")

a = sys.argv[1]
if a == "list":
    print("\n".join(JOBS))
elif a == "collect":
    import shutil
    R = [json.load(open(f"w/{j}/r.json")) for j in JOBS]
    fk.csv("out/grid.csv", "cells,reattach_m,u_axis_z0.08,dp_throat_pa", [[r[k] for r in R] for k in ("cells", "xr", "u08", "dp")])
    for p in fk.Path("w/1/out").glob("*.csv"): shutil.copy(p, "out/" + p.name)
    r = R[-1]
    fk.meta(cells=r["cells"], mesh_ok=all(q["ok"] for q in R), residuals=r["res"], mass_imbalance=r["mass"], solver_version="OpenFOAM v2512")
else:
    mesh(float(a)); n, ok = fk.cells(), fk.mesh_ok()
    side = {"back": "type wedge;", "front": "type wedge;"}
    ub = Q / (math.pi * .006**2)
    fk.field("0/U", "[0 1 -1 0 0 0 0]", "uniform (%g 0 0)" % ub, {"inlet": f"type exprFixedValue; value uniform ({ub} 0 0); valueExpr \"vector({2*ub:.10g}*(1-(sqr(pos().y())+sqr(pos().z()))/sqr(0.006)),0,0)\";", "outlet": "type inletOutlet; inletValue uniform (0 0 0); value uniform (0 0 0);", "wall": "type noSlip;", **side}, vector=True)
    fk.field("0/p", "[0 2 -2 0 0 0 0]", "uniform 0", {"inlet": "type zeroGradient;", "outlet": "type fixedValue; value uniform 0;", "wall": "type zeroGradient;", **side})
    fk.transport(NU); fk.turbulence("laminar"); fk.steady(tol=1e-9, rU=.9, rp=1)
    flux = lambda p: f"{p} {{ type surfaceFieldValue; libs (fieldFunctionObjects); fields (phi); operation sum; regionType patch; name {p}; writeFields false; writeControl timeStep; writeInterval 100; log false; }}"
    fk.control("simpleFoam", 3000, functions=flux("inlet") + flux("outlet"))
    fk.solve("simpleFoam", parallel=False)
    lines = {"axis": ((XI + 1e-5, 1e-6, 0), (.2, 1e-6, 0)), "wallp": ((1e-5, .00599, 0), (.45, .00599, 0)), "wp_in": ((XI + 1e-5, .0059, 0), (XC, .0059, 0)), "wp_th": ((XT, .00199, 0), (-1e-5, .00199, 0))}
    for z in Z: lines["r%g" % (z * 1000)] = ((z, 1e-6, 0), (z, .00599, 0))
    Ls = fk.sample_lines("prof", lines, ["p", "U"], n=3000, axis="xyz")
    ax = Ls["axis"]; fk.csv("out/axis.csv", "z_m,u,p_pa", [ax[:, 0], ax[:, 4], ax[:, 3] * RHO])
    w = np.vstack([Ls["wp_in"], Ls["wp_th"], Ls["wallp"]])
    fk.csv("out/wall.csv", "z_m,p_pa,u_near", [w[:, 0], w[:, 3] * RHO, w[:, 4]])
    for z in Z:
        q = Ls["r%g" % (z * 1000)]; fk.csv("out/u_z%g.csv" % z, "r_m,u", [q[:, 1], q[:, 4]])
    wl = Ls["wallp"]; i = np.nonzero(wl[:, 4] < 0)[0][-1]
    xr = wl[i, 0] - wl[i, 4] * (wl[i + 1, 0] - wl[i, 0]) / (wl[i + 1, 4] - wl[i, 4])
    last = lambda p: float(open(f"postProcessing/{p}/0/surfaceFieldValue.dat").read().split()[-1])
    json.dump({"cells": n, "ok": ok, "xr": float(xr), "u08": float(np.interp(.08, ax[:, 0], ax[:, 4])), "dp": float((np.interp(-.0629, ax[:, 0], ax[:, 3]) - np.interp(-.005, ax[:, 0], ax[:, 3])) * RHO),
               "mass": abs(last("inlet") + last("outlet")) / abs(last("inlet")), "res": fk.final_residuals("log.simpleFoam")}, open("r.json", "w"))
