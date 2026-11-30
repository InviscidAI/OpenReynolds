from pathlib import Path
import numpy as np
import tmr, foamkit as fk
RE, ROOT = 936000.0, Path(".").resolve()
STN = (0.65, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3)

def patch(b, side, x, y):
    return np.array({"i0": "inlet", "i1": "outlet", "j0": "wall", "j1": "top"}[side], object)

def look(m, nu, t):
    U, p = m.read("U", t), m.read("p", t)
    uref = np.interp(.4, *tmr.column(m, 0, -2.14, U[0][..., 0]))
    w = tmr.wall(m, 0, "j0", nu, U, p)
    cf, x = w["tau"] / (.5 * uref**2), w["x"]
    cp = (w["p"] - np.interp(-2.14, x, w["p"])) / (.5 * uref**2)
    i = [j for j in range(len(x) - 1) if x[j] > .5 and cf[j] >= 0 > cf[j + 1]][0]
    k = [j for j in range(i, len(x) - 1) if cf[j] < 0 <= cf[j + 1]][-1]
    z = lambda j: x[j] - cf[j] * (x[j + 1] - x[j]) / (cf[j + 1] - cf[j])
    return dict(U=U, uref=uref, x=x, cf=cf, cp=cp, row=[z(i), z(k), w["yplus"][x > -2].max()])

mesh = lambda lv: tmr.Mesh(tmr.load(ROOT / "grid.xz", lv), patch, {"wall": "wall"})
m, nu, r, rows, st = tmr.chain(ROOT, (4, 2, 1), (2500, 3000, 12000), mesh, look,
    dict(inlet="inlet", outlet="outlet", wall="wall", top="slip"), lambda u: u / RE, tu=0.00077, rU=0.9)
fk.csv("out/wall.csv", "x_c,cp,cf", [r["x"], r["cp"], r["cf"]])
for x in (-2.14,) + STN:
    y, u = tmr.column(m, 0, x, r["U"][0]); k = y < .6
    fk.csv(f"out/u_{x}.csv", "y_c,u,v", [y[k], u[k, 0] / r["uref"], u[k, 1] / r["uref"]])
y, u = tmr.column(m, 0, -2.14, r["U"][0][..., 0])
u = u / r["uref"]; k = y < .4
d99 = np.interp(.99, u[k], y[k])
fk.csv("out/grid.csv", "cells,separation,reattachment,yplus_max,separation_earlier,reattachment_earlier,yplus_earlier", list(zip(*rows)))
fk.meta(cells=m.ncells, uref=r["uref"], reynolds=r["uref"] / nu, delta99_at_m2p14=float(d99), solver_version="OpenFOAM v2512", **st)
