from pathlib import Path
import numpy as np
import tmr, foamkit as fk
root, ST = Path(".").resolve(), (-0.185, 0.03, 0.183, 0.335, 0.635, 0.94, 1.25)
names = {"i0": "inlet", "i1": "outlet", "j0": "wall", "j1": "concave"}
mesh = lambda lv: tmr.Mesh(tmr.load(root / "grid.xz", lv), lambda b, s, x, y: np.full(len(x), names[s], object), {"wall": "wall", "concave": "wall"})

def look(m, nu, t):
    U, p = m.read("U", t), m.read("p", t)
    w = tmr.wall(m, 0, "j0", nu, U, p); c = tmr.wall(m, 0, "j1", nu, U, p)
    X, Y = m.blocks[0]; s = np.r_[0, np.cumsum(np.hypot(np.diff(X[:, 0]), np.diff(Y[:, 0])))]
    s -= np.interp(0, X[:, 0], s); sm = .5 * (s[1:] + s[:-1])
    pin = np.average(p[0][0], weights=np.hypot(np.diff(X[0]), np.diff(Y[0])))
    cf = 2 * w["tau"]
    return dict(U=U, p=p, s=sm, cf=cf, cp=2 * (w["p"] - pin) - 0.07, w=w, x=w["x"], ctop=2 * c["tau"], xtop=c["x"],
                row=[np.interp(q, sm, cf) for q in (-0.193, 0.025, 1.245)] + [w["yplus"].max()])

def profile(m, r, s):
    i = np.searchsorted(r["s"], s); f = (s - r["s"][i - 1]) / (r["s"][i] - r["s"][i - 1])
    w = r["w"]; g = lambda a: (1 - f) * a[i - 1] + f * a[i]
    xc, yc, u = g(m.xc[0]), g(m.yc[0]), g(r["U"][0]); x0, y0, tx, ty = (g(w[k]) for k in ("x", "y", "tx", "ty"))
    d = -(xc - x0) * ty + (yc - y0) * tx
    return d, u[:, 0] * tx + u[:, 1] * ty

a = np.radians(30)
m, nu, r, rows, st = tmr.chain(root, (4, 2, 1), (3000, 3000, 3000), mesh, look,
    dict(inlet="inlet", outlet="outlet", wall="wall", concave="wall"), lambda u: 1 / 2.1e6, U=(np.cos(a), np.sin(a), 0), tu=0.00083)
k = r["s"] > -1.6
fk.csv("out/wall.csv", "s_m,cf,cp", [r["s"], r["cf"], r["cp"]])
fk.csv("out/concave.csv", "x_m,cf", [r["xtop"], r["ctop"]])
for s in ST:
    d, u = profile(m, r, s); fk.csv(f"out/u_{s:g}.csv", "d_m,u", [d, u])
fk.csv("out/grid.csv", "cells,cf_-0.193,cf_0.025,cf_1.245,yplus_max,e1,e2,e3,e4", list(zip(*rows)))
fk.meta(cells=m.ncells, solver_version="OpenFOAM v2512", **st)
