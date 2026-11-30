from pathlib import Path
import numpy as np
import tmr, foamkit as fk
root = Path(".").resolve()

def stretch(n, first, length):
    lo, hi = 1 + 1e-9, 2.0
    for _ in range(100):
        r = (lo + hi) / 2; lo, hi = (r, hi) if first * (r**n - 1) / (r - 1) < length else (lo, r)
    return first * (r**np.arange(n + 1) - 1) / (r - 1)

y = stretch(384, 3e-6, 0.5); x = np.r_[-stretch(32, 1e-3, 0.4)[::-1], stretch(224, 1e-3, 5.3)[1:]]
X, Y = np.meshgrid(x, y, indexing="ij")
def patch(b, s, xm, ym):
    return np.where(xm < 0, "ahead", "wall").astype(object) if s == "j0" else np.full(len(xm), {"i0": "inlet", "i1": "outlet", "j1": "top"}[s], object)
mesh = lambda lv: tmr.Mesh([(X[::lv, ::lv], Y[::lv, ::lv])], patch, {"wall": "wall"})

def look(m, nu, t):
    U, p = m.read("U", t), m.read("p", t); w = tmr.wall(m, 0, "j0", nu, U, p); u = U[0][..., 0]; yc = m.yc[0]
    ue = u[:, yc[0] < .2].max(1); k = yc[0] < .2
    rat = u[:, k] / ue[:, None]; th = np.trapezoid(rat * (1 - rat), yc[0][k], axis=1)
    dst = np.trapezoid(1 - rat, yc[0][k], axis=1)
    # the piece between the wall and the first centre (u = 0 at y = 0)
    y0 = yc[0][0]; th = th + .5 * y0 * rat[:, 0]; dst = dst + .5 * y0 * (2 - rat[:, 0])
    cf = 2 * w["tau"] / ue**2
    on = w["x"] > 0
    return dict(U=U, ue=ue, x=w["x"], cf=cf, theta=th, H=dst / th, row=[np.interp(q, w["x"], cf) for q in (.487, 4.987)] + [np.interp(4.987, w["x"], th), w["yplus"][w["x"] > .05].max()])

m, nu, r, rows, st = tmr.chain(root, (4, 2, 1), (4000, 6000, 14000), mesh, look,
    dict(inlet="inlet", outlet="outlet", wall="wall", ahead="slip", top="far"), lambda u: 1.51e-5 / 33, tu=0.0025, ratio=1.0, rU=0.97, rt=0.9)
k = r["x"] > 0
fk.csv("out/wall.csv", "x_m,cf,theta_m,H,ue", [r[q][k] for q in ("x", "cf", "theta", "H", "ue")])
for x in ("0.487", "1.437", "3.187", "4.987"):
    yy, u = tmr.column(m, 0, float(x), r["U"][0][..., 0]); s = yy < .12; fk.csv(f"out/u_{x}.csv", "y_m,u_Ue", [yy[s], u[s] / u[s].max()])
fk.csv("out/grid.csv", "cells,cf_0.487,cf_4.987,theta_4.987,yplus_max,e1,e2,e3,e4", list(zip(*rows)))
fk.meta(cells=m.ncells, solver_version="OpenFOAM v2512", **st)
