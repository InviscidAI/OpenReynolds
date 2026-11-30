from pathlib import Path
import numpy as np
import tmr, foamkit as fk
root = Path(".").resolve()
ST = (-0.4572, -0.3302, -0.2286, -0.1524, -0.0762, -0.0127, 0.0127, 0.0254, 0.0508, 0.1016, 0.1524, 0.2286, 0.3048)
def patch(b, s, x, y):
    return np.where(x < -1.1, "sym", "wall").astype(object) if s == "j0" else np.full(len(x), {"i0": "inlet", "i1": "outlet", "j1": "top"}[s], object)
mesh = lambda lv: tmr.Mesh(tmr.load(root / "grid.xz", lv), patch, {"wall": "wall"}, wedge=0.5)

def look(m, nu, t):
    U, p = m.read("U", t), m.read("p", t)
    y, u = tmr.column(m, 0, -0.4572, U[0][..., 0]); uref = np.interp(0.07 + 0.025, y, u)
    w = tmr.wall(m, 0, "j0", nu, U, p); x = w["x"]; q = .5 * uref**2
    cf = w["tau"] / q; cp = (w["p"] - np.interp(-0.4572, x, w["p"])) / q
    z = [x[j] - cf[j] * (x[j + 1] - x[j]) / (cf[j + 1] - cf[j]) for j in range(len(x) - 1) if cf[j] * cf[j + 1] < 0 and -.3 < x[j] < .6]
    return dict(U=U, uref=uref, x=x, cf=cf, cp=cp, row=[z[0] if z else np.nan, z[-1] if z else np.nan, np.interp(.1524, x, cp), w["yplus"][x > -1].max()])

m, nu, r, rows, st = tmr.chain(root, (4, 2, 1), (2500, 3500, 7000), mesh, look,
    dict(inlet="inlet", outlet="outlet", wall="wall", sym="slip", top="slip"), lambda u: u / 2e6, tu=0.00088, rU=0.97, rt=0.85)
fk.csv("out/wall.csv", "x_m,cp,cf", [r["x"], r["cp"], r["cf"]])
for x in ST:
    y, u = tmr.column(m, 0, x, r["U"][0][..., 0]); fk.csv(f"out/u_{x:g}.csv", "y_m,u", [y - 0.07, u / r["uref"]])
y, u = tmr.column(m, 0, -0.3302, r["U"][0][..., 0]); d99 = np.interp(.99 * u[y < .1].max(), u[y < .09], y[y < .09]) - 0.07
fk.csv("out/grid.csv", "cells,separation_m,reattachment_m,cp_0.1524,yplus_max,e1,e2,e3,e4", list(zip(*rows)))
fk.meta(cells=m.ncells, uref=r["uref"], delta99_m_at_m0p3302=float(d99), solver_version="OpenFOAM v2512", **st)
