import os
from pathlib import Path
import numpy as np
import tmr, afoil, foamkit as fk
root = Path(".").resolve()
patch = lambda b, side, x, y: np.full(len(x), "wall" if (b == 1 and side == "j0") else "far", object)
m, U, p, w, rows, st = afoil.chain(root, "a", 0.0, 1.2e6, (8, 4, 2, 1), (2500, 2500, 3000, 3000), 0.00088, patch, wall_block=1, wake=False)
os.chdir(root)
fk.csv("out/surface.csv", "x_c,cp,cf,upper", [w["x"], w["cp"], w["cf"], w["upper"]])
def prof(x, mm, UU, name):
    y = np.linspace(-.13, .13, 521); u = tmr.points(mm, [0, 1], np.full_like(y, x), y, [a[..., :2] for a in UU])
    fk.csv(name, "y_c,u,v", [y, u[:, 0], u[:, 1]]); return u[:, 0].min()
mins = []
for x in ("1.01", "1.05", "1.20", "1.40", "1.80", "2.19", "3.00"):
    prof(float(x), m, U, f"out/wake_{x}.csv")
for s in (8, 4, 2, 1):
    mm = tmr.Mesh(tmr.load("grid.xz", s), patch, {"wall": "wall"}, case="/tmp/mesh"); mm.case = root / f"run/a/s{s}"
    mins.append([prof(x, mm, mm.read("U"), "/tmp/p.csv") for x in (1.01, 1.4, 2.19)])
fk.csv("out/grid.csv", "cells,cl,cd,cl_earlier,cd_earlier,yplus_median,yplus_max,umin_1.01,umin_1.40,umin_2.19", list(zip(*[tuple(r) + tuple(q) for r, q in zip(rows, mins)])))
fk.meta(cells=m.ncells, solver_version="OpenFOAM v2512", **st)
