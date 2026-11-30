import json
from pathlib import Path
import numpy as np
import tmr, afoil, foamkit as fk
RE, AL, STEPS, ITERS = 1.52e6, 13.87, (4, 2, 1), (3000, 4000, 4500)
root = Path(".").resolve()
patch = lambda b, side, x, y: np.where((side == "j0") & (np.hypot(x, y) < 3), "wall", "far").astype(object)
m, U, p, w, rows, st = afoil.chain(root, "a", AL, RE, STEPS, ITERS, 0.00086, patch)
__import__("os").chdir(root)
fk.csv("out/surface.csv", "x_c,cp,cf,upper", [w["x"], w["cp"], w["cf"], w["upper"]])
fk.csv("out/grid.csv", "cells,cl,cd,cl_earlier,cd_earlier,yplus_median,yplus_max", list(zip(*rows)))
# the six lines the measurements lie on, at the measured points (wall points left out)
Q = np.loadtxt("reference/points.csv", delimiter=",", skiprows=1)
u = tmr.points(m, [0], Q[:, 1], Q[:, 2], [a[..., :2] for a in U])
fk.csv("out/profiles.csv", "station,x_c,y_c,u,v", [Q[:, 0], Q[:, 1], Q[:, 2], u[:, 0], u[:, 1]])
fk.meta(cells=m.ncells, solver_version="OpenFOAM v2512", **st)
