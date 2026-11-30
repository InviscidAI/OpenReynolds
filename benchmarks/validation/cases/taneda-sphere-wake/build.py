import sys, json, glob
import bluff as b
from bluff import fk, np
RES = [26, 30, 35, 40, 50, 60, 75, 90, 110, 130, 160, 190]
GRIDS = {"c": (80, 90, .016), "m": (120, 130, .011), "f": (180, 190, .0075)}   # cells round pi, radial, first cell
JOBS = [f"f{r}" for r in RES] + ["c110", "m110"]
a = sys.argv[1]
if a == "list":
    print("\n".join(JOBS))
elif a == "collect":
    R = [json.load(open(f"w/{j}/r.json")) for j in JOBS]
    f = [r for r in R if r["job"][0] == "f"]
    fk.csv("out/wake.csv", "Re,s_d,Cd,cells", [[r[k] for r in f] for k in ("Re", "s", "Cd", "cells")])
    g = sorted((r for r in R if r["Re"] == 110), key=lambda r: r["cells"])
    fk.csv("out/grid.csv", "cells,s_d,Cd", [[r[k] for r in g] for k in ("cells", "s", "Cd")])
    fk.meta(cells=f[0]["cells"], residuals={r["job"]: r["res"] for r in R}, mesh_ok=all(r["ok"] for r in R), solver_version="OpenFOAM v2512", far_radius_d=60)
else:
    nt, nr, d1 = GRIDS[a[0]]; re = float(a[1:])
    b.ogrid("sphere", nt, nr, 60, d1)
    n, ok = fk.cells(), fk.mesh_ok()
    aref = np.pi / 4 * (5 / 360)          # the wedge is 5 degrees of the frontal disk
    res = b.steady("sphere", re, aref, 2500)
    x, u = b.axis("sphere", 4.0)
    json.dump({"job": a, "Re": re, "s": b.bubble(x, u), "Cd": float(b.coeffs()[1][-1]), "cells": n, "ok": ok, "res": res}, open("r.json", "w"))
