import sys, json
import bluff as b
from bluff import fk, np
RES = [7, 8, 9, 10, 11.5, 13, 15, 17, 21, 25, 29, 35, 41]
GRIDS = {"c": (80, 90, .016), "m": (120, 130, .011), "f": (180, 190, .0075)}
JOBS = [f"f{r}" for r in RES] + ["c35", "m35"]
a = sys.argv[1]
if a == "list":
    print("\n".join(JOBS))
elif a == "collect":
    R = [json.load(open(f"w/{j}/r.json")) for j in JOBS]
    f = [r for r in R if r["job"][0] == "f"]
    fk.csv("out/wake.csv", "Re,s_d,Cd,cells", [[r[k] for r in f] for k in ("Re", "s", "Cd", "cells")])
    g = sorted((r for r in R if r["Re"] == 35), key=lambda r: r["cells"])
    fk.csv("out/grid.csv", "cells,s_d,Cd", [[r[k] for r in g] for k in ("cells", "s", "Cd")])
    fk.meta(cells=f[0]["cells"], residuals={r["job"]: r["res"] for r in R}, mesh_ok=all(r["ok"] for r in R), solver_version="OpenFOAM v2512", far_radius_d=100)
else:
    nt, nr, d1 = GRIDS[a[0]]; re = float(a[1:])
    b.ogrid("half", nt, nr, 100, d1)
    n, ok = fk.cells(), fk.mesh_ok()
    res = b.steady("half", re, 0.1 * .5, 8000)     # half the frontal area, span 0.1
    x, u = b.axis("half", 5.0)
    json.dump({"job": a, "Re": re, "s": b.bubble(x, u), "Cd": float(b.coeffs()[1][-1]), "cells": n, "ok": ok, "res": res}, open("r.json", "w"))
