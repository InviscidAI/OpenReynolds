import sys, json
import bluff as b
from bluff import fk, np
# Re is on the RADIUS, as in the paper; the run takes it on the diameter.
RES = {"s": [1, 1.6, 2.5, 4, 6, 9, 14, 20, 30, 45, 65], "c": [1, 1.6, 2.5, 4, 6, 9, 14, 20, 35, 60, 120]}
GRIDS = {"c": (80, 90, .016), "m": (120, 130, .011), "f": (180, 190, .0075)}
JOBS = [f"{k}f{r}" for k in "sc" for r in RES[k]] + [f"{k}{g}20" for k in "sc" for g in "cm"]
a = sys.argv[1]
if a == "list":
    print("\n".join(JOBS))
elif a == "collect":
    R = [json.load(open(f"w/{j}/r.json")) for j in JOBS]
    for k, name in (("s", "sphere"), ("c", "cylinder")):
        f = [r for r in R if r["job"][0] == k and r["job"][1] == "f"]
        fk.csv(f"out/{name}.csv", "Re_radius,cp_stag,Cd", [[r[q] for r in f] for q in ("Re", "cp", "Cd")])
        g = sorted((r for r in R if r["Re"] == 20 and r["job"][0] == k), key=lambda r: r["cells"])
        fk.csv(f"out/grid_{name}.csv", "cells,cp_stag,Cd", [[r[q] for r in g] for q in ("cells", "cp", "Cd")])
    import shutil
    for j in JOBS: shutil.copy(f"w/{j}/out/near.csv", f"out/near_{j}.csv")
    fk.meta(cells=max(r["cells"] for r in R), residuals={r["job"]: r["res"] for r in R}, mesh_ok=all(r["ok"] for r in R), solver_version="OpenFOAM v2512")
else:
    kind = {"s": "sphere", "c": "half"}[a[0]]
    nt, nr, d1 = GRIDS[a[1]]; re = float(a[2:])
    b.ogrid(kind, nt, nr, 100, d1)
    n, ok = fk.cells(), fk.mesh_ok()
    res = b.steady(kind, 2 * re, np.pi / 4 * (5 / 360) if kind == "sphere" else .05, 1500 if kind == "sphere" else 8000)
    z = 0.0 if kind == "sphere" else .05
    # p on the wall face is the first cell's value, which is first order here (dp/dn is not zero at a
    # viscous stagnation point), so the wall value is a parabola through the first three cells,
    # all inside the viscous layer (0.03 d thick at the highest Re)
    L = fk.sample_lines("st", {"a": ((-.5 - 1e-6, 1e-4, z), (-.5 - 10 * d1, 1e-4, z))}, ["p"], n=400, axis="distance")["a"]
    w = (L[:, 0] > .6 * d1) & (L[:, 0] < 3.2 * d1)
    cp = float(np.polyval(np.polyfit(L[w, 0], L[w, 1], 2), 0)) / .5
    fk.csv("out/near.csv", "distance_d,p", [L[::4, 0], L[::4, 1]])
    json.dump({"job": a, "Re": re, "cp": cp, "Cd": float(b.coeffs()[1][-1]), "cells": n, "ok": ok, "res": res}, open("r.json", "w"))
