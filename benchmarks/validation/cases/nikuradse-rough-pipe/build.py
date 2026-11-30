import sys, json, math
import pipe as p
from pipe import fk, np
ROWS = [tuple(map(float, l.split(","))) for l in open(p.os.path.join(p.os.path.dirname(p.os.path.abspath(__file__)), "reference", "friction.csv")) if l[0] not in "#r"]
# one run per measured row; grids on the last row of each roughness
last = {r[0]: i for i, r in enumerate(ROWS)}
JOBS = [f"f_{i}" for i in range(len(ROWS))] + [f"{g}_{i}" for g in "cm" for i in last.values()]
N = {"c": 40, "m": 80, "f": 160}
a = sys.argv[1]
if a == "list":
    print("\n".join(JOBS))
elif a == "collect":
    R = {j: json.load(open(f"w/{j}/r.json")) for j in JOBS}
    f = [R[f"f_{i}"] for i in range(len(ROWS))]
    fk.csv("out/friction.csv", "r_k,log_Re,lambda,ks_plus,drift_pct", [[r[k] for r in f] for k in ("rk", "lRe", "lam", "ksp", "drift")])
    g = [(R[f"{q}_{i}"]["rk"], R[f"{q}_{i}"]["cells"], R[f"{q}_{i}"]["lam"]) for i in last.values() for q in "cmf"]
    fk.csv("out/grid.csv", "r_k,cells,lambda", list(zip(*g)))
    fk.meta(cells=max(r["cells"] for r in f), mesh_ok=all(r["ok"] for r in R.values()), solver_version="OpenFOAM v2512")
else:
    g, i = a.split("_"); rk, lRe = ROWS[int(i)][:2]; Re = 10 ** lRe
    ks = .5 / rk
    # the wall cell is 2 ks tall, so its centre sits at the top of the grains; the rest grows to the axis
    h, n = 2 * ks, N[g]
    L = .5 - h
    p.mesh([(L, n, 1 / p.grading(n, min(h, L / n), L)), (h, 1, 1)])
    cells, ok = fk.cells(), fk.mesh_ok()
    lam, drift = p.solve(Re, {"k": "type kqRWallFunction; value uniform 1e-3;", "omega": "type omegaWallFunction; value uniform %g;", "nut": f"type nutkRoughWallFunction; Ks uniform {ks:.8g}; Cs uniform 0.5; value uniform 0;"})
    json.dump({"job": a, "rk": rk, "lRe": lRe, "lam": lam, "ksp": math.sqrt(lam / 8) * ks * Re, "drift": drift, "cells": cells, "ok": ok}, open("r.json", "w"))
