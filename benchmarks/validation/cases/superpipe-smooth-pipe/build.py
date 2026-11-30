import sys, json, math
import pipe as p
from pipe import fk, np
REF = {l.split(",")[0]: float(l.split(",")[1]) for l in open(p.os.path.join(p.os.path.dirname(p.os.path.abspath(__file__)), "reference", "runs.txt")) if l.strip() and l[0] != "#"}
NR = {"c": 100, "m": 200, "f": 400}
JOBS = [f"f_{s}" for s in REF] + ["c_re10e5", "m_re10e5"]
a = sys.argv[1]
if a == "list":
    print("\n".join(JOBS))
elif a == "collect":
    import shutil
    R = {j: json.load(open(f"w/{j}/r.json")) for j in JOBS}
    f = [R[f"f_{s}"] for s in REF]
    fk.csv("out/friction.csv", "Re,lambda,yplus1,drift_pct", [[r[k] for r in f] for k in ("Re", "lam", "yp", "drift")])
    g = [R[f"{q}_re10e5"] for q in "cmf"]
    fk.csv("out/grid.csv", "cells,lambda", [[r["cells"] for r in g], [r["lam"] for r in g]])
    for s in REF: shutil.copy(f"w/f_{s}/out/profile.csv", f"out/profile_{s}.csv")
    fk.meta(cells=f[0]["cells"], mesh_ok=all(r["ok"] for r in R.values()), residuals={j: r["res"] for j, r in R.items()}, solver_version="OpenFOAM v2512")
else:
    g, s = a.split("_"); Re, n = REF[s], NR[g]
    y1 = .6 / (Re * math.sqrt(p.prandtl(Re) / 8))      # first cell 0.6 wall units, its centre at 0.3
    p.mesh([(.5, n, 1 / p.grading(n, y1, .5))])
    cells, ok = fk.cells(), fk.mesh_ok()
    lam, drift = p.solve(Re, {"k": "type fixedValue; value uniform 1e-14;", "omega": "type omegaWallFunction; value uniform %g;", "nut": "type nutLowReWallFunction; value uniform 0;"})
    us = math.sqrt(lam / 8); yp, up = p.profile(us, 1 / Re)
    fk.csv("out/profile.csv", "yplus,uplus", [yp, up])
    json.dump({"job": a, "Re": Re, "lam": lam, "drift": drift, "yp": float(y1 / 2 * us * Re), "cells": cells, "ok": ok, "res": fk.final_residuals("log.simpleFoam")}, open("r.json", "w"))
