import sys, json
import bluff as b, shed
from bluff import fk, np
ST, TR = [4.14, 6, 9.4, 12.3, 17.7, 23.5, 30, 43], [60, 72, 103, 132, 162]
GRIDS = {"c": (96, 64, .02), "m": (136, 90, .014), "f": (192, 125, .01)}
# steady: grids at Re 12.3 and the far boundary's effect at Re 4.14 (d: 200 diameters); shedding: grids at Re 103
JOBS = [f"f{r}" for r in ST + TR] + ["c12.3", "m12.3", "d4.14", "c103", "m103"]
a = sys.argv[1]
if a == "list":
    print("\n".join(JOBS))
elif a == "collect":
    R = {j: json.load(open(f"w/{j}/r.json")) for j in JOBS}
    f = [R[f"f{r}"] for r in ST + TR]
    fk.csv("out/cd.csv", "Re,Cd,cells", [[r[k] for r in f] for k in ("Re", "Cd", "cells")])
    for re in ("12.3", "103"):
        fk.csv(f"out/grid_{re}.csv", "cells,Cd", [[R[g + re][k] for g in "cmf"] for k in ("cells", "Cd")])
    fk.meta(cells=f[0]["cells"], mesh_ok=all(r["ok"] for r in R.values()), residuals={j: r["res"] for j, r in R.items() if "res" in r},
            max_courant=max(r.get("Co", 0) for r in R.values()), cd_re4_far200=R["d4.14"]["Cd"], solver_version="OpenFOAM v2512", far_radius_d=100)
else:
    re = float(a[1:]); g = GRIDS["f" if a[0] == "d" else a[0]]
    if re < 47:
        b.ogrid("half", g[0] // 2, g[1] + (20 if a[0] == "d" else 0), 200 if a[0] == "d" else 100, g[2])
        n, ok = fk.cells(), fk.mesh_ok()
        res = b.steady("half", re, .05, 8000)
        r = {"Cd": float(b.coeffs()[1][-1]), "res": res}
    else:
        b.ogrid("cyl", g[0], g[1], 100, g[2])
        n, ok = fk.cells(), fk.mesh_ok()
        end = 360 if re <= 60 else 240
        t, cd, cl = shed.transient(re, end, .02)
        St, sd, k, z = shed.strouhal(t, cl, end - 120)
        w = (t >= z[0]) & (t <= z[-1])
        import re as rx
        r = {"Cd": float(cd[w].mean()), "St": St, "Co": max(float(v) for v in rx.findall(r"Courant Number mean: \S+ max: (\S+)", open("log.pimpleFoam").read())[100:])}
    json.dump({"job": a, "Re": re, "cells": n, "ok": ok, **r}, open("r.json", "w"))
