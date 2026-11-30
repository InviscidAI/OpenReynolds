import airfoil as A, numpy as np, foamkit as fk
from pathlib import Path
import os
RE, TU, MODEL = 500000.0, 0.0008, "kOmegaSSTLM"
ALPHAS = (-2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0)
MAIN, H0, ITERS = 4.0, 2.5e-5, int(os.environ.get("ITERS", "8000"))
xy = [tuple(map(float, l.split(","))) for l in Path("coords.csv").read_text().splitlines()[1:]]
grids = (0.6, 0.9, 1.3)
jobs = [(f"g{f}_a{MAIN:g}", f, MAIN, RE, TU, MODEL, xy, H0, ITERS) for f in grids]
jobs += [(f"a{a:g}", grids[-1], a, RE, TU, MODEL, xy, H0, ITERS) for a in ALPHAS if a != MAIN]
rows = []
for r in A.sweep(jobs):
    rows.append(r)
    if r["f"] == grids[-1]:
        w = r["wall"]
        for side, flag in (("upper", 1), ("lower", 0)):
            s = w[w[:, 2] == flag]
            fk.csv(f"out/wall_a{r['alpha']:g}_{side}.csv", "x_c,cf,cp", [s[:, 0], s[:, 3], s[:, 4]])
cols = ("cells", "alpha", "cl", "cd", "cm", "wob", "wobd", "yplus", "iters")
g = [r for r in rows if r["alpha"] == MAIN]
p = sorted((r for r in rows if r["f"] == grids[-1]), key=lambda r: r["alpha"])
for name, rr in (("grid", g), ("polar", p)):
    fk.csv(f"out/{name}.csv", "cells,alpha,cl,cd,cm,cl_wobble,cd_wobble,yplus_max,iterations", [[r[c] for r in rr] for c in cols])
fk.meta(cells=g[-1]["cells"], mesh_ok=all(r["ok"] for r in rows), residuals=g[-1]["res"], solver_version="OpenFOAM v2512",
        farfield_k=A.freestream_k(TU, 1 / RE), tu_at_airfoil=TU)
