import airfoil as A, numpy as np, foamkit as fk
from pathlib import Path
import os
RE, TU, MODEL = 1.2e6, 0.0002, "kOmegaSST"
ALPHAS = (4.0,)
MAIN, H0, ITERS = 4.0, 1.2e-5, int(os.environ.get("ITERS", "8000"))
xy = [tuple(map(float, l.split(","))) for l in Path("coords.csv").read_text().splitlines()[1:]]
grids = (0.67, 1.0, 1.5)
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
# upper-surface boundary-layer profiles, normal to the surface at the hot-wire stations
PHI = {0.693: -6.02, 0.893: -12.04, 0.949: -15.31, 1.0: -19.68}
Z = {0.693: .06096, 0.893: .02982, 0.949: .01642, 1.0: 0.0}
os.chdir(f"run_g{grids[-1]}_a4")
lines = {}
for x, ph in PHI.items():
    c, s = np.cos(np.radians(ph)), np.sin(np.radians(ph))
    lines[f"x{x:.3f}".replace(".", "p")] = ((x, Z[x], A.SPAN / 2), (x - .08 * s, Z[x] + .08 * c, A.SPAN / 2))
L = fk.sample_lines("prof", lines, ["U"], n=600)
os.chdir("..")
for k, a in L.items():
    fk.csv(f"out/u_{k.replace('p', '.')}.csv", "y_c,ux,uz", [a[:, 0], a[:, 1], a[:, 2]])
