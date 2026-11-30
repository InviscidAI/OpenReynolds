import sys, json, math
import sweep as s
from sweep import fk, np
RE, UC = 790.0, 1.605       # centre velocity measured at the entry plane of the first bend
JOBS = ["14", "20", "30"]
RC, T = 7.0, math.radians(22.5)
a = sys.argv[1]
if a == "list":
    print("\n".join(JOBS))
elif a == "collect":
    import shutil
    R = [json.load(open(f"w/{j}/r.json")) for j in JOBS]
    fk.csv("out/grid.csv", "cells,s5_r0.3_z0,s5_r0.7_z0,s4_r0.7_z0,entry_length", [[r[k] for r in R] for k in ("cells", "a", "b", "c", "Lu")])
    for p in fk.Path("w/%s/out" % JOBS[-1]).glob("*.csv"): shutil.copy(p, "out/" + p.name)
    r = R[-1]
    fk.meta(cells=r["cells"], mesh_ok=all(q["ok"] for q in R), residuals=r["res"], iterations=r["iters"], mass_imbalance=r["mass"], upstream_length=r["Lu"], solver_version="OpenFOAM v2512")
else:
    n = int(a)
    x, u = s.entry("square", RE, min(n, 12))
    i = int(np.argmax(u)) + 1
    Lu = float(np.interp(UC, u[:i], x[:i]))
    p0 = np.array([0, RC])
    f0 = s.straight(Lu, np.array([-Lu, RC]), 0.0)
    f1 = s.arc(RC, -T, p0, 0.0); f2 = s.arc(RC, T, *f1(1)); pe, ae = f2(1)
    segs = [(f0, False, int(4.5 * Lu * n / 14) + 4), (f1, True, int(3.2 * n)), (f2, True, int(3.2 * n)), (s.straight(3, pe, ae), False, int(3 * n)), (s.straight(9, pe + 3 * np.array([math.cos(ae), math.sin(ae)]), ae), False, int(3 * n))]
    s.mesh("square", n, segs); c, ok = fk.cells(), fk.mesh_ok()
    r = s.solve(RE, (1, 0))
    R2 = math.radians
    fr = {1: f0(1), 2: f1(13.5 / 22.5), 3: f1(20.5 / 22.5), 4: f2(9 / 22.5), 5: f2(1)}
    lines = {}
    for k, (p, ang) in fr.items():
        p, ang = np.asarray(p), ang
        for rs in (.1, .3, .5, .7, .9):
            e = .5 - rs                          # r* = 0 is the outer wall of the first bend, on the left of the flow
            xy = (float(p[0] - e * math.sin(ang)), float(p[1] + e * math.cos(ang)))
            if k == 5: xy = (xy[0] + 1e-5, xy[1])
            lines[f"s{k}r{rs}".replace(".", "p")] = ((*xy, 1e-4), (*xy, .4999))
    Ls = fk.sample_lines("prof", lines, ["U"], n=200, axis="z")
    for k, (p, ang) in fr.items():
        rows = []
        for rs in (.1, .3, .5, .7, .9):
            q = Ls[f"s{k}r{rs}".replace(".", "p")]
            rows.append(np.column_stack([np.full(len(q), rs), q[:, 0] / .5, q[:, 1] * math.cos(ang) + q[:, 2] * math.sin(ang), q[:, 1] * math.sin(ang) - q[:, 2] * math.cos(ang)]))
        fk.csv(f"out/s{k}.csv", "r_star,z_star,U,V", np.vstack(rows).T)
        if k == 5: A, B = rows[1][0, 2], rows[3][0, 2]
        if k == 4: Cc = rows[3][0, 2]
    json.dump({"cells": c, "ok": ok, "Lu": Lu, "a": float(A), "b": float(B), "c": float(Cc), **r}, open("r.json", "w"))
