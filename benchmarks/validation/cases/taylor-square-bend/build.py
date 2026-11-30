import sys, json, math
import sweep as s
from sweep import fk, np
RE, UC = 790.0, 1.641       # centreline velocity measured half a diameter before the bend
JOBS = ["14", "20", "30"]    # cells across the half span
RC = 2.3
a = sys.argv[1]
if a == "list":
    print("\n".join(JOBS))
elif a == "collect":
    import shutil
    R = [json.load(open(f"w/{j}/r.json")) for j in JOBS]
    fk.csv("out/grid.csv", "cells,u60_r0.7_z0,u60_r0.3_z0,u77_r0.5_z0,entry_length", [[r[k] for r in R] for k in ("cells", "a", "b", "c", "Lu")])
    for p in fk.Path("w/%s/out" % JOBS[-1]).glob("*.csv"): shutil.copy(p, "out/" + p.name)
    r = R[-1]
    fk.meta(cells=r["cells"], mesh_ok=all(q["ok"] for q in R), residuals=r["res"], iterations=r["iters"], mass_imbalance=r["mass"], upstream_length=r["Lu"], solver_version="OpenFOAM v2512")
else:
    n = int(a)
    x, u = s.entry("square", RE, min(n, 12))
    Lu = float(np.interp(UC, u[: int(np.argmax(u)) + 1], x[: int(np.argmax(u)) + 1])) + .5
    f0 = s.straight(Lu, np.array([-Lu, RC]), 0.0); p0 = np.array([0, RC])
    f1 = [s.arc(RC, -math.pi / 6, *( (p0, 0.0) if k == 0 else s.arc(RC, -math.pi / 6 * k, p0, 0.0)(1) )) for k in range(3)]
    pe, ae = f1[-1](1)
    segs = [(f0, False, int(4.5 * Lu * n / 14) + 4)] + [(f, True, int(1.8 * n)) for f in f1] + [(s.straight(3, pe, ae), False, int(3.2 * n)), (s.straight(9, pe + 3 * np.array([math.cos(ae), math.sin(ae)]), ae), False, int(3.2 * n))]
    s.mesh("square", n, segs); c, ok = fk.cells(), fk.mesh_ok()
    r = s.solve(RE, (1, 0))
    st = {"m0.5": None, "t30": 30, "t60": 60, "t77.5": 77.5}
    lines = {}
    for k, th in st.items():
        for rs in (.1, .3, .5, .7, .9):
            rad = 2.8 - rs
            p = (-.5, rad) if th is None else (rad * math.sin(math.radians(th)), rad * math.cos(math.radians(th)))
            lines[f"{k}r{rs}".replace(".", "p")] = ((*p, 1e-4), (*p, .4999))
    Ls = fk.sample_lines("prof", lines, ["U"], n=200, axis="z")
    for k, th in st.items():
        t = math.radians(th or 0); rows = []
        for rs in (.1, .3, .5, .7, .9):
            q = Ls[f"{k}r{rs}".replace(".", "p")]
            us = q[:, 1] * math.cos(t) - q[:, 2] * math.sin(t)           # along the duct
            vi = -(q[:, 1] * math.sin(t) + q[:, 2] * math.cos(t))        # towards the inner wall, as r* grows
            rows.append(np.column_stack([np.full(len(q), rs), q[:, 0] / .5, us, vi]))
        fk.csv(f"out/{k}.csv", "r_star,z_star,U,V", np.vstack(rows).T)
        if k == "t60": A, B = rows[3][0, 2], rows[1][0, 2]
        if k == "t77.5": Cc = rows[2][0, 2]
    json.dump({"cells": c, "ok": ok, "Lu": Lu, "a": float(A), "b": float(B), "c": float(Cc), **r}, open("r.json", "w"))
