import sys, json, math
import sweep as s
from sweep import fk, np
RE, UC, RC = 1093.0, 1.488, 2.8     # centreline velocity measured 0.58 d before the bend
JOBS = ["8", "12", "16"]
YO = {0: 0, .125: .155, .25: .31, .375: .464, .5: .617, .615: .768, .75: .911, .802: .964}
a = sys.argv[1]
if a == "list":
    print("\n".join(JOBS))
elif a == "collect":
    import shutil
    R = [json.load(open(f"w/{j}/r.json")) for j in JOBS]
    fk.csv("out/grid.csv", "cells,u60_l0.5,u60_l1.5,u1d_l1.0,entry_length", [[r[k] for r in R] for k in ("cells", "a", "b", "c", "Lu")])
    for p in fk.Path("w/%s/out" % JOBS[-1]).glob("*.csv"): shutil.copy(p, "out/" + p.name)
    r = R[-1]
    fk.meta(cells=r["cells"], mesh_ok=all(q["ok"] for q in R), residuals=r["res"], iterations=r["iters"], mass_imbalance=r["mass"], upstream_length=r["Lu"], solver_version="OpenFOAM v2512")
else:
    n = int(a)
    x, u = s.entry("pipe", RE, min(n, 10), L=50)
    i = int(np.argmax(u)) + 1
    Lu = float(np.interp(UC, u[:i], x[:i])) + .58
    p0 = np.array([0, RC])
    f0 = s.straight(Lu, np.array([-Lu, RC]), 0.0)
    f1 = [s.arc(RC, -math.pi / 6, *((p0, 0.0) if k == 0 else s.arc(RC, -math.pi / 6 * k, p0, 0.0)(1))) for k in range(3)]
    pe, ae = f1[-1](1)
    segs = [(f0, False, int(5 * Lu * n / 14) + 4)] + [(f, True, int(2.5 * n)) for f in f1] + [(s.straight(3, pe, ae), False, int(4 * n)), (s.straight(7, pe + 3 * np.array([math.cos(ae), math.sin(ae)]), ae), False, int(4 * n))]
    s.mesh("pipe", n, segs); c, ok = fk.cells(), fk.mesh_ok()
    r = s.solve(RE, (1, 0), nonorth=1)
    lines = {"in_h": ((-.58, RC - .4999, 1e-4), (-.58, RC + .4999, 1e-4)), "in_v": ((-.58, RC, 1e-4), (-.58, RC, .4999))}
    def P(th, e, z):           # e, z in pipe radii; e positive towards the outside of the bend
        rad = RC + .5 * e
        return (rad * math.sin(math.radians(th)), rad * math.cos(math.radians(th)), max(.5 * z, 1e-4))
    for th in (30, 60):
        for yo, yi in YO.items():
            q = lambda e, z: P(th, e, z)
            lines[f"t{th}y{yo}".replace(".", "p")] = (P(th, .9999 * math.sqrt(1 - yo**2), .9999 * yo), P(th, -.9999 * math.sqrt(1 - yi**2), .9999 * yi))
    lines["d1"] = ((RC + .4999, -1.0, 1e-4), (RC - .4999, -1.0, 1e-4))
    Ls = fk.sample_lines("prof", {k: tuple(tuple(float(w) for w in v) for v in vv) for k, vv in lines.items()}, ["U"], n=400, axis="distance")
    fk.csv("out/in_h.csv", "y_r,U", [Ls["in_h"][:, 0] / .5 - 1, Ls["in_h"][:, 1]])
    fk.csv("out/in_v.csv", "z_r,U", [Ls["in_v"][:, 0] / .5, Ls["in_v"][:, 1]])
    for th in (30, 60):
        t = math.radians(th); rows = []
        for yo in YO:
            q = Ls[f"t{th}y{yo}".replace(".", "p")]
            rows.append(np.column_stack([np.full(len(q), yo), q[:, 0] / .5, q[:, 1] * math.cos(t) - q[:, 2] * math.sin(t)]))
        fk.csv(f"out/t{th}.csv", "yo_r,l_r,U", np.vstack(rows).T)
        if th == 60: z = rows[0]; A, B = np.interp(.5, z[:, 1], z[:, 2]), np.interp(1.5, z[:, 1], z[:, 2])
    q = Ls["d1"]; fk.csv("out/d1.csv", "l_r,U", [q[:, 0] / .5, -q[:, 2]])
    json.dump({"cells": c, "ok": ok, "Lu": Lu, "a": float(A), "b": float(B), "c": float(np.interp(1, q[:, 0] / .5, -q[:, 2])), **r}, open("r.json", "w"))
