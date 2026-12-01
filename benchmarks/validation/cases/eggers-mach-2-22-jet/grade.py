import numpy as np, vkit as v
R = "reference/"; g, s, r = v.load("out/grid.csv"), v.load("out/cl.csv"), v.load(R + "cl.csv")
def x_at(x, u, lv):
    i = [k for k in range(len(x) - 1) if u[k] >= lv > u[k + 1] and x[k] > 5][0]; return x[i] + (lv - u[i]) / (u[i + 1] - u[i]) * (x[i + 1] - x[i])
m = [v.profile("Centreline velocity, x/re = 0 to 150", v.at(r["x_re"], s["x_re"], s["u"]), r["u"], 1.0, "nozzle exit velocity", headline=True,
     note="u/ue at x/re = 50 on three grids: " + ", ".join(f"{int(n):,} cells {x:.4f}" for n, x in zip(g["cells"], g["u_x50"]))),
     v.scalar("x/re where the centreline falls to 0.9 ue", x_at(s["x_re"], s["u"], .9), x_at(r["x_re"], r["u"], .9), "exit radii"),
     v.scalar("x/re where the centreline falls to 0.5 ue", x_at(s["x_re"], s["u"], .5), x_at(r["x_re"], r["u"], .5), "exit radii")]
pan = [v.panel("Centreline velocity", "x/re", "u/ue", [("Eggers 1966", r["x_re"], r["u"])], [("ours, SST", s["x_re"], s["u"])])]
hx, hy = [], []
for i, x in enumerate((0, 11.03, 26.93, 51.96, 98.89, 121.30)):
    e, p = v.load(R + f"u{i}.csv"), v.load(f"out/u{i}.csv")
    if x:
        m.append(v.profile(f"Velocity profile, x/re = {x}", v.at(e["r_re"], p["r_re"], p["u"]), e["u"], 1.0, "nozzle exit velocity"))
        j = [k for k in range(len(p["u"]) - 1) if p["u"][k] >= p["u"][0] / 2 > p["u"][k + 1]][0]; hx.append(x); hy.append(p["r_re"][j])
    if x in (11.03, 26.93, 51.96, 98.89):
        k = p["r_re"] < 1.15 * e["r_re"].max()
        pan.append(v.panel(f"Velocity, x/re = {x}", "u/ue", "r/re", [("Eggers 1966", e["u"], e["r_re"])], [("ours, SST", p["u"][k], p["r_re"][k])]))
pan.append(v.panel("Half-velocity radius", "x/re", "r5/re", [("Eggers 1966", r["x_re"], r["r5"])], [("ours, SST", hx, hy)]))
m.append(v.profile("Half-velocity radius, five stations", hy, v.at(np.array(hx), r["x_re"], r["r5"]), 6.57, "measured radius at x/re = 98.89"))
v.finish(m, pan, f"Centreline velocity within {m[0]['rms_pct']:.1f}% of the exit velocity rms over 150 radii; half speed is reached at {m[2]['ours']:.0f} radii against {m[2]['ref']:.0f} measured.",
         "The model carries no compressibility correction, which supersonic shear layers are known to need. The report records a weak shock at the nozzle lip and an exit pressure slightly below ambient, which the computed nozzle has only as far as its contour gives it.")
