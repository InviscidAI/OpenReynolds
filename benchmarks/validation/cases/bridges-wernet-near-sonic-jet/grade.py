import numpy as np, vkit as v
R = "reference/"; g, s, r = v.load("out/grid.csv"), v.load("out/cl.csv"), v.load(R + "cl.csv")
def x_at(x, u, lv):
    i = [k for k in range(len(x) - 1) if u[k] >= lv > u[k + 1] and x[k] > 3][0]; return x[i] + (lv - u[i]) / (u[i + 1] - u[i]) * (x[i + 1] - x[i])
gr = "Centreline u/Uj at x/D = 10 on three grids: " + ", ".join(f"{int(n):,} cells {x:.4f}" for n, x in zip(g["cells"], g["u_x10"]))
q = r["x_D"] <= 22.2
m = [v.profile("Centreline velocity, x/D = 1 to 22", v.at(r["x_D"], s["x_D"], s["u"]), r["u"], 1.0, "jet exit velocity", headline=True, note=gr),
     v.scalar("x/D where the centreline falls to 0.9 Uj", x_at(s["x_D"], s["u"], .9), x_at(r["x_D"], r["u"], .9), "diameters"),
     v.scalar("x/D where the centreline falls to 0.5 Uj", x_at(s["x_D"], s["u"], .5), x_at(r["x_D"], r["u"], .5), "diameters"),
     v.scalar("Largest k/Uj^2 on the centreline", s["k"][s["x_D"] < 22.2].max(), r["k"][q].max())]
pan = [v.panel("Centreline velocity", "x/D", "u/Uj", [("Bridges & Wernet 2011 (PIV)", r["x_D"], r["u"])], [("ours, SST", s["x_D"], s["u"])]),
       v.panel("Centreline turbulence energy", "x/D", "k/Uj^2", [("Bridges & Wernet 2011 (PIV)", r["x_D"][q], r["k"][q])], [("ours, SST", s["x_D"], s["k"])])]
for i, x in enumerate((2, 5, 10, 15, 20)):
    e, p = v.load(R + f"u{i}.csv"), v.load(f"out/u{i}.csv")
    m.append(v.profile(f"Velocity profile, x/D = {x}", v.at(np.abs(e["y_D"]), p["y_D"], p["u"]), e["u"], 1.0, "jet exit velocity"))
    if x != 15:
        k = p["y_D"] < e["y_D"].max() * 1.1
        pan.append(v.panel(f"Velocity, x/D = {x}", "u/Uj", "r/D", [("experiment (PIV)", e["u"], e["y_D"])], [("ours, SST", p["u"][k], p["y_D"][k])]))
v.finish(m, pan, f"Centreline velocity within {m[0]['rms_pct']:.1f}% of the jet velocity rms; the jet has slowed to half its speed at {m[2]['ours']:.1f} diameters against {m[2]['ref']:.1f} measured.",
         "Two-equation models are known to mix round jets too slowly near the end of the core and too fast further out; the grid study bounds the discretisation part. The co-flow of 0.01 Mach is the benchmark's, not the experiment's.")
