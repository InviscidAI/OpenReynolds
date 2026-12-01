import numpy as np, vkit as v
R = "reference/"
g, c, r = v.load("out/grid.csv"), v.load("out/centreline.csv"), v.load(R + "centreline.csv")
m = [v.profile("Centreline velocity, x/D = 1 to 25", v.at(r["x_D"], c["x_D"], c["u"]), r["u"], 1.0, "exit velocity", headline=True,
               note="u/Uj at x/D = 10 on the grids: " + ", ".join(f"{int(n):,} cells {x:.4f}" for n, x in zip(g["cells"], g["uc_10"])))]
far = lambda d, lev: float(np.interp(-lev, -d["u"][d["x_D"] > 2], d["x_D"][d["x_D"] > 2]))
m.append(v.scalar("Distance to 90% of the exit velocity", far(c, .9), far(r, .9), "D"))
m.append(v.scalar("Distance to 50% of the exit velocity", far(c, .5), far(r, .5), "D"))
pan = [v.panel("Centreline velocity", "x/D", "u/Uj", [("Bridges and Wernet, PIV", r["x_D"][::6], r["u"][::6])], [("ours, SST", c["x_D"][c["x_D"] < 25], c["u"][c["x_D"] < 25])])]
for x in (2, 5, 10, 15, 20):
    q, s = v.load(R + f"u_x{x}.csv"), v.load(f"out/u_x{x}.csv")
    o = np.argsort(s["r_D"]); y, u = s["r_D"][o], s["u"][o]
    m.append(v.profile(f"Velocity profile, x/D = {x}", v.at(np.maximum(q["r_D"], y[0]), y, u), q["u"], 1.0, "exit velocity"))
    k = y < q["r_D"].max()
    pan.append(v.panel(f"Velocity, x/D = {x}", "r/D", "u/Uj", [("PIV", q["r_D"][::2], q["u"][::2])], [("ours, SST", y[k], u[k])]))
v.finish(m, pan, f"Centreline velocity over 25 diameters within {m[0]['rms_pct']:.1f}% of the exit velocity, on {int(g['cells'][-1]):,} cells; 90% of the exit velocity is reached at {m[1]['ours']:.1f} D against {m[1]['ref']:.1f} D.",
         f"Not established by these runs. The solution settled to a slow drift rather than to a steady state: over the last tenth of the iterations on the finest grid the centreline velocity moved by {100 * abs(g['uc_10'][-1] / g['e2'][-1] - 1):.1f}% at 10 D and {100 * abs(g['uc_20'][-1] / g['e3'][-1] - 1):.1f}% at 20 D, and between the last two grids it moved by {100 * abs(g['uc_10'][-1] / g['uc_10'][-2] - 1):.1f}% and {100 * abs(g['uc_20'][-1] / g['uc_20'][-2] - 1):.1f}%. Our velocities are on the centreline value at the exit plane, which is about 1.5% below the value in the core just downstream. The jet flows into a 1% Mach coflow rather than still air, and the state of the nozzle boundary layer in the experiment is not given in the data.")
