import numpy as np, vkit as v
g, w, r = v.load("out/grid.csv"), v.load("out/wall.csv"), v.load("reference/stations.csv")
m = [v.profile("Friction coefficient, 23 stations", v.at(r["x_m"], w["x_m"], w["cf"]), r["cf"], r["cf"].mean(), "mean measured friction", headline=True,
               note="At x = 4.987 m on the grids: " + ", ".join(f"{int(c):,} cells {x:.6f}" for c, x in zip(g["cells"], g["cf_4.987"]))),
     v.scalar("Friction coefficient, x = 4.987 m", np.interp(r["x_m"][-1], w["x_m"], w["cf"]), r["cf"][-1], ""),
     v.scalar("Momentum thickness, x = 4.987 m", 1e3 * np.interp(r["x_m"][-1], w["x_m"], w["theta_m"]), 1e3 * r["theta_m"][-1], "mm"),
     v.scalar("Shape factor, x = 4.987 m", np.interp(r["x_m"][-1], w["x_m"], w["H"]), r["H"][-1], ""),
     v.profile("Momentum thickness, 23 stations", v.at(r["x_m"], w["x_m"], w["theta_m"]) * 1e3, r["theta_m"] * 1e3, r["theta_m"].max() * 1e3, "largest measured thickness")]
k = w["x_m"] > .05
pan = [v.panel("Wall friction", "x, m", "cf", [("Wieghardt", r["x_m"], r["cf"])], [("ours, SST", w["x_m"][k], w["cf"][k])]),
       v.panel("Momentum thickness", "x, m", "theta, mm", [("Wieghardt", r["x_m"], r["theta_m"] * 1e3)], [("ours, SST", w["x_m"][k], w["theta_m"][k] * 1e3)])]
for x in ("0.487", "1.437", "3.187", "4.987"):
    q, s = v.load(f"reference/u_{x}.csv"), v.load(f"out/u_{x}.csv")
    m.append(v.profile(f"Velocity profile, x = {x} m", v.at(q["y_m"], s["y_m"], s["u_Ue"]), q["u_Ue"], 1.0, "edge speed"))
    c = s["y_m"] < q["y_m"].max()
    pan.append(v.panel(f"Velocity, x = {x} m", "u/Ue", "y, m", [("Wieghardt", q["u_Ue"], q["y_m"])], [("ours, SST", s["u_Ue"][c], s["y_m"][c])]))
v.finish(m, pan, f"Friction at 23 stations within {m[0]['rms_pct']:.1f}% of its mean, and {m[1]['error_pct']:+.1f}% at the last one, on {int(g['cells'][-1]):,} cells.",
         "Not established. The experiment tripped its layer with a blunt leading edge and a wire, which is not modelled, and the source's shear velocities are rounded to 0.01 m/s, about 2% in friction.")
