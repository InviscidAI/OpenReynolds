import numpy as np, vkit as v
g, o, r = v.load("out/grid.csv"), v.load("out/growth.csv"), v.load("reference/growth.csv")
w = (r["x_b"] >= 40) & (r["x_b"] <= 150); X = r["x_b"][w]
fit = lambda x, y: np.polyfit(x, y, 1)[0]
ours = fit(X, v.at(X, o["x_b"], o["yh_b"])); ref = fit(X, r["yh_b"][w]); d = r["x_b"] >= 5; far = r["x_b"] >= 20
m = [v.scalar("Growth rate of the half-width, dy_1/2 / dx", ours, ref, "", headline=True, note="Straight line through x/b = 40, 70, 100 and 150 on both. Grids (a line through the run's own stations over the same range): " + ", ".join(f"{int(c):,} cells {s:.4f}" for c, s in zip(g["cells"], g["slope"]))),
     v.profile("Half-width, x/b = 20 to 200", v.at(r["x_b"][far], o["x_b"], o["yh_b"]), r["yh_b"][far], r["yh_b"].max(), "largest measured half-width"),
     v.profile("Maximum velocity, x/b = 5 to 200", v.at(r["x_b"][d], o["x_b"], o["um"]), r["um"][d], 1.0, "inlet velocity"),
     v.profile("Skin friction, x/b = 20 to 200", v.at(r["x_b"][far], o["x_b"], o["cf"]), r["cf"][far], float(np.mean(r["cf"][far])), "mean measured cf", note="Upstream of x/b = 20 the measured jet is still laminar or in transition, which this model does not represent.")]
pan = [v.panel("Half-width", "x/b", "y_1/2 / b", [("Eriksson et al.", r["x_b"], r["yh_b"])], [("ours, SST", o["x_b"], o["yh_b"])]),
       v.panel("Maximum velocity", "x/b", "Um/U0", [("measured", r["x_b"], r["um"])], [("ours, SST", o["x_b"], o["um"])]),
       v.panel("Skin friction", "x/b", "cf (on local Um)", [("measured", r["x_b"], r["cf"])], [("ours, SST", o["x_b"], o["cf"])])]
for x in (40, 100, 150):
    s, q = v.load(f"out/u_{x}.csv"), v.load(f"reference/u_{x}.csv"); k = q["y_yh"] < 2
    m.append(v.profile(f"Velocity profile, x/b = {x}", v.at(q["y_yh"][k], s["y_yh"], s["u"]), q["u"][k], 1.0, "local maximum velocity", note="Heights up to two half-widths, each over its own half-width and maximum."))
    pan.append(v.panel(f"x/b = {x}", "U/Um", "y / y_1/2", [("measured", q["u"][k], q["y_yh"][k])], [("ours, SST", s["u"][s["y_yh"] < 2.2], s["y_yh"][s["y_yh"] < 2.2])]))
v.finish(m, pan, f"The wall jet's half-width grows at {ours:.4f} against a measured {ref:.4f} ({m[0]['error_pct']:+.1f} %); maximum velocity within {m[2]['rms_pct']:.1f} % rms of the inlet velocity out to 200 slot heights, skin friction within {m[3]['rms_pct']:.1f} % rms.",
         "The k-omega SST model in a two-dimensional tank; the discretisation part is bounded by the three grids. The jet's transition near the slot is not modelled. Not separated further.")
