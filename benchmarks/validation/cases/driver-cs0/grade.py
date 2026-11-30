import numpy as np, vkit as v
R = "reference/"
g, w, cf, cp = v.load("out/grid.csv"), v.load("out/wall.csv"), v.load(R + "cf.csv"), v.load(R + "cp.csv")
m = [v.profile("Wall pressure coefficient", v.at(cp["x_m"], w["x_m"], w["cp"]), cp["cp"], np.ptp(cp["cp"]), "measured range of Cp", headline=True,
               note="Cp at x = 0.1524 m on the grids: " + ", ".join(f"{int(c):,} cells {x:.4f}" for c, x in zip(g["cells"], g["cp_0.1524"]))),
     v.profile("Wall friction coefficient", v.at(cf["x_m"], w["x_m"], w["cf"]), cf["cf"], cf["cf"].max(), "measured friction ahead of the pressure rise")]
k = (w["x_m"] > -.5) & (w["x_m"] < .85)
pan = [v.panel("Wall pressure", "x, m", "Cp", [("Driver 1991", cp["x_m"], cp["cp"])], [("ours, SST", w["x_m"][k], w["cp"][k])]),
       v.panel("Wall friction", "x, m", "cf", [("Driver 1991", cf["x_m"], cf["cf"])], [("ours, SST", w["x_m"][k], w["cf"][k])])]
ST = ("-0.4572", "-0.3302", "-0.2286", "-0.1524", "-0.0762", "-0.0127", "0.0127", "0.0254", "0.0508", "0.1016", "0.1524", "0.2286", "0.3048")
for x in ST:
    r, q = v.load(R + f"u_{x}.csv"), v.load(f"out/u_{x}.csv")
    m.append(v.profile(f"Velocity profile, x = {x} m", v.at(r["y_m"], q["y_m"], q["u"]), r["u"], 1.0, "upstream speed",
                       note="Measured points beyond the outer streamline boundary of the domain are outside our range." ))
    if x in ("-0.3302", "-0.0762", "0.1016", "0.3048"):
        pan.append(v.panel(f"Velocity, x = {x} m", "u/Uinf", "distance from cylinder, m", [("Driver 1991", r["u"], r["y_m"])], [("ours, SST", q["u"], q["y_m"])]))
v.finish(m, pan, f"Wall pressure within {m[0]['rms_pct']:.1f}% of its measured range and friction within {m[1]['rms_pct']:.1f}% of its upstream value, on {int(g['cells'][-1]):,} cells; the computed bubble runs from x = {g['separation_m'][-1]:.3f} to {g['reattachment_m'][-1]:.3f} m.",
         "Not established. The measured friction changes sign between 0.013 and 0.102 m and again between 0.152 and 0.254 m; the computed bubble can be compared with that only to the spacing of the points.")
