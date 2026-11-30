import numpy as np, vkit as v
o, g, r = v.load("out/friction.csv"), v.load("out/grid.csv"), v.load("reference/friction.csv")
q = o["lambda"] / r["lambda"]
note = "Three grids at Re 1.02e6: " + ", ".join(f"{int(c)} cells {x:.6f}" for c, x in zip(g["cells"], g["lambda"]))
m = [v.profile("Friction factor relative to each measured value, Re 3.2e4 to 3.5e7", q, np.ones_like(q), 1.0, "measured friction factor", headline=True, note=note)]
for i in (2, 6, 11):
    m.append(v.scalar(f"Friction factor at Re {r['Re'][i]:.3g}", o["lambda"][i], r["lambda"][i]))
pan = [v.panel("Friction factor", "Re", "lambda", [("Superpipe", r["Re"], r["lambda"])], [("ours, SST", o["Re"], o["lambda"])], logx=True, logy=True),
       v.panel("Friction factor, ours over measured", "Re", "ratio", [("measured", r["Re"], np.ones_like(q))], [("ours, SST", o["Re"], q)], logx=True)]
for s, t in (("re99e3", "9.9e4"), ("re10e5", "1.0e6"), ("re77e5", "7.7e6"), ("re35e6", "3.5e7")):
    e, p = v.load(f"reference/profile_{s}.csv"), v.load(f"out/profile_{s}.csv")
    Rp = [0.5 * a * np.sqrt(b / 8) for a, b in zip(r["Re"], r["lambda"])][["re32e3", "re57e3", "re99e3", "re19e4", "re41e4", "re75e4", "re10e5", "re23e5", "re44e5", "re77e5", "re18e6", "re35e6"].index(s)]
    e["yplus"] = np.where(e["yplus"] > Rp, 2 * Rp - e["yplus"], e["yplus"])      # the traverse runs past the axis; fold it back
    m.append(v.profile(f"Velocity profile u+, Re {t}", v.at(np.log(e["yplus"]), np.log(p["yplus"]), p["uplus"]), e["uplus"], e["uplus"].max(), "highest measured u+"))
    k = p["yplus"] > 1
    pan.append(v.panel(f"Velocity, Re {t}", "y+", "u+", [("Superpipe", e["yplus"], e["uplus"])], [("ours, SST", p["yplus"][k], p["uplus"][k])], logx=True))
v.finish(m, pan, f"The friction factor of a smooth pipe is within {m[0]['rms_pct']}% RMS of the Superpipe's over three decades of Reynolds number (largest gap {100 * abs(q - 1).max():.1f}%), k-omega SST to the wall.",
         "The grids agree far more closely than that, so the gap is the turbulence model's. (The mesh check flags only the cells' aspect ratio, which has no effect on a flow that does not vary along the pipe.) The profiles are Pitot data without probe corrections, as distributed, so the points nearest the wall are the least certain.")
