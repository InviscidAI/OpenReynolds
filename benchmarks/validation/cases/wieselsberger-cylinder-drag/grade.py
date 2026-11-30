import numpy as np, vkit as v, json
o, r = v.load("out/cd.csv"), v.load("reference/cd.csv")
meta = json.load(open("out/meta.json"))
g1, g2 = v.load("out/grid_12.3.csv"), v.load("out/grid_103.csv")
ours = 10 ** v.at(np.log10(r["Re"]), np.log10(o["Re"]), np.log10(o["Cd"]))
note = "Three grids, Re 12.3: " + ", ".join(f"{x:.4f}" for x in g1["Cd"]) + "; Re 103: " + ", ".join(f"{x:.4f}" for x in g2["Cd"]) + f"; Re 4.14 with the far boundary at 200 instead of 100 diameters: {meta['cd_re4_far200']:.4f} against {o['Cd'][0]:.4f}"
m = [v.profile("Drag coefficient relative to each measured point, Re 4.1 to 162", ours / r["Cd"], np.ones_like(ours), 1.0, "measured drag coefficient", headline=True, note=note)]
for q in (9.35, 103):
    i = int(np.argmin(abs(np.log(r["Re"] / q))))
    m.append(v.scalar(f"Drag coefficient at Re {r['Re'][i]:.0f}", ours[i], r["Cd"][i]))
pan = [v.panel("Cylinder drag", "Re", "Cd", [("Wieselsberger 1921", r["Re"], r["Cd"])], [("ours, 2D laminar", o["Re"], o["Cd"])], logx=True, logy=True)]
bias = 100 * (np.nanmean(ours / r["Cd"]) - 1)
v.finish(m, pan, f"The drag coefficient is within {m[0]['rms_pct']}% RMS of Wieselsberger's points from Re 4 to 162, {abs(bias):.1f}% {'below' if bias < 0 else 'above'} them on average.",
         "The wires hung as a pendulum across the edge of a free air stream, and the report gives no uncertainty; reading the log-log figure adds about 1% in drag and 2% in Re. The rest is not established.")
