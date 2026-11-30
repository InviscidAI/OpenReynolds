import numpy as np, vkit as v
g = v.load("out/grid.csv")
S = ("1.01", "1.05", "1.20", "1.40", "1.80", "2.19", "3.00")
m, pan, d = [], [], []
for x in S:
    r, s = v.load(f"reference/wake_{x}.csv"), v.load(f"out/wake_{x}.csv")
    m.append(v.profile(f"Velocity profile, x/c = {x}", v.at(r["y_c"], s["y_c"], s["u"]), r["u"], 1.0, "freestream speed"))
    d.append((float(x), r["u"].min(), s["u"].min()))
    if x != "1.80":
        k = (s["y_c"] > r["y_c"].min() - .01) & (s["y_c"] < r["y_c"].max() + .01)
        pan.append(v.panel(f"x/c = {x}", "u/Uinf", "y/c", [("Nakayama 1985", r["u"], r["y_c"])], [("ours, SST", s["u"][k], s["y_c"][k])]))
d = np.array(d)
m.insert(0, v.profile("Lowest wake velocity, seven stations", d[:, 2], d[:, 1], 1.0, "freestream speed", headline=True,
                      note="At x/c = 1.40 on the grids: " + ", ".join(f"{int(c):,} cells {x:.4f}" for c, x in zip(g["cells"], g["umin_1.40"]))))
m.insert(1, v.scalar("Lowest wake velocity, x/c = 1.40", d[3, 2], d[3, 1], "Uinf"))
pan.append(v.panel("Lowest wake velocity", "x/c", "u/Uinf", [("Nakayama 1985", d[:, 0], d[:, 1])], [("ours, SST", d[:, 0], d[:, 2])]))
v.finish(m, pan, f"Lowest wake velocity at seven stations within {m[0]['rms_pct']:.1f}% of the freestream speed, on {int(g['cells'][-1]):,} cells.",
         f"The wake velocity at x/c = 1.40 still falls by {100 * (1 - g['umin_1.40'][-1] / g['umin_1.40'][-2]):.1f}% between the last two grids, because NASA's grid is coarse along the wake. The measured speed outside the wake is about 1% below ours at the last two stations. The boundary layers are tripped at 16% and 5% chord in the experiment and turbulent throughout here. The split between these is not established.")
