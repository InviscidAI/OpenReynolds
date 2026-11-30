import numpy as np, vkit as v
g = v.load("out/grid.csv")
s = v.load("out/st_g3.csv")
m, pan, ratios = [], [], []
for u in ("127", "83", "43"):
    r = v.load(f"reference/st_{u}.csv")
    ref = r["St_1e3"] * (1 + r["dt"] / r["t_inf_R"]) ** 0.4
    sim = v.at(r["Rex_1e6"], s["Rex_1e6"], 1e3 * s["St"])
    ratios.append(np.mean(sim / ref))
    m.append(v.profile(f"Stanton number, {u} ft/s, 22 strips", sim, ref, np.mean(ref), "mean measured St", headline=(u == "127"),
             note="Three grids, St x 1000 at Re_x = 2e6: " + ", ".join(f"{int(c):,} cells {1e3*x:.3f}" for c, x in zip(g["cells"], g["St_at_2e6"])) if u == "127" else ""))
    ok = (s["Rex_1e6"] > .05) & (s["Rex_1e6"] < 1.03 * r["Rex_1e6"].max())
    pan.append(v.panel(f"{u} ft/s", "Re_x / 1e6", "1000 St (Tw/Tinf)^0.4", [("Reynolds, Kays & Kline 1958", r["Rex_1e6"], ref, 0.03 * ref)], [("ours, SST", s["Rex_1e6"][ok], 1e3 * s["St"][ok])]))
v.finish(m, pan, f"Local Stanton number within {m[0]['rms_pct']:.1f} percent RMS of the 127 ft/s run, {m[1]['rms_pct']:.1f} percent at 83 ft/s and {m[2]['rms_pct']:.1f} percent at 43 ft/s, against a stated 3 percent probable error.",
         f"The solution averages {100*(np.mean(ratios)-1):+.1f} percent of the measurements over the three runs. Between the two finest grids St moves by {100*abs(g["St_at_2e6"][2]/g["St_at_2e6"][1]-1):.1f} percent; the rest is the model and the strip to strip scatter of the data, not separated here.")
