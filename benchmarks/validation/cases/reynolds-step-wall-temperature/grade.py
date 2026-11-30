import numpy as np, vkit as v
g = v.load("out/grid.csv")
m, pan, ratios = [], [], []
for u, s, name in (("0506", "0506", "Re_l 0.506e6"), ("0509", "0509", "Re_l 0.509e6"), ("1000", "1000", "Re_l 1.00e6, 30e3 lb/hr ft2"), ("1000b", "1000", "Re_l 1.00e6, 19e3 lb/hr ft2")):
    r, o = v.load(f"reference/st_{u}.csv"), v.load(f"out/st_{s}_g3.csv")
    ref = r["St_1e3"] * (1 + r["dt"] / r["t_inf_R"]) ** 0.4
    sim = v.at(r["Rex_1e6"], o["Rex_1e6"], 1e3 * o["St"])
    ratios.append(np.mean(sim / ref))
    m.append(v.profile(f"Stanton number, {name}, {len(ref)} strips", sim, ref, np.mean(ref), "mean measured St", headline=(u == "0506"),
             note="Three grids, St x 1000 on the first heated strip: " + ", ".join(f"{int(c):,} cells {1e3*x:.3f}" for c, x in zip(g["cells"], g["St_at_0p569e6"])) if u == "0506" else ""))
    ok = (o["Rex_1e6"] < 1.03 * r["Rex_1e6"].max()) & (1e3 * o["St"] < 1.3 * ref.max())
    pan.append(v.panel(name, "Re_x / 1e6", "1000 St (Tw/Tinf)^0.4", [("Reynolds, Kays & Kline 1958", r["Rex_1e6"], ref, 0.03 * ref)], [("ours, SST", o["Rex_1e6"][ok], 1e3 * o["St"][ok])]))
v.finish(m, pan, "Local Stanton number downstream of a wall temperature step within " + ", ".join(f"{x['rms_pct']:.1f}" for x in m) + " percent RMS in four runs, against a stated 3 percent probable error.",
         f"The solution averages {100*(np.mean(ratios)-1):+.1f} percent of the measurements over the four runs. Between the two finest grids St moves by {100*abs(g["St_at_0p569e6"][2]/g["St_at_0p569e6"][1]-1):.1f} percent; the split between the model and the data scatter is not established.")
