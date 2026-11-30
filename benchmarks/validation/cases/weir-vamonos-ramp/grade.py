import json, numpy as np, vkit as v
meta = json.load(open("out/meta.json"))
TAG = {"free": ("f1", "f2", "f3"), "submerged": ("s1", "s2", "s3")}
info = dict(zip(("f0", "s0", "f1", "f2", "f3", "s1", "s2", "s3"), meta["grids"]))
P = 0.200
m, pan = [], []
for kind in TAG:
    r = v.load(f"reference/profile_{kind}.csv")
    S = {t: v.load(f"out/profile_{t}.csv") for t in TAG[kind]}
    for s in S.values():      # smooth water above the ramp: the water column. Aerated jump: the highest half-full cell, which the needle touches.
        s["z_m"] = np.where(s["x_m"] < 0.15, s["z_water_column_m"], s["z_m"])
    up = r["x_m"].argmin()
    xu, zu = r["x_m"][up], r["z_m"][up]
    head = {t: v.at([xu], s["x_m"], s["z_m"])[0] - P for t, s in S.items()}
    f = TAG[kind][-1]
    m.append(v.scalar(f"Head over the crest, {kind} tailwater", 1000 * head[f], 1000 * (zu - P), "mm", headline=(kind == "free"),
                      note="upstream end of the measured grid. Grids: " + ", ".join(f"{info[t]['cells']:,} cells {1000*head[t]:.2f}" for t in S)))
    s = S[f]
    m.append(v.profile(f"Water surface along the flume, {kind} tailwater", v.at(r["x_m"], s["x_m"], s["z_m"]), r["z_m"], zu - P, "measured head over the crest"))
    k = r["x_m"] < 0.2
    m.append(v.profile(f"Water surface upstream of the jump (x < 0.2 m), {kind} tailwater", v.at(r["x_m"][k], s["x_m"], s["z_m"]), r["z_m"][k], zu - P, "measured head over the crest"))
    w = (s["x_m"] > -0.4) & (s["x_m"] < 0.82)
    x = np.array([-0.4, 0, 0.396, 0.82])
    pan.append(v.panel(f"Water surface, {kind} tailwater", "distance from the crest, m", "height above the bed, m", [("VAMONOS weir 4, mean across the flume", r["x_m"], r["z_m"], r["sd_m"])], [("ours", s["x_m"][w], s["z_m"][w]), ("ramp", x[1:3], np.array([P, 0.0]))]))
    h = v.load(f"out/history_{f}.csv")
    pan.append(v.panel(f"Approach to steady state, {kind}", "time, s", "upstream level, m", [], [("ours, upstream", h["t_s"], h["z_up_m"])]))
h = m[0]
sub = [x for x in m if x["name"].startswith("Head over the crest, submerged")][0]
pf = [x["rms_pct"] for x in m if x["name"].startswith("Water surface along")]
v.finish(m, pan, f"The water surface over the ramp, through the jump and downstream follows the needle gauge to {pf[0]:.1f}% (free) and {pf[1]:.1f}% (submerged) of the head. Head over the crest is {h['ours']:.1f} mm against a measured {h['ref']:.1f} mm in free overflow at 28.0 l/s, and {sub['ours']:.1f} mm against {sub['ref']:.1f} mm with the submerged tailwater.",
         "The head is too high in both states and does not close with refinement, so it is not discretisation; a crest separation that a k-omega SST solve carries too large would do this, but the runs do not establish it. In the submerged state the two coarser grids settle in a different state, a wavy surface jet with a higher head; only the finest has the flat tailwater that was measured. The outlet is 1.8 m beyond the measured section and its level was corrected once, from a coarse first pass, towards the measured level at that section. The solve is two-dimensional, so the flume's side-wall boundary layers (50 cm wide flume) are absent.")
