import numpy as np, vkit as v
g = v.load("out/grid.csv")
m, pan, ad, au = [], [], [], []
S = (("0787", 0.787), ("1575", 1.575), ("2756", 2.756), ("4331", 4.331))
for k, x in S:
    s, t, u = v.load(f"out/p_{k}.csv"), v.load(f"reference/t_{k}.csv"), v.load(f"reference/u_{k}.csv")
    a, b = v.at(t["eta"], s["eta"], s["theta"]), v.at(u["eta"], s["eta"], s["F"])
    ad.append((a, t["theta"])); au.append((b, u["F"]))
cat = lambda L, i: np.concatenate([q[i] for q in L])
m.append(v.profile("Temperature, four heights", cat(ad, 0), cat(ad, 1), 1.0, "plate minus room temperature", headline=True,
         note="Three grids, theta at eta = 1, X = 4.331 in: " + ", ".join(f"{int(c):,} cells {x:.4f}" for c, x in zip(g["cells"], g["theta1_4331"]))))
m.append(v.profile("Velocity, four heights", cat(au, 0), cat(au, 1), 0.276, "Ostrach's peak, 0.276"))
for (k, x), (a, ra), (b, rb) in zip(S, ad, au):
    m.append(v.profile(f"Temperature, X = {x} in", a, ra, 1.0, "plate minus room temperature"))
    m.append(v.profile(f"Velocity, X = {x} in", b, rb, 0.276, "Ostrach's peak, 0.276"))
for k, x in S:
    s, t, u = v.load(f"out/p_{k}.csv"), v.load(f"reference/t_{k}.csv"), v.load(f"reference/u_{k}.csv")
    ok = s["eta"] < 5
    pan.append(v.panel(f"X = {x} in", "eta", "theta, and F'/0.276", [("Schmidt & Beckmann, theta", t["eta"], t["theta"]), ("velocity", u["eta"], u["F"] / 0.276)],
                       [("ours, theta", s["eta"][ok], s["theta"][ok]), ("ours, velocity", s["eta"][ok], s["F"][ok] / 0.276)]))
v.finish(m, pan, f"Temperature within {m[0]['rms_pct']:.1f} percent RMS of the plate to room difference over four heights, velocity within {m[1]['rms_pct']:.1f} percent of its peak.",
         f"Ours lies above the measured velocity over most of the layer, by {100*(v.load('out/p_4331.csv')['F'].max()/v.load('reference/u_4331.csv')['F'].max()-1):.0f} percent at the peak at the top station; the temperature profiles show no such offset. The grid study bounds the discretisation part; the cause of the velocity offset was not established. The report notes slight turbulence of the room air disturbing the outer part of the layer.")
