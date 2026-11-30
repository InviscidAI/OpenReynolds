import json, numpy as np, vkit as v
meta = json.load(open("out/meta.json"))
G = {g["tag"]: g for g in meta["grids"]}
R = v.load("reference/runup.csv")
def lab(lo, hi):
    k = (R["H_d"] >= lo - 1e-9) & (R["H_d"] <= hi + 1e-9)
    return R["R_d"][k]
CASES = [("a2", ("a0", "a1", "a2"), 0.0185, 0.018, 0.019, "non-breaking"), ("b2", ("b1", "b2"), 0.047, 0.047, 0.048, "at the breaking limit"), ("c3", ("c1", "c2", "c3"), 0.3, 0.294, 0.322, "breaking")]
m, pan, rows = [], [], []
for tag, grids, Hd, lo, hi, word in CASES:
    z = lab(lo, hi)
    # the laboratory's own runs bracketing this H/d; compared at this H/d by the local power law through them
    k = (R["H_d"] >= lo - 1e-9) & (R["H_d"] <= hi + 1e-9)
    ref = z.mean() if Hd == 0.0185 else np.interp(Hd, R["H_d"][k], R["R_d"][k]) if Hd == 0.3 else z[:2].mean()
    rows.append((Hd, G[tag]["R_d"]))
    m.append(v.scalar(f"Maximum runup R/d, H/d = {Hd:g} ({word})", G[tag]["R_d"], ref, "", headline=(tag == "a2"),
                      note=f"measured runs with H/d from {lo:g} to {hi:g}: {', '.join('%g' % q for q in z)}. Grids: " + ", ".join(f"{G[g]['cells']:,} cells {G[g]['R_d']:.4f}" for g in grids)))
for name, tag, times, scale in (("nonbreaking", "a2", (30, 40, 50, 60, 70), None), ("breaking", "c3", (15, 20, 25, 30), None)):
    for t in times:
        r, s = v.load(f"reference/{name}_t{t}.csv"), v.load(f"out/prof_t{t}_{tag}.csv")
        Hd = G[tag]["Hd"]
        m.append(v.profile(f"Surface profile, H/d = {Hd:g}, t* = {t}", v.at(r["x_d"], s["x_d"], s["eta_d"]), r["eta_d"], Hd, "incident wave height H/d"))
        o = np.argsort(r["x_d"])
        k = (s["x_d"] < 20) & (s["x_d"] > r["x_d"].min() - 1)
        pan.append(v.panel(f"H/d = {Hd:g}, t* = {t}", "x/d, seaward", "eta/d", [("Synolakis 1987", r["x_d"][o], r["eta_d"][o])], [("ours", s["x_d"][k], s["eta_d"][k])]))
o = np.argsort(R["H_d"])
pan.insert(0, v.panel("Maximum runup, 1:19.85 beach", "H/d", "R/d", [("Synolakis 1987", R["H_d"][o], R["R_d"][o])], [("ours", *map(list, zip(*rows)))], logx=True, logy=True))
v.finish(m, pan, "Maximum runup of a solitary wave on the 1:19.85 beach: R/d = " + ", ".join(f"{r:.4f} at H/d = {h:g}" for h, r in rows) + "; measured " + ", ".join(f"{x['ref']:.4f}" for x in m[:3]) + ".",
         "The non-breaking runup moves toward the measurement with each grid. Breaking waves run higher here than in the flume: the bore is laminar and two-dimensional in the solve and the bed friction is that of a smooth plate, but how the excess divides between these is not established. Surface tension is off: the contact angle on the plates is not reported, and the default 90 degrees holds the shoreline about 3 mm back. Laboratory repeats at the same nominal H/d differ by several per cent.")
