import json, numpy as np, vkit as v
meta = json.load(open("out/meta.json"))
T = ("m1", "m2")
info = dict(zip(T, meta["grids"]))
r, g = v.load("reference/runup.csv"), v.load("reference/gauges.csv")
runs = np.array([r[f"r{i}"] for i in range(1, 7)])
f = T[-1]
S = {t: v.load(f"out/runup_{t}.csv") for t in T}
m, pan = [], []
for i, n in enumerate(("valley, y = 1.880 m", "y = 2.206 m", "y = 2.320 m")):
    x = runs[:, i] * 100
    m.append(v.scalar(f"Maximum runup, {n}", 100 * S[f]["R_m"][i], x.mean(), "cm", unc=2 * x.std(ddof=1), headline=(i == 0),
                      note="mean and two standard deviations of six runs. Grids: " + ", ".join(f"{info[t]['cells']:,} cells {100*S[t]['R_m'][i]:.2f}" for t in T)))
q = v.load(f"out/gauges_{f}.csv")
k = (g["t_s"] > 0) & (g["t_s"] <= 22.5)
for n, y in (("g5", 1.196), ("g7", 1.696), ("g9", 2.196)):
    e = g[n][k] - g[n][g["t_s"] < 5].mean()
    s = v.at(g["t_s"][k], q["t_s"], q[n])
    q18 = g["t_s"][k] < 18
    m.append(v.profile(f"Surface record at gauge {n[1:]}, 0 to 18 s", s[q18], e[q18], e.max(), "largest measured elevation at that gauge", note="before waves re-reflected by the solve's seaward boundary reach the gauge"))
    m.append(v.profile(f"Surface record at gauge {n[1:]}, 0 to 22.5 s", s, e, e.max(), "largest measured elevation at that gauge"))
    m.append(v.scalar(f"First crest at gauge {n[1:]}", np.nanmax(s), e.max(), "cm"))
    pan.append(v.panel(f"Gauge {n[1:]} (x = 4.521, y = {y} m)", "time, s", "surface, cm", [("Matsuyama and Tanaka 2001", g["t_s"][k][::2], e[::2])], [("ours", q["t_s"], q[n])]))
pan.append(v.panel("Maximum runup, six measured runs", "station across the beach, m", "runup, cm", [("measured", np.repeat(r["y_m"], 6), 100 * runs.T.ravel())], [("ours", r["y_m"], 100 * S[f]["R_m"])]))
inp = v.load("input.csv")
pan.append(v.panel("Level at the seaward boundary", "time, s", "surface, cm", [("prescribed record", inp["t_s"][::3], 100 * inp["eta_m"][::3])], [("ours, 3 cm inside", q["t_s"], q["inlet"])]))
w = v.load(f"out/wetline_{f}.csv")
pan.append(v.panel("Height of the wetted line", "y, m", "highest wetted bed on each line, cm", [("measured runs", np.repeat(r["y_m"], 6), 100 * runs.T.ravel())], [("ours", w["y"], 100 * w["z"])]))
h = m[0]
r18 = [x["rms_pct"] for x in m if x["name"].endswith("0 to 18 s")]
v.finish(m, pan, f"The first wave at the three gauges is followed to {min(r18):.0f} to {max(r18):.0f}% of the measured crest. Maximum runup in the valley is {h['ours']:.1f} cm against a measured {h['ref']:.1f} cm (six runs, two standard deviations {h['ref_uncertainty']:.1f}); at the two stations beside it the runup is {m[1]['ours']:.1f} and {m[2]['ours']:.1f} cm against {m[1]['ref']:.1f} and {m[2]['ref']:.1f}.",
         "The valley runup still rises with the grid (6.5 to 7.4 cm), and the valley is only a few cells wide, so part of the shortfall is resolution. The incident record enters as a volume flux under the surface at the seaward end, from the progressive long-wave relation u = 2(c - c0); that boundary reflects what comes back, so from about 14 s the level there, and from about 18 s the level at the gauges, stands above the record. Runup is the highest bed point wetted within 10 cm in x and 3 cm in y of the published station, read on a 12.5 mm grid over a 14 mm terrain. checkMesh flags a few skewed faces on the terrain on both grids.")
