import json, numpy as np, vkit as v
meta = json.load(open("out/meta.json"))
ORDER = ("o1", "o2", "p1", "p2", "w1", "w2", "w3")
info = dict(zip(ORDER, meta["grids"]))
SETS = [("oil", "3D", ("p1", "p2")), ("oil", "2D", ("o1", "o2")), ("water", "2D", ("w1", "w2", "w3"))]
PER = {"oil": 1.5353, "water": 1.6295}
WORD = ["first", "second", "third", "fourth"]
m, pan = [], []
for fl, dim, tags in SETS:
    r, rep = v.load(f"reference/pressure_{fl}.csv"), v.load(f"reference/peaks_{fl}.csv")
    t0 = []                                            # the four impacts of the published record
    for k in range(4):
        w = abs(r["t_s"] - 2.4 - k * PER[fl]) < 0.4
        t0.append(r["t_s"][w][np.argmax(r["p_mbar"][w])])
    S = {t: v.load(f"out/p_{t}.csv") for t in tags}
    P = {t: [s["p_mbar"][abs(s["t_s"] - a) < 0.3].max() for a in t0 if a + 0.3 < s["t_s"][-1]] for t, s in S.items()}
    f = tags[-1]
    s = S[f]
    for k, best in enumerate(P[f]):
        x = rep[f"pk{k+1}"]
        m.append(v.scalar(f"{fl.capitalize()}, {dim}: {WORD[k]} impact peak", best, x.mean(), "mbar", unc=2 * x.std(ddof=1), headline=(fl == "oil" and dim == "3D" and k == 0),
                          note="mean and two standard deviations of 102 repeat runs" + (". Grids: " + ", ".join(f"{info[g]['cells']:,} cells {P[g][0]:.2f}" for g in tags) if k == 0 else "")))
    q = r["t_s"] < 2.0
    m.append(v.profile(f"{fl.capitalize()}, {dim}: first swell, before any impact (t < 2 s)", v.at(r["t_s"][q], s["t_s"], s["p_mbar"]), r["p_mbar"][q], r["p_mbar"][q].max(), "largest measured pressure in that window"))
    q = r["t_s"] < s["t_s"][-1]
    m.append(v.profile(f"{fl.capitalize()}, {dim}: whole pressure record", v.at(r["t_s"][q], s["t_s"], s["p_mbar"]), r["p_mbar"][q], rep["pk1"].mean(), "mean first impact peak"))
    for a, b, ttl in ((0, s["t_s"].max(), "record"), (t0[0] - 0.15, t0[0] + 0.5, "first impact")):
        kr, ks = (r["t_s"] >= a) & (r["t_s"] <= b), (s["t_s"] >= a) & (s["t_s"] <= b)
        st = max(1, kr.sum() // 350)
        pan.append(v.panel(f"{fl.capitalize()}, {dim} solve, {ttl}", "time, s", "pressure at sensor 1, mbar", [("experiment", r["t_s"][kr][::st], r["p_mbar"][kr][::st])], [("ours", s["t_s"][ks], s["p_mbar"][ks])]))
h = [x for x in m if x.get("headline")][0]
w = [x for x in m if x["name"].startswith("Water, 2D: first impact")][0]
sw = {x["name"].split(":")[0]: x["rms_pct"] for x in m if "first swell" in x["name"]}
v.finish(m, pan, f"First oil impact on the side wall {h['ours']:.2f} mbar against a measured {h['ref']:.2f} (two standard deviations {h['ref_uncertainty']:.2f} over 102 repeats); first water impact {w['ours']:.1f} against {w['ref']:.1f} (two standard deviations {w['ref_uncertainty']:.1f}).",
         f"Water is followed before any impact (to {sw['Water, 2D']:.0f}% of the first swell) and its first impact lies inside the scatter of the repeats, which is 20 to 35% of the peak. In oil the two-dimensional solve arrives about 0.05 s early and strikes at {[x for x in m if x['name'].startswith('Oil, 2D: first impact')][0]['ours']:.0f} mbar; with the real 62 mm width and its side walls it strikes at {h['ours']:.1f} mbar, so the walls' friction is a large part of the experiment. The plateau after the oil impact still stands about 1.5 mbar high, and the cause of that remainder is not established. Single samples such as the second water impact come from air cavities closing in an incompressible two-dimensional solve.")
