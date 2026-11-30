import json, numpy as np, vkit as v
meta = json.load(open("out/meta.json"))
TE = 0.7561
SETS = [("01D", 0.030, ("a1", "a2")), ("03D", 0.090, ("b1", "b2")), ("05D", 0.150, ("c1", "c2", "c3"))]
tags = [t for s in SETS for t in s[2]]
info = dict(zip(tags, meta["grids"]))
def extremes(t, x):
    i = [k for k in range(1, len(x) - 1) if (x[k] - x[k - 1]) * (x[k + 1] - x[k]) <= 0 and abs(x[k]) > 0.02 and t[k] > 0.25]
    out = []
    for k in i:
        if not out or t[k] - out[-1][0] > 0.25:
            out.append((t[k], x[k]))
    return out
def period(t, x, n=4):
    """Mean period over the first n upward and downward zero crossings."""
    s = np.where(x[:-1] * x[1:] < 0)[0]
    z = t[s] - x[s] * (t[s + 1] - t[s]) / (x[s + 1] - x[s])
    return 2 * (z[2 * n] - z[0]) / (2 * n)
m, pan = [], []
for name, H0, gr in SETS:
    r = v.load(f"reference/{name}.csv")
    sims = {g: v.load(f"out/heave_{g}.csv") for g in gr}
    f = sims[gr[-1]]
    t, x = f["t_s"] / TE, f["z_m"] / H0
    er, ex = extremes(r["t_Te0"], r["x_H0"]), extremes(t, x)
    hd = name == "05D"
    notes = ", ".join(f"{info[g]['cells']:,} cells {extremes(sims[g]['t_s'] / TE, sims[g]['z_m'] / H0)[0][1]:.4f}" for g in gr)
    ci = 0.5 * np.mean((r["hi"] - r["lo"])[(r["t_Te0"] > 0.3) & (r["t_Te0"] < 1)])
    m.append(v.scalar(f"First trough, drop height {1000*H0:g} mm", ex[0][1], er[0][1], "x/H0", unc=ci, headline=hd, note="95% confidence bound of the mean of 4 runs. Grids: " + notes))
    m.append(v.scalar(f"Second crest, drop height {1000*H0:g} mm", ex[3][1], er[3][1], "x/H0", unc=ci))
    m.append(v.scalar(f"Damped period over four cycles, drop height {1000*H0:g} mm", period(t, x) * TE, period(r["t_Te0"], r["x_H0"]) * TE, "s"))
    k = r["t_Te0"] < min(t[-1], 8)
    m.append(v.profile(f"Heave history, drop height {1000*H0:g} mm", v.at(r["t_Te0"][k], t, x), r["x_H0"][k], 1.0, "drop height"))
    pan.append(v.panel(f"Drop height {1000*H0:g} mm", "t/Te0", "x3/H0", [("Kramer et al. 2021, mean of 4", r["t_Te0"][::6], r["x_H0"][::6])], [("ours", t, x)]))
h = [q for q in m if q.get("headline")][0]
rms = [q["rms_pct"] for q in m if q.get("kind") == "profile"]
v.finish(m, pan, f"First trough after the 150 mm drop at {h['ours']:.4f} of the drop height against a measured {h['ref']:.4f}; the whole heave histories differ by {rms[0]:.1f}, {rms[1]:.1f} and {rms[2]:.1f}% of the drop height (RMS) for 30, 90 and 150 mm.",
         "Grid study given with each trough. The solve is axisymmetric, so the basin's rectangular walls and any drift or pitch of the sphere are absent; the water is laminar. What is left over is not established.")
