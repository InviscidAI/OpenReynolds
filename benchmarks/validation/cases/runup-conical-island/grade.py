import json, numpy as np, vkit as v
meta = json.load(open("out/meta.json"))
TAG = {"A": ("a1", "a2"), "C": ("c0", "c1")}
info = dict(zip(TAG["A"] + TAG["C"], meta["grids"]))
m, pan = [], []
for c in "AC":
    r = v.load(f"reference/runup_{c}.csv")
    th = np.abs((r["deg"] - 90 + 180) % 360 - 180)          # angle from the lee; the solve is symmetric about the wave's axis
    def ours(t):
        s = v.load(f"out/runup_{t}.csv")
        return np.array([s["R_cm"][np.argmin(abs(s["theta_from_lee_deg"] - a))] for a in th]), s
    f = TAG[c][-1]
    o, s = ours(f)
    pk = r["R_cm"].max()
    rm = {t: 100 * v.rms(ours(t)[0], r["R_cm"]) / pk for t in TAG[c]}
    m.append(v.profile(f"Case {c}: runup around the island, 24 stations", o, r["R_cm"], pk, "largest measured runup", headline=(c == "C"),
                       note="Grids: " + ", ".join(f"{info[t]['cells']:,} cells {rm[t]:.1f}%" for t in TAG[c])))
    for a, n in ((180.0, "front (270 deg)"), (0.0, "lee (90 deg)")):
        m.append(v.scalar(f"Case {c}: runup at the {n}", o[np.argmin(abs(th - a))], r["R_cm"][np.argmin(abs(th - a))], "cm"))
    i = np.argsort(s["theta_from_lee_deg"])
    pan.append(v.panel(f"Case {c}: runup around the island", "angle from the lee, deg", "runup, cm", [("Briggs et al. 1995, both sides", th, r["R_cm"])], [("ours", s["theta_from_lee_deg"][i], s["R_cm"][i])]))
    g, q = v.load(f"reference/gauges_{c}.csv"), v.load(f"out/gauges_{f}.csv")
    w = g["t_s"] < 31
    off = g["t_s"][w][g["g4"][w].argmax()] - q["t_s"][q["g4"][q["t_s"] < 5].argmax()]
    H = g["g4"][w].max()
    m.append(v.scalar(f"Case {c}: incident crest at gauge 4", 100 * q["g4"][q["t_s"] < 5].max(), 100 * H, "cm", note="the wave starts at the measured height H/d of NTHMP BP6, not at this crest"))
    for n in ("g6", "g9", "g16", "g22"):
        k = (g["t_s"] >= off) & (g["t_s"] <= off + q["t_s"][-1])
        base = g[n][:50].mean()
        m.append(v.profile(f"Case {c}: surface record at gauge {n[1:]}", v.at(g["t_s"][k], q["t_s"] + off, q[n]), g[n][k] - base, H, "measured incident crest"))
        pan.append(v.panel(f"Case {c}, gauge {n[1:]}", "laboratory time, s", "surface, cm", [("USACE basin", g["t_s"][k], 100 * (g[n][k] - base))], [("ours", q["t_s"] + off, 100 * q[n])]))
v.finish(m, pan, f"Runup around the island differs from the 24 measured stations by {[x for x in m if x.get('headline')][0]['rms_pct']:.1f}% of the largest runup for the larger wave (H/d = 0.181) and by {m[0]['rms_pct']:.1f}% for the smaller (H/d = 0.045).",
         "Case C closes with the grid (15 to 11%) and its incident crest at gauge 4 still arrives 12% low on the finer one, so part of that shortfall is the solve's damping of a steep wave. Case A's runup does not move toward the measurement with the grid: the solve runs about half a centimetre high on the flanks and in the lee, and the cause is not established. Half the island is solved, with a plane first-order solitary wave of the measured height and one clock offset per case from gauge 4; the basin's finite wavemaker and absorbing walls are absent. The measured record of gauge 9 is clipped at both ends in case C.")
