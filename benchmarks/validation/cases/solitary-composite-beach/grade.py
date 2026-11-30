import json, numpy as np, vkit as v
meta = json.load(open("out/meta.json"))
TAG = {"A": ("a1", "a2", "a3"), "B": ("b1", "b2", "b3")}
info = dict(zip(TAG["A"] + TAG["B"], meta["grids"]))
R = {"A": 2.74, "B": 45.72}
m, pan = [], []
for c in "AB":
    f = TAG[c][-1]
    g = {t: info[t] for t in TAG[c]}
    m.append(v.scalar(f"Case {c}: maximum runup on the wall", 100 * g[f]["runup_m"], R[c], "cm", headline=(c == "A"),
                      note=f"actual H/d = {g[f]['Hd']:g}. Grids: " + ", ".join(f"{g[t]['cells']:,} cells {100*g[t]['runup_m']:.2f}" for t in TAG[c])))
    r, s = v.load(f"reference/gauges_{c}.csv"), v.load(f"out/gauges_{f}.csv")
    # one clock offset, from the crest at gauge 4
    off = r["t_s"][r["G4"][r["t_s"] < 275].argmax()] - s["t_s"][s["G4"][s["t_s"] < 8].argmax()]
    H = r["G4"][r["t_s"] < 275].max()
    m.append(v.scalar(f"Case {c}: incident crest at gauge 4", 100 * s["G4"][s["t_s"] < 8].max(), 100 * H, "cm", note="the wave starts with the height of run3abc.txt, not with this crest"))
    for n in ("G5", "G6", "G7", "G8", "G9", "G10"):
        k = (r["t_s"] >= s["t_s"][0] + off) & (r["t_s"] <= s["t_s"][-1] + off)
        m.append(v.profile(f"Case {c}: surface record at {n}", v.at(r["t_s"][k], s["t_s"] + off, s[n]), r[n][k] - r[n][:40].mean(), H, "measured incident crest"))
    for n in ("G5", "G7", "G9", "G10") if c == "A" else ("G5", "G7", "G9", "G10"):
        k = (r["t_s"] >= s["t_s"][0] + off) & (r["t_s"] <= s["t_s"][-1] + off)
        pan.append(v.panel(f"Case {c}, gauge {n[1:]}", "laboratory time, s", "surface, cm", [("USACE flume", r["t_s"][k][::2], 100 * (r[n][k][::2] - r[n][:40].mean()))], [("ours", s["t_s"] + off, 100 * s[n])]))
h = m[0]
b = [x for x in m if x["name"].startswith("Case B: maximum")][0]
ga = [x["rms_pct"] for x in m if x["name"].startswith("Case A: surface")]
gb = [x["rms_pct"] for x in m if x["name"].startswith("Case B: surface")]
v.finish(m, pan, f"Surface records at six gauges follow the measured ones to {min(ga):.0f} to {max(ga):.0f}% (case A) and {min(gb):.0f} to {max(gb):.0f}% (case B) of the incident crest. Runup on the end wall is {h['ours']:.2f} cm against a measured {h['ref']:.2f} cm in case A and {b['ours']:.1f} cm against {b['ref']:.1f} cm in case B.",
         "Case A's runup does not change with the grid, so its shortfall is not discretisation; the cause is not established. Case B's wave breaks at the wall and throws up a thin jet whose height still grows with every refinement, so that number is not converged. Each wave starts as a first-order solitary wave of the measured height on the flat, and one clock offset per case aligns the crest at gauge 4. Case C (H/d = 0.70) is not attempted: the first-order profile is not a solution at that height.")
