import json, numpy as np, vkit as v
meta = json.load(open("out/meta.json"))
T = ("m1", "m2", "m3")
info = dict(zip(T, meta["grids"]))
r = v.load("reference/history.csv")
L = {t: v.load(f"out/levels_{t}.csv") for t in T}
PR = {t: v.load(f"out/pressure_{t}.csv") for t in T}
# The spreadsheet's H1 is the gauge the front reaches first: the one nearest the dam, x = 1.488 m. Ours is numbered from the far wall.
MAP = {"H1": "H3", "H2": "H2", "H3": "H1", "H4": "H4"}
X = {"H1": 1.488, "H2": 0.992, "H3": 0.496, "H4": 2.638}
m, pan = [], []
f = T[-1]
k = np.unique(np.searchsorted(r["t_s"], np.arange(0, 5.99, 0.02)))          # every 20 ms: the record is kept denser around the impact
res = {t: v.rms(v.at(r["t_s"][k], L[t]["t_s"], L[t]["H4"]), r["H4"][k]) / 0.55 * 100 for t in T}
for n in ("H4", "H2", "H1", "H3"):
    s = v.at(r["t_s"][k], L[f]["t_s"], L[f][MAP[n]])
    m.append(v.profile(f"Water level {n} (x = {X[n]:g} m), 0 to 6 s", s, r[n][k], 0.55, "initial depth", headline=(n == "H4"),
                       note=("Grids: " + ", ".join(f"{info[t]['cells']:,} cells {res[t]:.2f}%" for t in T)) if n == "H4" else ""))
    w = np.unique(np.searchsorted(r["t_s"], np.arange(0, 6, 0.05)))
    pan.append(v.panel(f"Water level {n}, x = {X[n]:g} m", "time, s", "height, m", [("MARIN experiment", r["t_s"][w], r[n][w])], [("ours", L[f]["t_s"], L[f][MAP[n]])]))
for n in ("P1", "P3", "P5", "P7"):
    s = PR[f]
    if n in ("P1", "P3"):
        a, b = (s["t_s"] > 0.3) & (s["t_s"] < 0.75), (r["t_s"] > 0.3) & (r["t_s"] < 0.75)
        m.append(v.scalar(f"First impact peak at {n}", s[n][a].max() / 1000, r[n][b].max() / 1000, "kPa", note="Grids: " + ", ".join(f"{info[t]['cells']:,} cells {PR[t][n][(PR[t]['t_s']>.3)&(PR[t]['t_s']<.75)].max()/1000:.2f}" for t in T)))
        if n == "P1":
            m.append(v.scalar("Time of the first impact peak at P1", s["t_s"][a][s[n][a].argmax()], r["t_s"][b][r[n][b].argmax()], "s"))
    late = (r["t_s"] > 0.8) & (r["t_s"] < 6)
    m.append(v.profile(f"Pressure at {n}, 0.8 to 6 s", v.at(r["t_s"][late], s["t_s"], s[n]), r[n][late], np.nanmax(r[n][late]), "largest measured value in that window"))
    w = np.unique(np.searchsorted(r["t_s"], np.r_[np.arange(0, 6, 0.05), np.arange(0.38, 0.6, 0.008)]))
    pan.append(v.panel(f"Pressure at {n}", "time, s", "kPa", [("MARIN experiment", r["t_s"][w], r[n][w] / 1000)], [("ours", s["t_s"], s[n] / 1000)]))
v.finish(m, pan, f"The reservoir level follows the record to {m[0]['rms_pct']:.1f}% of the initial depth (RMS over 6 s) and the level before the box to {m[1]['rms_pct']:.1f}%, on {meta['cells']:,} cells.",
         "Half the tank is solved, with a symmetry plane on the centreline; the gate is removed instantly. The impact peak is sensitive to grid and to the gate, and after about 4 s the returning wave is breaking and full of air. How the difference divides between these is not established.")
