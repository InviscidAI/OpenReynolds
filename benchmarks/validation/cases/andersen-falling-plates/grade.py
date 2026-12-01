import json, numpy as np, vkit as v
meta = json.load(open("out/meta.json")); runs = {r["job"]: r for r in meta["runs"]}
T = v.load("reference/table1.csv")
def ups(t, y):
    i = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
    return t[i] - y[i] * (t[i + 1] - t[i]) / (y[i + 1] - y[i])
def means(job, pl):
    """Averages over whole cycles, leaving out the first second of fall (0.8 s for the 1/5 plate)."""
    d = v.load(f"out/{job}.csv"); t = d["t_s"]
    if pl == "b14":
        z = ups(t, d["vx"]); z = z[z > 1.0]
        a, b = z[0], z[-1]; n = len(z) - 1
    else:
        # longest stretch of rolling in one direction, between whole half turns, an even number of them
        th = d["theta_rad"]; q = np.floor(th / np.pi)
        i = np.where((np.diff(q) != 0) & (t[1:] > (0.8 if pl == "b5" else 1.0)))[0]
        lev = np.maximum(q[i], q[i + 1]); sg = np.sign(q[i + 1] - q[i])
        tc = t[i] + (lev * np.pi - th[i]) / (th[i + 1] - th[i]) * (t[i + 1] - t[i])
        best, k = (0, 0), 0
        while k < len(tc):
            j = k
            while j + 1 < len(tc) and sg[j + 1] == sg[k] and lev[j + 1] == lev[j] + sg[k]:
                j += 1
            if j - k > best[1] - best[0]:
                best = (k, j)
            k = j + 1
        n2 = 2 * ((best[1] - best[0]) // 2)
        a, b = tc[best[0]], tc[best[0] + n2]; n = n2 / 2
    X = lambda y, q: np.interp(q, t, y)
    dt = b - a
    if pl == "b14":
        f = lambda y: np.trapezoid(np.abs(y[(t >= a) & (t <= b)]), t[(t >= a) & (t <= b)]) / dt if hasattr(np, "trapezoid") else np.trapz(np.abs(y[(t >= a) & (t <= b)]), t[(t >= a) & (t <= b)]) / dt
        return f(d["vx"]), (X(d["y_cm"], b) - X(d["y_cm"], a)) / dt, f(d["omega"]), n, 2 * np.pi * n / dt
    return abs(X(d["x_cm"], b) - X(d["x_cm"], a)) / dt, (X(d["y_cm"], b) - X(d["y_cm"], a)) / dt, abs(X(d["theta_rad"], b) - X(d["theta_rad"], a)) / dt, n, None
m = []
NM = {"b5": "tumbling, 1/5", "b8": "tumbling, 1/8", "b14": "fluttering, 1/14"}
for i, pl in enumerate(("b5", "b8", "b14")):
    vx, vy, om, n, W = means(pl + "_f", pl)
    gr = [g for g in ("c", "m", "f") if f"{pl}_{g}" in runs]
    note = "Grids: " + ", ".join(f"{runs[f'{pl}_{g}']['cells']:,} cells {-means(f'{pl}_{g}', pl)[1]:.2f}" for g in gr) + f". Averaged over {n:g} turns or swings" + (" in one direction" if pl != "b14" else "") + "."
    m.append(v.scalar(f"Descent speed, {NM[pl]}", -vy, -T["vy"][i], "cm/s", unc=T["dvy"][i], note=note))
    m.append(v.scalar(f"Horizontal speed, {NM[pl]}", vx, T["vx"][i], "cm/s", unc=T["dvx"][i], note="mean of the absolute value" if pl == "b14" else ""))
    m.append(v.scalar(f"Rotation rate, {NM[pl]}", om, T["omega"][i], "rad/s", unc=T["domega"][i], note="mean of the absolute value" if pl == "b14" else ""))
    if pl == "b14":
        e = v.load("reference/flutter.csv"); z = ups(e["t_s"], e["vx"])
        m.append(v.scalar("Swing frequency, fluttering, 1/14", W, 2 * np.pi * (len(z) - 1) / (z[-1] - z[0]), "rad/s", note="from the crossings of the horizontal velocity; the paper's own fit gives 9.8"))
nine = [q for q in m if not q["name"].startswith("Swing")]
m.insert(0, v.profile("Nine mean speeds and rotation rates, three plates", [q["ours"] / q["ref"] for q in nine], np.ones(9), 1.0, "each measured value", headline=True, note="ratio of ours to the measured value"))
# histories, shifted in time so that one zero crossing (flutter) or one spin maximum (tumble) coincides
ef, of = v.load("reference/flutter.csv"), v.load("out/b14_f.csv")
ze, zo = ups(ef["t_s"], ef["vx"])[0], [q for q in ups(of["t_s"], of["vx"]) if q > 1.0][0]
s = ze - zo
k = (of["t_s"] + s > 0.2) & (of["t_s"] + s < 3.6)
et, ot = v.load("reference/tumble.csv"), v.load("out/b5_f.csv")
sg = np.sign(np.mean(ot["omega"]))
pk = lambda t, y, a, b: t[(t > a) & (t < b)][np.argmax(y[(t > a) & (t < b)])]
P = 2 * np.pi / 25.5
s2 = pk(et["t_s"], et["vx"], .4, .4 + P) - pk(ot["t_s"], np.abs(ot["vx"]), 0.8, 0.8 + P)
k2 = (ot["t_s"] + s2 > .28) & (ot["t_s"] + s2 < 2.0)
pan = [v.panel("Fluttering plate, horizontal velocity", "time, s", "cm/s", [("Andersen et al. 2005", ef["t_s"][::4], ef["vx"][::4])], [("ours", of["t_s"][k] + s, of["vx"][k])], note="Our history is shifted in time to one zero crossing."),
       v.panel("Fluttering plate, vertical velocity", "time, s", "cm/s", [("Andersen et al. 2005", ef["t_s"][::4], ef["vy"][::4])], [("ours", of["t_s"][k] + s, of["vy"][k])]),
       v.panel("Fluttering plate, rotation rate", "time, s", "rad/s", [("Andersen et al. 2005", ef["t_s"][::4], ef["omega"][::4])], [("ours", of["t_s"][k] + s, of["omega"][k])]),
       v.panel("Tumbling plate 1/5, horizontal velocity", "time, s", "cm/s", [("Andersen et al. 2005", et["t_s"][::2], et["vx"][::2])], [("ours", ot["t_s"][k2] + s2, np.abs(ot["vx"][k2]))], note="Shifted in time to one velocity maximum."),
       v.panel("Tumbling plate 1/5, vertical velocity", "time, s", "cm/s", [("Andersen et al. 2005", et["t_s"][::2], et["vy"][::2])], [("ours", ot["t_s"][k2] + s2, ot["vy"][k2])]),
       v.panel("Tumbling plate 1/5, rotation rate", "time, s", "rad/s", [("Andersen et al. 2005", et["t_s"][::2], et["omega"][::2])], [("ours", ot["t_s"][k2] + s2, sg * ot["omega"][k2])])]
b5, b8, b14 = m[1], m[4], m[7]
v.finish(m, pan, f"Nine mean speeds and rotation rates of three plates are within {m[0]['rms_pct']:.0f}% of the measured ones (RMS). Descent speed is {b5['ours']:.1f}, {b8['ours']:.1f} and {b14['ours']:.1f} cm/s for the 1/5, 1/8 and 1/14 plates against measured {b5['ref']:.1f}, {b8['ref']:.1f} and {b14['ref']:.1f}; the 1/14 plate flutters and the other two tumble, as in the experiment.",
         "The 1/5 plate falls a quarter too slowly: its alternation of a long and a short glide, clear in the measured velocities, is nearly absent from ours. The model is two-dimensional in unbounded water, starts from rest at one release angle, and rounds the corners at a tenth of the thickness; the measured averages are over 10 to 20 drops. The 1/8 plate reverses its roll during the fall on every grid; its averages are over its longest stretch of rolling one way, and they depend on the grid and the release more than the other two. The spread between grids is given with each descent speed. Not established further.")
