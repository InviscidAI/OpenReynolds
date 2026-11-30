import numpy as np, vkit as v
R = {c: v.load(f"reference/u_{c}.csv") for c in "AB"}
L = {"A": "ring of one bore diameter", "B": "ring 0.04 bore diameters long"}
num = lambda t: float(t[1:].replace("m", "-").replace("p", "."))
m, pan = [], []
for c in "AB":
    g, r, ax = v.load(f"out/grid_{c}.csv"), R[c], v.load(f"out/axis_{c}.csv")
    st = [k for k in r if k != "r_R"]
    X = np.array([num(k) for k in st]); w = np.array([r[k][0] for k in st]); s = X > 3
    X, w = X[s], w[s]; i = [i for i in range(len(X) - 1) if w[i] < 0 <= w[i + 1]][0]
    ref = X[i] - w[i] * (X[i + 1] - X[i]) / (w[i + 1] - w[i])
    m.append(v.scalar(f"Reattachment, {L[c]}", g["xr_H"][-1], ref, "H", headline=c == "A",
                      note=f"Measured: interpolated between the stations at {X[i]:g} and {X[i+1]:g} H. Grids: " + ", ".join(f"{int(a):,} cells {b:.2f}" for a, b in zip(g["cells"], g["xr_H"]))))
    sim, ref_ = [], []
    for k in st:
        if abs(num(k)) < 0.1: continue  # the two planes of the ring's own faces
        o = v.load(f"out/u_{c}_{k}.csv"); sim += list(v.at(r["r_R"], o["r_R"], o["u"])); ref_ += list(r[k])
    m.append(v.profile(f"Axial velocity, all stations, {L[c]}", sim, ref_, 1.0, "maximum centreline velocity"))
    cl = np.array([r[k][-1] for k in st]); xs = np.array([num(k) for k in st]); q = xs > 0
    m.append(v.profile(f"Centreline velocity behind the ring, {L[c]}", v.at(xs[q], ax["x_H"], ax["u"]), cl[q], 1.0, "maximum centreline velocity"))
    a = (ax["x_H"] > -20) & (ax["x_H"] < 34)
    pan.append(v.panel(f"Centreline, {L[c]}", "x/H", "U/Umax", [("Durst and Wang", np.where(xs < 0, xs - (2 if c == "A" else .08), xs), cl)], [("ours, SST", ax["x_H"][a], ax["u"][a])]))
    for k in ("x2", "x6"):
        o = v.load(f"out/u_{c}_{k}.csv")
        pan.append(v.panel(f"x/H = {k[1:]}, {L[c]}", "U/Umax", "r/R", [("measured", r[k], r["r_R"])], [("ours, SST", o["u"], o["r_R"])]))
v.finish(m, pan, f"Reattachment {m[0]['ours']:.2f} step heights behind the long ring against {m[0]['ref']:.2f} interpolated from the measured near-wall velocity, and {m[3]['ours']:.2f} against {m[3]['ref']:.2f} behind the thin one; velocity profiles within {m[1]['rms_pct']:.1f} % and {m[4]['rms_pct']:.1f} % of the maximum velocity.",
         "The k-omega SST model; the part due to the grid is bounded by the three grids. Not established further.")
