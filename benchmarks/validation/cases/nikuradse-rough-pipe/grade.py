import numpy as np, vkit as v
o, g, r = v.load("out/friction.csv"), v.load("out/grid.csv"), v.load("reference/friction.csv")
lam = 10 ** r["log_100lambda"] / 100
q = o["lambda"] / lam
ks = sorted(set(r["r_k"]), reverse=True)
note = "Three grids: " + "; ".join(f"r/k {k:g}: " + ", ".join(f"{x:.5f}" for x in g["lambda"][g["r_k"] == k]) for k in ks)
m = [v.profile("Resistance factor relative to each measured value, all six roughnesses", q, np.ones_like(q), 1.0, "measured resistance factor", headline=True, note=note)]
for k in ks:
    s = r["r_k"] == k
    m.append(v.profile(f"Resistance factor, r/k = {k:g}", q[s], np.ones(s.sum()), 1.0, "measured resistance factor"))
pan = [v.panel("Sand-roughened pipes", "Re", "lambda", [(f"r/k = {k:g}", 10 ** r["log_Re"][r["r_k"] == k], lam[r["r_k"] == k]) for k in ks],
               [(f"ours, {k:g}", np.sort(10 ** o["log_Re"][o["r_k"] == k]), o["lambda"][o["r_k"] == k][np.argsort(o["log_Re"][o["r_k"] == k])]) for k in ks], logx=True, logy=True),
       v.panel("Ours over measured", "r/k", "ratio", [("measured", r["r_k"], np.ones_like(q))], [("mean of ours", ks, [q[r["r_k"] == k].mean() for k in ks])], logx=True)]
v.finish(m, pan, f"The resistance factor of Nikuradse's sand-roughened pipes is within {m[0]['rms_pct']}% RMS over {m[0]['points']} measured points and six roughnesses, k-omega SST with the rough wall function at its default constant; the mean gap grows from 3% at r/k = 507 to 18% at r/k = 15.",
         "Established as far as the sign and size: the solver's rough wall function with its default constant of 0.5 puts u+ = ln(9.8/0.5)/0.41 = 7.3 one grain height from the wall when fully rough, where the paper's own tables have about 8.5 (its last-but-one column), so every pipe reads too resistive and the roughest most. The constant was left at its default. The grids agree to better than 1%, so discretisation is not the cause.")
