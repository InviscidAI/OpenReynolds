import numpy as np, vkit as v, json
o, g, r = v.load("out/ratio.csv"), v.load("out/grid.csv"), v.load("reference/ratio.csv")
a, b = o["d_D_e4"] == 43.0, o["d_D_e4"] == 22.4
ours = v.at(r["Dean"], o["Dean"][a], o["ratio"][a])
chk = json.load(open("out/meta.json"))["straight_pipe_check"]
note = f"Three grids near Dean 260: " + ", ".join(f"{int(c):,} cells {x:.4f} at {d:.1f}" for c, d, x in zip(g["cells"], g["Dean"], g["ratio"])) + f"; a straight pipe by the same method gives {chk:.5f} (exact: 1)"
m = [v.profile("Friction ratio of curved to straight pipe, Dean 18 to 362", ours, r["ratio"], r["ratio"].mean(), "mean measured ratio", headline=True, note=note)]
for k in (2.62, 4.97, 22.4, 43.0):
    s = abs(r["d_D_e4"] - k) < .01
    m.append(v.profile(f"Friction ratio, d/D = {k}e-4", ours[s], r["ratio"][s], r["ratio"].mean(), "mean measured ratio"))
i = int(np.argmax(r["Dean"])) if np.isfinite(ours[np.argmax(r["Dean"])]) else int(np.argsort(r["Dean"])[-2])
m.append(v.scalar(f"Friction ratio at Dean {r['Dean'][i]:.0f}", ours[i], r["ratio"][i]))
pan = [v.panel("Friction in a curved pipe", "Re (d/D)^0.5", "lambda_c / lambda_s", [(f"d/D = {k}e-4", r["Dean"][abs(r["d_D_e4"] - k) < .01], r["ratio"][abs(r["d_D_e4"] - k) < .01]) for k in (2.62, 4.97, 22.4, 43.0)],
               [("ours, d/D = 43e-4", o["Dean"][a], o["ratio"][a]), ("ours, d/D = 22.4e-4", o["Dean"][b], o["ratio"][b])])]
v.finish(m, pan, f"The friction of a curved pipe over that of a straight one is within {m[0]['rms_pct']}% RMS of the measurements over {m[0]['points']} points from Dean number 18 to 362.",
         "Grid changes and the choice of curvature are far below the difference. The bent test pipes were slightly oval and the readings are off a figure; what each contributes is not established.")
