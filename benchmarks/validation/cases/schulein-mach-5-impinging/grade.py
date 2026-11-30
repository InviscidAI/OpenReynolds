import json, numpy as np, vkit as v
R = "reference/"; g, w, r = v.load("out/grid.csv"), v.load("out/wall.csv"), v.load(R + "cf.csv"); c = json.load(open("out/meta.json"))["cross"]
o = np.argsort(r["x_mm"], kind="stable"); X, C = r["x_mm"][o], r["cf"][o]
z = [X[i] - C[i] * (X[i + 1] - X[i]) / (C[i + 1] - C[i]) for i in range(len(X) - 1) if C[i] * C[i + 1] < 0]
def sim(v_): return v.at(v_, w["x_mm"], w["cf"])
m = [v.scalar("Length of the separation", c[-1][1] - c[-1][0], z[1] - z[0], "mm", headline=True, note="Between the sign changes of the skin friction. Three grids: " + ", ".join(f"{int(n):,} cells {b[1]-b[0]:.2f}" for n, b in zip(g["cells"], c))),
     v.scalar("Separation", c[-1][0], z[0], "mm", note="Three grids: " + ", ".join(f"{b[0]:.2f}" for b in c)),
     v.scalar("Reattachment", c[-1][1], z[1], "mm", note="Three grids: " + ", ".join(f"{b[1]:.2f}" for b in c)),
     v.scalar("Skin friction upstream, mean of x < 320 mm", np.mean(sim(X[X < 320])), np.mean(C[X < 320])),
     v.scalar("Skin friction downstream, mean of x > 410 mm", np.mean(sim(X[X > 410])), np.mean(C[X > 410])),
     v.profile("Skin friction along the plate", sim(X), C, C.max(), "largest measured cf")]
q = (w["x_mm"] > 250) & (w["x_mm"] < 480)
pan = [v.panel("Skin friction", "x (mm)", "cf", [("Schulein 2004, oil film", X, C)], [("ours, SST", w["x_mm"][q], w["cf"][q])])]
v.finish(m, pan, f"Separation {c[-1][0]:.0f} to {c[-1][1]:.0f} mm against a measured {z[0]:.0f} to {z[1]:.0f} mm; skin friction {m[3]['error_pct']:+.0f}% upstream and {m[4]['error_pct']:+.0f}% downstream of the interaction.",
         "The reference is digitised from a figure, so its positions carry about a millimetre. The shock generator's layer is solved too. The rest of the difference is not separated between the turbulence model and the set-up.")
