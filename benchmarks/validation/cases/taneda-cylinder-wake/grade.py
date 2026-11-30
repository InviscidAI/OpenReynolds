import numpy as np, vkit as v
w, g, r = v.load("out/wake.csv"), v.load("out/grid.csv"), v.load("reference/wake.csv")
ours = v.at(r["Re"], w["Re"], w["s_d"])
note = "Three grids at Re 35: " + ", ".join(f"{int(c):,} cells {x:.4f}" for c, x in zip(g["cells"], g["s_d"]))
m = [v.profile("Standing vortex length s/d, Re 7 to 41", ours, r["s_d"], r["s_d"].max(), "longest measured pair, s/d", headline=True, note=note)]
i = int(np.argmin(abs(r["Re"] - 35.2)))
m.append(v.scalar(f"Vortex length at Re {r['Re'][i]:.1f}", ours[i], r["s_d"][i], "d"))
pan = [v.panel("Standing vortex length", "Re", "s/d", [("Taneda 1955 (replotted 1956)", r["Re"], r["s_d"])], [("ours, laminar", w["Re"], w["s_d"])])]
v.finish(m, pan, f"The standing vortices behind the cylinder are within {m[0]['rms_pct']}% RMS of the longest measured pair over {m[0]['points']} points, on {int(w['cells'][0]):,} cells.",
         "Grid changes are far below the difference. The points come from the author's small replot (0.01 in s/d reading error); the remainder is not established.")
