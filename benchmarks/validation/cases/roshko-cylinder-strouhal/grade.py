import numpy as np, vkit as v
o, g, r = v.load("out/strouhal.csv"), v.load("out/grid.csv"), v.load("reference/strouhal.csv")
ours = v.at(r["Re"], o["Re"], o["St"])
note = "Three grids at Re 100: " + ", ".join(f"{int(c):,} cells {x:.4f}" for c, x in zip(g["cells"], g["St"]))
m = [v.profile("Strouhal number, Re 50 to 122", ours, r["St"], np.nanmean(r["St"][np.isfinite(ours)]), "mean measured Strouhal number", headline=True, note=note)]
near = abs(r["Re"] - 100) < 8
m.append(v.scalar("Strouhal number at Re 100", np.interp(100, o["Re"], o["St"]), np.mean(r["St"][near]), note=f"Reference: mean of the {int(near.sum())} measured points between Re 92 and 108, which scatter from {r['St'][near].min():.3f} to {r['St'][near].max():.3f}"))
fit = .212 * (1 - 21.2 / o["Re"])
m.append(v.profile("Against the author's fitted line 0.212 (1 - 21.2/Re)", o["St"], fit, fit.mean(), "mean of the line", note="A correlation, not measured points"))
pan = [v.panel("Shedding frequency", "Re", "St", [("Roshko 1954", r["Re"], r["St"])], [("ours, 2D laminar", o["Re"], o["St"])])]
v.finish(m, pan, f"The shedding frequency is within {m[0]['rms_pct']}% RMS of Roshko's points from Re 50 to 122 ({m[0]['points']} points), on {int(o['cells'][0]) if 'cells' in o else int(g['cells'][-1]):,} cells.",
         "The run is two-dimensional and unbounded; the experiment's shedding may be oblique and its points scatter by several per cent at a given Re. How much of the difference each accounts for is not established.")
