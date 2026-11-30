import numpy as np, vkit as v
w, g, r = v.load("out/wake.csv"), v.load("out/grid.csv"), v.load("reference/wake.csv")
ours = v.at(np.log10(r["Re"]), np.log10(w["Re"]), w["s_d"])
lo = np.polyfit(np.log10(w["Re"][:3]), w["s_d"][:3], 2)
onset = 10 ** max(z.real for z in np.roots(lo) if z.real < np.log10(26.5))
note = "Three grids at Re 110: " + ", ".join(f"{int(c):,} cells {x:.4f}" for c, x in zip(g["cells"], g["s_d"]))
m = [v.profile("Vortex ring length s/d, Re 26 to 190", ours, r["s_d"], r["s_d"].max(), "longest measured ring, s/d", headline=True, note=note)]
k = r["Re"] <= 130
m.append(v.profile("Vortex ring length s/d, Re up to 130 (no pulsation reported)", ours[k], r["s_d"][k], r["s_d"].max(), "longest measured ring, s/d"))
m.append(v.scalar("Reynolds number where the ring first appears", onset, 24, note="Paper: about 24, read by its author off the same figure; ours extrapolated from the three lowest Re"))
pan = [v.panel("Vortex ring length", "Re", "s/d", [("Taneda 1956", r["Re"], r["s_d"])], [("ours, laminar", w["Re"], w["s_d"])], logx=True)]
v.finish(m, pan, f"The vortex ring behind the sphere is within {m[0]['rms_pct']}% RMS of the longest measured ring over {m[0]['points']} measured points ({m[1]['rms_pct']}% up to Re 130), on {int(w['cells'][0]):,} cells.",
         "Above Re 130 the experiment saw the ring pulsate and stop growing near s/d = 1.1, which an axisymmetric steady run cannot show. Below that the digitising error (0.005 in s/d) and the sphere's wire support are the parts known; the rest is not established.")
