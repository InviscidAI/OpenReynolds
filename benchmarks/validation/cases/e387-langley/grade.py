import numpy as np, vkit as v
g, p = v.load("out/grid.csv"), v.load("out/polar.csv")
R = "reference/"
r, b = v.load(R + "polar.csv"), v.load(R + "bubble.csv")
i4 = int(np.argmin(abs(p["alpha"] - 4))); e4 = r["alpha"] == 4.0
n4 = "Three grids: " + ", ".join(f"{int(c):,} cells {d:.5f}" for c, d in zip(g["cells"], g["cd"]))
m = [v.scalar("Drag coefficient, 4 degrees", p["cd"][i4], r["cd"][e4][0], headline=True, note=n4),
     v.scalar("Lift coefficient, 4 degrees", p["cl"][i4], r["cl"][e4][0]),
     v.scalar("Pitching moment, 4 degrees", p["cm"][i4], r["cm"][e4][0])]
ok = np.isin(np.round(r["alpha"]), p["alpha"]) & (abs(r["alpha"] - np.round(r["alpha"])) < .03)
q = r["alpha"][ok]
m.append(v.profile("Lift coefficient, all angles run", v.at(np.round(q), p["alpha"], p["cl"]), r["cl"][ok], 1.251, "measured maximum lift coefficient", note="Measured angles differ from the computed whole degrees by 0.02 at most."))
m.append(v.profile("Drag coefficient, -2 to 8 degrees", v.at(np.round(q[q < 9]), p["alpha"], p["cd"]), r["cd"][ok][q < 9], r["cd"][e4][0], "measured drag at 4 degrees"))
pan = [v.panel("Lift", "alpha, deg", "cl", [("McGhee et al. 1988", r["alpha"], r["cl"])], [("ours, SST-LM", p["alpha"], p["cl"])]),
       v.panel("Drag polar", "cd", "cl", [("McGhee et al. 1988", r["cd"], r["cl"])], [("ours, SST-LM", p["cd"], p["cl"])])]
ex, si = [], []
for s in ("upper", "lower"):
    w, e = v.load(f"out/wall_a4_{s}.csv"), v.load(R + f"cp_{s}_a4.csv")
    k = e["x_c"] >= .005
    m.append(v.profile(f"Pressure coefficient, {s} surface, 4 degrees", v.at(e["x_c"][k], w["x_c"], w["cp"]), e["cp"][k], 1.6146, "measured range of Cp at 4 degrees (-1.056 to 0.5583)"))
    ex.append((f"measured, {s}", e["x_c"], e["cp"])); si.append((f"ours, {s}", w["x_c"], w["cp"]))
pan.append(v.panel("Pressure, 4 degrees", "x/c", "Cp", ex, si))
ls, tr = [], []
for a in b["alpha"]:
    w = v.load(f"out/wall_a{a:g}_upper.csv"); x, c = w["x_c"], w["cf"]
    k = (x > .02) & (x < .90); x, c = x[k], c[k]
    neg = np.where(c < 0)[0]
    if len(neg):
        ls.append(x[neg[0]])
        back = np.where((c[:-1] < 0) & (c[1:] >= 0))[0]
        tr.append(x[back[-1]] if len(back) else np.nan)   # the downstream end of the bubble, as oil flow shows it
    else:
        ls.append(np.nan); tr.append(np.nan)
ls, tr = np.array(ls), np.array(tr)
m.append(v.profile("Laminar separation point, five angles", ls, b["ls"], 1.0, "chord"))
m.append(v.profile("Turbulent reattachment point, five angles", tr, b["tr"], 1.0, "chord"))
pan.append(v.panel("Separation bubble, upper surface", "alpha, deg", "x/c", [("separation, oil flow", b["alpha"], b["ls"]), ("reattachment, oil flow", b["alpha"], b["tr"])],
                   [("ours, separation", b["alpha"], ls), ("ours, reattachment", b["alpha"], tr)]))
d = m[0]
v.finish(m, pan, f"Drag at 4 degrees is {p['cd'][i4]:.4f} against a measured {r['cd'][e4][0]:.4f}, and lift {p['cl'][i4]:.3f} against {r['cl'][e4][0]:.3f}, on {int(g['cells'][-1]):,} cells.",
         "Not established beyond the grid study. Our bubble reattaches 0.02 to 0.04 chords further aft than oil flow shows, which goes with the higher drag; at 10 degrees ours is past its stall and the measured section is not.")
