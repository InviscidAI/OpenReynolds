import numpy as np, vkit as v
g, s, cp = v.load("out/grid.csv"), v.load("out/surface.csv"), v.load("reference/cp.csv")
P, O = v.load("reference/points.csv"), v.load("out/profiles.csv")
K = 0.93
up, ru = s["upper"] > .5, cp["upper"] > .5
ours = np.where(ru, v.at(cp["x_c"], s["x_c"][up], s["cp"][up]), v.at(cp["x_c"], s["x_c"][~up], s["cp"][~up]))
m = [v.profile("Surface pressure, both surfaces", ours, cp["cp"], np.ptp(cp["cp"]), "measured range of Cp", headline=True,
               note="Grids, CL: " + ", ".join(f"{int(c):,} cells {x:.4f}" for c, x in zip(g["cells"], g["cl"])) + ". Orifices outside the range of our face centres (x/c = 1 and x/c below 0) are not extrapolated to.")]
pan = [v.panel("Surface pressure", "x/c", "Cp", [("Coles and Wadcock 1979", cp["x_c"], cp["cp"])], [("ours, upper", s["x_c"][up], s["cp"][up]), ("ours, lower", s["x_c"][~up], s["cp"][~up])])]
for st in (.6753, .7308, .7863, .8418, .8973, .9528):
    k = np.isclose(P["station"], st); d = P["y_c"][k] - P["y_c"][k].min()
    m.append(v.profile(f"Streamwise velocity, x/c = {st}", O["u"][k] / K, P["u"][k], 1.0, "reference speed"))
    m.append(v.profile(f"Vertical velocity, x/c = {st}", O["v"][k] / K, P["v"][k], 1.0, "reference speed"))
    if st in (.6753, .7863, .8418, .8973, .9528):
        pan.append(v.panel(f"Velocity, x/c = {st}", "u/Uref", "y/c", [("flying hot-wire", P["u"][k], P["y_c"][k])], [("ours, SST", O["u"][k] / K, P["y_c"][k])]))
x, cf = s["x_c"][up], s["cf"][up]; o = np.argsort(x); x, cf = x[o], cf[o]
j = [i for i in range(len(x) - 1) if x[i] > .3 and cf[i] > 0 >= cf[i + 1]]
sep = f"Our upper surface separates at x/c = {x[j[0]]:.3f}." if j else "Our upper surface does not separate."
v.finish(m, pan, f"Surface pressure within {m[0]['rms_pct']:.1f}% of its measured range and streamwise velocity at the six stations within {min(q['rms_pct'] for q in m[1::2]):.1f} to {max(q['rms_pct'] for q in m[1::2]):.1f}% of the reference speed, on {int(g['cells'][-1]):,} cells.",
         sep + " The page the data come from rates the case as weak: the tunnel was small for the airfoil, the trips are not modelled, and the reference speed for the velocities is inferred. How much of the difference each accounts for is not established.")
