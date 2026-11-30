import numpy as np, vkit as v
g = v.load("out/grid.csv")
Y = ("05", "10", "30", "50", "70", "90", "95")
m, pan = [], []
for k, name, dT in (("lo", "Ra 0.86e6", 19.6), ("hi", "Ra 1.43e6", 39.9)):
    S = {y: v.load(f"out/p_{y}_{k}.csv") for y in Y}
    T = {y: v.load(f"reference/mt_{y}_{k}.csv") for y in Y}
    V = {y: v.load(f"reference/mv_{y}_{k}.csv") for y in Y}
    vm = np.abs(V["50"]["V"]).max()
    m.append(v.scalar(f"Peak vertical velocity at mid-height, {name}", S["50"]["V"].max(), V["50"]["V"].max(), "m/s", headline=(k == "lo"),
             note="Three grids: " + ", ".join(f"{int(c):,} cells {x:.4f}" for c, x in zip(g["cells"], g["Vmax_" + k]))))
    cs = lambda D, q: np.concatenate([v.at(D[y]["x_mm"], S[y]["x_mm"], S[y][q]) for y in Y])
    m.append(v.profile(f"Temperature, seven heights, {name}", cs(T, "T_C"), np.concatenate([T[y]["T_C"] for y in Y]), dT, "plate temperature difference"))
    m.append(v.profile(f"Vertical velocity, seven heights, {name}", cs(V, "V"), np.concatenate([V[y]["V"] for y in Y]), vm, "measured peak at mid-height"))
    m.append(v.profile(f"Temperature at mid-height, {name}", v.at(T["50"]["x_mm"], S["50"]["x_mm"], S["50"]["T_C"]), T["50"]["T_C"], dT, "plate temperature difference"))
    m.append(v.profile(f"Vertical velocity at mid-height, {name}", v.at(V["50"]["x_mm"], S["50"]["x_mm"], S["50"]["V"]), V["50"]["V"], vm, "measured peak at mid-height"))
    for y in ("50", "05", "95"):
        pan.append(v.panel(f"Temperature, y/H 0.{y}, {name}", "x, mm", "T, C", [("Betts & Bokhari", T[y]["x_mm"], T[y]["T_C"])], [("ours, SST", S[y]["x_mm"], S[y]["T_C"])]))
        pan.append(v.panel(f"Velocity, y/H 0.{y}, {name}", "x, mm", "V, m/s", [("Betts & Bokhari", V[y]["x_mm"], V[y]["V"])], [("ours, SST", S[y]["x_mm"], S[y]["V"])]))
v.finish(m, pan, f"Peak velocity at mid-height {m[0]['error_pct']:+.1f} and {m[5]['error_pct']:+.1f} percent from the measurement at the two Rayleigh numbers; temperature within {m[1]['rms_pct']:.1f} and {m[6]['rms_pct']:.1f} percent RMS of the plate difference over seven heights.",
         "An earlier run with a variable-density solver broke the cavity's antisymmetry numerically and was replaced by this one. The grid study bounds the discretisation part. The turbulence model, its missing buoyancy production and the two-dimensional section carry the rest in a split that was not established.")
