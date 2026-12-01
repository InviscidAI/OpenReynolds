import numpy as np, vkit as v
R = "reference/"; g, w, r = v.load("out/grid.csv"), v.load("out/wall.csv"), v.load(R + "wall.csv")
def rise(x, p):
    q = (x > 440) & (x < 500); return np.interp(1.5, np.maximum.accumulate(p[q]), x[q])
XS = (469.90, 476.25, 482.60, 488.95, 495.30, 508.00, 520.70, 533.40, 546.10, 558.80)
m = [v.scalar("Peak wall pressure over reference", w["p"][(w["x_mm"] > 440) & (w["x_mm"] < 600)].max(), r["p"].max(), headline=True, note="Three grids: " + ", ".join(f"{int(n):,} cells {x:.4f}" for n, x in zip(g["cells"], g["p_peak"]))),
     v.scalar("Where the wall pressure rises through 1.5", rise(w["x_mm"], w["p"]), rise(r["x_mm"], r["p"]), "mm", note="Taps are 3.2 mm apart. Three grids: " + ", ".join(f"{x:.2f}" for x in g["x_rise_mm"])),
     v.profile("Wall pressure, x = 438 to 591 mm", v.at(r["x_mm"], w["x_mm"], w["p"]), r["p"], np.ptp(r["p"]), "measured range of p")]
e, s = v.load(R + "ref.csv"), v.load("out/ref.csv")
m.append(v.profile("Incoming boundary layer, x = 355.6 mm", v.at(e["y_mm"], s["y_mm"], s["u"]), e["U"], 589.1, "reference velocity"))
q = (w["x_mm"] > 420) & (w["x_mm"] < 600); k = s["y_mm"] < 15
pan = [v.panel("Wall pressure", "x (mm)", "p / p ref", [("Sasson et al. 2023", r["x_mm"], r["p"])], [("ours, SST", w["x_mm"][q], w["p"][q])]),
       v.panel("Incoming boundary layer", "u (m/s)", "distance from wall (mm)", [("experiment (Pitot)", e["U"], e["y_mm"])], [("ours, SST", s["u"][k], s["y_mm"][k])])]
for i, x in enumerate(XS):
    e, s = v.load(R + f"u{i}.csv"), v.load(f"out/u{i}.csv")
    m.append(v.profile(f"Velocity profile, x = {x} mm", v.at(e["y_mm"], s["y_mm"], s["u"]), e["u"], 1.0, "reference velocity"))
    if i in (1, 4, 6, 9):
        k = s["y_mm"] < 1.1 * e["y_mm"].max()
        pan.append(v.panel(f"Velocity, x = {x} mm", "u/uref", "distance from wall (mm)", [("experiment (PIV)", e["u"], e["y_mm"])], [("ours, SST", s["u"][k], s["y_mm"][k])]))
v.finish(m, pan, f"Peak wall pressure {m[0]['ours']:.2f} against {m[0]['ref']:.2f} measured ({m[0]['error_pct']:+.1f}%), and the pressure rise at {m[1]['ours']:.1f} mm against {m[1]['ref']:.1f} mm.",
         "The nozzle, its boundary layer and the cone are all computed from the stagnation conditions, with no fitting of the inflow. What remains is not separated between the turbulence model and the facility.")
