import json
import numpy as np, vkit as v
R, g, w, meta = "reference/", v.load("out/grid.csv"), v.load("out/wall.csv"), json.load(open("out/meta.json"))
cp, cf = v.load(R + "cp.csv"), v.load(R + "cf.csv")
xr, xs = g["reattachment"][-1], g["separation"][-1]
m = [v.scalar("Reattachment", xr, 1.11, "x/c", unc=0.003, headline=True, note="Grids: " + ", ".join(f"{int(c):,} cells {x:.4f}" for c, x in zip(g["cells"], g["reattachment"]))),
     v.scalar("Separation", xs, 0.665, "x/c", note="The page quotes 0.665 without an uncertainty."),
     v.profile("Wall pressure coefficient", v.at(cp["x_c"], w["x_c"], w["cp"]), cp["cp"], np.ptp(cp["cp"]), "measured range of Cp"),
     v.profile("Wall friction coefficient", v.at(cf["x_c"], w["x_c"], w["cf"]), cf["cf"], np.ptp(cf["cf"]), "measured range of cf")]
s = (w["x_c"] > -1) & (w["x_c"] < 2.2)
pan = [v.panel("Wall pressure", "x/c", "Cp", [("Greenblatt et al. 2006", cp["x_c"], cp["cp"])], [("ours, SST", w["x_c"][s], w["cp"][s])]),
       v.panel("Wall friction", "x/c", "cf", [("Greenblatt et al. 2006", cf["x_c"], cf["cf"], cf["err"])], [("ours, SST", w["x_c"][s], w["cf"][s])])]
for x in ("0.65", "0.8", "0.9", "1.0", "1.1", "1.2", "1.3"):
    r, q = v.load(R + f"u_{x}.csv"), v.load(f"out/u_{x}.csv")
    m.append(v.profile(f"Velocity profile, x/c = {x}", v.at(r["y_c"], q["y_c"], q["u"]), r["u"], 1.0, "freestream speed"))
    if x in ("0.65", "0.8", "1.0", "1.2"):
        k = q["y_c"] < r["y_c"].max() * 1.05
        pan.append(v.panel(f"Velocity, x/c = {x}", "u/Uinf", "y/c", [("PIV", r["u"], r["y_c"])], [("ours, SST", q["u"][k], q["y_c"][k])]))
r, q = v.load(R + "u_-2.14.csv"), v.load("out/u_-2.14.csv")
m.append(v.profile("Upstream velocity profile, x/c = -2.14", v.at(r["y_mm"] / 420, q["y_c"], q["u"]), r["U_m_s"] / 34.6, 1.0, "freestream speed"))
v.finish(m, pan, f"Separation at x/c {xs:.3f} against a measured 0.665, and wall pressure within {m[2]['rms_pct']:.1f}% of its range; reattachment at {xr:.3f} against 1.11 +/- 0.003, on {int(g['cells'][-1]):,} cells.",
         "The bubble is too long. NASA's page reports the same model on the same grid reattaching at 1.25 to 1.27 in two other codes and attributes it to too little shear stress in the separated layer; the last two grids here differ by "
         f"{abs(g['reattachment'][-1]-g['reattachment'][-2]):.4f} in x/c, so the grid is not the cause.")
