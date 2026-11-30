import numpy as np, vkit as v
g, cf, cp = v.load("out/grid.csv"), v.load("out/cf.csv"), v.load("out/cp.csv")
R = "reference/"
rcf, rcp = v.load(R + "cf.csv"), v.load(R + "cp.csv")
xr = g["reattach_H"][-1]
m = [v.scalar("Reattachment length", xr, 6.26, "H", unc=0.10, headline=True,
              note="Three grids: " + ", ".join(f"{int(c):,} cells {x:.3f}" for c, x in zip(g["cells"], g["reattach_H"])))]
fl = cf["x_H"] > 0
m.append(v.profile("Friction coefficient on the floor", v.at(rcf["x_H"], cf["x_H"][fl], cf["cf"][fl]), np.where(rcf["x_H"] > 0, rcf["cf"], np.nan), 2.30e-3, "recovered cf at x/H = 36"))
# Pressure is defined to a constant: the source shifts it to zero near x/H = 40, so do we.
shift = np.interp(40, cp["x_H"], cp["cp"])
m.append(v.profile("Floor pressure coefficient", v.at(rcp["x_H"], cp["x_H"], cp["cp"] - shift), rcp["cp_shifted"], np.ptp(rcp["cp_shifted"]), "measured range of Cp"))
pan = [v.panel("Floor friction", "x/H", "cf", [("Driver & Seegmiller 1985", rcf["x_H"], rcf["cf"], rcf["err"])], [("ours, SST", cf["x_H"][cf["x_H"] > -6], cf["cf"][cf["x_H"] > -6])]),
       v.panel("Wall pressure", "x/H", "Cp", [("Driver & Seegmiller 1985", rcp["x_H"], rcp["cp_shifted"])], [("ours, SST", cp["x_H"][cp["x_H"] > -10], cp["cp"][cp["x_H"] > -10] - shift)])]
for x in (1, 4, 6, 10):
    r, s = v.load(R + f"u_x{x}.csv"), v.load(f"out/u_x{x}.csv")
    m.append(v.profile(f"Velocity profile, x/H = {x}", v.at(r["y_H"], s["y_H"], s["u"]), r["u"], 1.0, "reference velocity"))
    pan.append(v.panel(f"Velocity, x/H = {x}", "u/Uref", "y/H", [("experiment", r["u"], r["y_H"])], [("ours, SST", s["u"], s["y_H"])]))
v.finish(m, pan, f"Reattachment at {xr:.2f} step heights against a measured 6.26 +/- 0.10, on {int(g['cells'][-1]):,} cells.",
         "The three grids agree to 0.1%, so the mesh is not the difference. Downstream of reattachment the computed friction recovers to a lower level than was measured, and the near-wall velocity recovers more slowly; both come from the turbulence model.")
