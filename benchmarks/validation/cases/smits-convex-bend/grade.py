import numpy as np, vkit as v
R = "reference/"
g, w, cf, cp = v.load("out/grid.csv"), v.load("out/wall.csv"), v.load(R + "cf.csv"), v.load(R + "cp.csv")
m = [v.profile("Friction on the convex wall", v.at(cf["s_m"], w["s_m"], w["cf"]), cf["cf_uref"], cf["cf_uref"][0], "measured friction ahead of the bend", headline=True,
               note="At s = 0.025 m on the grids: " + ", ".join(f"{int(c):,} cells {x:.5f}" for c, x in zip(g["cells"], g["cf_0.025"]))),
     v.scalar("Friction just after the bend, s = 0.025 m", np.interp(0.025, w["s_m"], w["cf"]), cf["cf_uref"][1], ""),
     v.scalar("Friction ahead of the bend, s = -0.193 m", np.interp(-0.193, w["s_m"], w["cf"]), cf["cf_uref"][0], ""),
     v.profile("Wall pressure coefficient", v.at(cp["s_m"], w["s_m"], w["cp"]), cp["cp"], np.ptp(cp["cp"]), "measured range of Cp", note="Referenced to the inlet mean and shifted by the -0.07 the file gives for the contraction exit.")]
k = (w["s_m"] > -.4) & (w["s_m"] < 1.4)
pan = [v.panel("Friction, convex wall", "s, m", "cf on Uref", [("Smits et al. 1979", cf["s_m"], cf["cf_uref"])], [("ours, SST", w["s_m"][k], w["cf"][k])]),
       v.panel("Pressure, convex wall", "s, m", "Cp", [("Smits et al. 1979", cp["s_m"], cp["cp"])], [("ours, SST", w["s_m"][k], w["cp"][k])])]
for s in ("-0.185", "0.03", "0.183", "0.335", "0.635", "0.94", "1.25"):
    r, q = v.load(R + f"u_{s}.csv"), v.load(f"out/u_{s}.csv")
    m.append(v.profile(f"Velocity profile, s = {s} m", v.at(r["d_m"], q["d_m"], q["u"]), r["u_m_s"] / 31.9, 1.0, "Uref"))
    if s in ("-0.185", "0.03", "0.335", "1.25"):
        c = q["d_m"] < .05
        pan.append(v.panel(f"Velocity, s = {s} m", "u/Uref", "distance from wall, m", [("Smits et al. 1979", r["u_m_s"] / 31.9, r["d_m"])], [("ours, SST", q["u"][c], q["d_m"][c])]))
v.finish(m, pan, f"Friction on the convex wall within {m[0]['rms_pct']:.1f}% of its upstream value over seven stations, and the drop through the bend to {m[1]['ours']:.5f} against {m[1]['ref']:.5f}, on {int(g['cells'][-1]):,} cells.",
         f"The model has no curvature correction, so it is not expected to damp turbulence on the convex wall as the experiment did. The measured speed outside the layer is 3 to 5% above ours along the whole duct, which the two-dimensional computation, with no side-wall layers, does not reproduce; friction here is on Uref on both sides. Friction still rises by {100 * (g['cf_-0.193'][-1] / g['cf_-0.193'][-2] - 1):.1f}% between the last two grids. The split between these is not established.")
