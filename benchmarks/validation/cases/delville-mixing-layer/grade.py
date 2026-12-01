import json
import numpy as np, vkit as v
B = json.load(open("out/meta.json"))["plate_delta99_theta_ue_fast_slow"]
R, UH = "reference/", 41.54
g, d, rd = v.load("out/grid.csv"), v.load("out/delta_omega.csv"), v.load(R + "delta_omega.csv")
i = np.flatnonzero(rd["x_mm"] == 950)[0]
m = [v.scalar("Vorticity thickness at x = 950 mm", g["dw950"][-1], rd["delta_omega_mm"][i], "mm", headline=True,
              note="Grids: " + ", ".join(f"{int(c):,} cells {x:.3f}" for c, x in zip(g["cells"], g["dw950"]))),
     v.profile("Vorticity thickness, x = 40 to 1050 mm", v.at(rd["x_mm"], d["x_mm"], d["delta_omega_mm"]), rd["delta_omega_mm"], rd["delta_omega_mm"].max(), "largest measured thickness")]
f = lambda x, y: np.polyfit(x[x >= 500], y[x >= 500], 1)[0]
m.append(v.scalar("Growth rate of the thickness beyond x = 500 mm", f(d["x_mm"], d["delta_omega_mm"]), f(rd["x_mm"], rd["delta_omega_mm"]), "", note="Least squares over each set's own stations from 500 to 1050 mm."))
pan = [v.panel("Vorticity thickness", "x, mm", "thickness, mm", [("Delville et al. 1989", rd["x_mm"], rd["delta_omega_mm"])], [("ours, SST", d["x_mm"], d["delta_omega_mm"])])]
for x in (1, 50, 200, 650, 950):
    r, q = v.load(R + f"u_x{x}.csv"), v.load(f"out/u_x{x}.csv")
    m.append(v.profile(f"Velocity profile, x = {x} mm", v.at(r["y_mm"], q["y_mm"], q["u"] * UH), r["U_m_s"], 19.14, "velocity difference, 19.14 m/s"))
    if x in (50, 200, 950):
        k = (q["y_mm"] > r["y_mm"].min()) & (q["y_mm"] < r["y_mm"].max())
        pan.append(v.panel(f"Velocity, x = {x} mm", "U, m/s", "y, mm", [("single wire", r["U_m_s"], r["y_mm"])], [("ours, SST", q["u"][k] * UH, q["y_mm"][k])]))
for x in (200, 650, 950):
    r, q = v.load(R + f"uv_x{x}.csv"), v.load(f"out/u_x{x}.csv")
    m.append(v.profile(f"Shear stress profile, x = {x} mm", v.at(r["y_mm"], q["y_mm"], q["uv"] * UH**2), r["uv_m2_s2"], np.abs(r["uv_m2_s2"]).max(), "largest measured shear stress", note="Ours is the eddy viscosity times the velocity gradient."))
    if x != 650:
        k = (q["y_mm"] > r["y_mm"].min()) & (q["y_mm"] < r["y_mm"].max())
        pan.append(v.panel(f"Shear stress, x = {x} mm", "u'v', m2/s2", "y, mm", [("X wire", r["uv_m2_s2"], r["y_mm"])], [("ours, SST", q["uv"][k] * UH**2, q["y_mm"][k])]))
v.finish(m, pan, f"Vorticity thickness at 950 mm {m[0]['ours']:.1f} mm against {m[0]['ref']:.1f} mm ({m[0]['error_pct']:+.1f}%), on {int(g['cells'][-1]):,} cells.",
         f"At the plate's end (x = -10 mm) the computed layers have momentum thickness {B[1]:.2f} mm on the fast side and {B[4]:.2f} mm on the slow side, against about 1.0 and 0.73 mm in the experiment, so the two layers do not start alike. The measured positions carry a correction for an upward drift that the computation does not have. How much of the difference either accounts for is not established.")
