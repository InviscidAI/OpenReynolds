import numpy as np, vkit as v
g = v.load("out/grid.csv"); m, pan, D = [], [], {}
for t in (4, 6, 8, 10, 12):
    u, w, ru, rw = v.load(f"out/u_t{t}.csv"), v.load(f"out/v_t{t}.csv"), v.load(f"reference/u_t{t}.csv"), v.load(f"reference/v_t{t}.csv")
    D[t] = (np.r_[v.at(ru["y"], u["y"], u["u"]), v.at(rw["x"], w["x"], w["v"])], np.r_[ru["u"], rw["v"]])
    pan.append(v.panel(f"t = {t}", "position", "velocity / lid speed", [("measured, u(y)", ru["y"], ru["u"]), ("measured, v(x)", rw["x"], rw["v"])], [("ours, u(y)", u["y"], u["u"]), ("ours, v(x)", w["x"], w["v"])]))
note = "Three grids, lowest v at t = 12: " + ", ".join(f"{int(c):,} cells {x:.4f}" for c, x in zip(g["cells"], g["v_min_t12"]))
for t in (4, 6, 8, 10, 12):
    m.append(v.profile(f"Centreline velocities at t = {t}", *D[t], 1.0, "lid speed", headline=t == 12, note=note if t == 12 else ""))
v.finish(m, pan, f"The centreline velocities of the starting cavity are within {m[-1]['rms_pct']}% of the lid speed, RMS, at t = 12 and between {min(q['rms_pct'] for q in m)}% and {max(q['rms_pct'] for q in m)}% at the five times, on {int(g['cells'][-1]):,} cells.",
         "The paper's own finite-element solution departs from the measurements in the same places, along the edge of the primary eddy, and its authors put that down to how the lid started. The run here started it impulsively. Not established beyond that.")
