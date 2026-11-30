import numpy as np, vkit as v
g, d, r = v.load("out/grid.csv"), v.load("out/drag.csv"), v.load("reference/drag.csv")
i = len(d["Re"]) - 1
m = [v.scalar("Drag coefficient on volume to the two-thirds, Re 17.7 million", d["cd"][i], r["c_drag"][i], headline=True, note="Three grids: " + ", ".join(f"{int(c):,} cells {x:.5f}" for c, x in zip(g["cells"], g["cd"])))]
for k, n in ((1, "15.2"), (0, "12.3")):
    m.append(v.scalar(f"Drag coefficient, Re {n} million", d["cd"][k], r["c_drag"][k]))
pan = [v.panel("Drag, on volume to the two-thirds", "Re, length", "C", [("Freeman 1932, balance", r["Re"], r["c_drag"])], [("ours, SST", d["Re"], d["cd"])])]
DEL = {3: (.95, .317), 5: (1.71, .508), 6: (1.93, .590)}
for s, (dl, a) in DEL.items():
    e, o = v.load(f"reference/bl_{s}.csv"), v.load(f"out/bl_{s}.csv")
    u = o["speed"] / np.interp(dl, o["y_in"], o["speed"])
    m.append(v.profile(f"Velocity profile, a/L = {a}", v.at(e["y_in"], o["y_in"], u), e["u_ud"], 1.0, "speed just outside the layer", note="Ours is over our speed at the reported thickness."))
    q = (o["y_in"] < 1.3 * dl) & (o["y_in"] > .003)
    pan.append(v.panel(f"Boundary layer, a/L = {a}", "u over outer speed", "distance from hull, in", [("Freeman 1932", e["u_ud"], e["y_in"])], [("ours, SST", u[q], o["y_in"][q])], logy=True))
v.finish(m, pan, f"Drag at Re 17.7 million is {d['cd'][i]:.4f} against a measured {r['c_drag'][i]:.4f}, on {int(g['cells'][-1]):,} cells, and the boundary-layer velocities are within {max(x['rms_pct'] for x in m[3:]):.1f} percent of the outer speed.",
         "Not established. The laminar run over the first 7 to 12 percent of the hull, and the 36-sided section of the model, are not modelled. The report's own friction drag, integrated from its boundary-layer surveys, is 0.0207 against its balance's 0.0190, which shows the spread within the experiment.")
