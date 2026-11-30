import numpy as np, vkit as v
g = v.load("out/grid.csv"); m, pan = [], []
o, r = v.load("out/in_v.csv"), v.load("reference/in_v.csv")
m.append(v.profile("Velocity across the pipe 0.58 d before the bend", v.at(abs(r["z_r"]), np.r_[0, o["z_r"]], np.r_[o["U"][0], o["U"]]), r["U"], 1.0, "bulk velocity", note="The inflow condition was set from the centre point of this station"))
note = "Three grids, U at 60 degrees on the symmetry plane, l/r = 1.5: " + ", ".join(f"{int(c):,} cells {x:.4f}" for c, x in zip(g["cells"], g["u60_l1.5"]))
for th in (30, 60):
    o, r = v.load(f"out/t{th}.csv"), v.load(f"reference/t{th}.csv"); s = np.full(len(r["U"]), np.nan)
    for yo in set(r["yo_r"]):
        a, b = abs(o["yo_r"] - yo) < 1e-3, abs(r["yo_r"] - yo) < 1e-3
        s[b] = v.at(r["l_r"][b], o["l_r"][a], o["U"][a])
    m.append(v.profile(f"Streamwise velocity, {th} degrees", s, r["U"], 1.0, "bulk velocity", headline=th == 60, note=note if th == 60 else ""))
    q = [0, .375, .75]
    pan.append(v.panel(f"U, {th} degrees", "distance from the outer wall along the beam, l/r", "U / bulk", [(f"yo/r = {a}", r["l_r"][abs(r["yo_r"] - a) < .01], r["U"][abs(r["yo_r"] - a) < .01]) for a in q], [(f"ours, {a}", o["l_r"][abs(o["yo_r"] - a) < .01], o["U"][abs(o["yo_r"] - a) < .01]) for a in q]))
o, r = v.load("out/d1.csv"), v.load("reference/d1.csv")
m.append(v.profile("Streamwise velocity one diameter after the bend, symmetry plane", v.at(r["l_r"], o["l_r"], o["U"]), r["U"], 1.0, "bulk velocity"))
pan.append(v.panel("One diameter after the bend", "distance from the outer wall, l/r", "U / bulk", [("measured", r["l_r"], r["U"])], [("ours, laminar", o["l_r"], o["U"])]))
v.finish(m, pan, f"The streamwise velocity 60 degrees into the pipe bend is within {m[2]['rms_pct']}% of the bulk velocity, RMS, at {m[2]['points']} measured points, {m[1]['rms_pct']}% at 30 degrees, on {int(g['cells'][-1]):,} cells.",
         "The inflow is the developing pipe flow with the measured centreline velocity, not the measured profile itself. The rest of the difference is not established.")
