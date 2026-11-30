import numpy as np, vkit as v
g = v.load("out/grid.csv"); m, pan = [], []
note = "Three grids, U at station 5, r* = 0.7, z* = 0: " + ", ".join(f"{int(c):,} cells {x:.4f}" for c, x in zip(g["cells"], g["s5_r0.7_z0"]))
names = {1: "entry of the first bend", 2: "13.5 degrees into it", 3: "20.5 degrees into it", 4: "9 degrees into the second bend", 5: "its exit"}
for k in range(1, 6):
    o, r = v.load(f"out/s{k}.csv"), v.load(f"reference/s{k}.csv"); s = []
    for rs in (.1, .3, .5, .7, .9):
        a, b = abs(o["r_star"] - rs) < .01, abs(r["r_star"] - rs) < .01
        s += list(v.at(r["z_star"][b], np.r_[-o["z_star"][a][:1], o["z_star"][a]], np.r_[o["U"][a][:1], o["U"][a]]))
    m.append(v.profile(f"Streamwise velocity, station {k} ({names[k]})", s, r["U"], 1.0, "bulk velocity", headline=k == 4, note=note if k == 4 else ("The inflow condition was set from the centre point of this station" if k == 1 else "")))
    q = [.1, .5, .9]
    pan.append(v.panel(f"Station {k}", "z*", "U / bulk", [(f"r* = {a}", r["z_star"][abs(r["r_star"] - a) < .01], r["U"][abs(r["r_star"] - a) < .01]) for a in q], [(f"ours, {a}", o["z_star"][abs(o["r_star"] - a) < .01], o["U"][abs(o["r_star"] - a) < .01]) for a in q]))
v.finish(m, pan, f"The streamwise velocity in the second bend of the S-duct (station 4) is within {m[3]['rms_pct']}% of the bulk velocity, RMS, at sixty measured points; the other stations between {min(x['rms_pct'] for x in m)}% and {max(x['rms_pct'] for x in m)}%, on {int(g['cells'][-1]):,} cells.",
         "Part of the difference is already there at the first station, where the measured profile is fuller than the developing-duct profile used as inflow. How much of the rest follows from it is not established.")
