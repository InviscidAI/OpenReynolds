import numpy as np, vkit as v
R = v.load("reference/reattachment.csv"); m, pan = [], []
A = [int(a) for a in R["angle_deg"]]; ours, rr = [], []
for a, ref in zip(A, R["xr_H"]):
    g = v.load(f"out/grid{a}.csv"); ours.append(g["xr_H"][-1])
    gr = "Grids: " + ", ".join(f"{int(c):,} cells {x:.2f}" for c, x in zip(g["cells"], g["xr_H"]))
    if ref > 0:
        m.append(v.scalar(f"Reattachment length, {a} degrees", ours[-1], ref, "H", headline=a == 25, note=gr))
for a in A:
    r = v.load(f"reference/u_{a}.csv"); sim, ref = [], []
    for x in dict.fromkeys(r["x_H"]):
        t = f"x{x:g}".replace("-", "m"); o = v.load(f"out/u{a}_{t}.csv"); q = r["x_H"] == x
        sim += list(v.at(r["y_H"][q], o["y_H"], o["u"])); ref += list(r["u"][q])
        if a in (25, 15) and x in (2, 4):
            pan.append(v.panel(f"{a} degrees, x/H = {x:g}", "U/Uo", "y/H", [("Ruck and Makiola", r["u"][q], r["y_H"][q])], [("ours, SST", o["u"], o["y_H"])]))
    m.append(v.profile(f"Mean velocity, {a} degrees, {len(set(r['x_H']))} stations", sim, ref, 1.0, "maximum inlet velocity"))
ok = R["xr_H"] > 0
pan.insert(0, v.panel("Reattachment", "wall angle, degrees", "x_r/H", [("measured", R["angle_deg"][ok], R["xr_H"][ok])], [("ours, SST", R["angle_deg"], ours)], note="Zero means no separation on the lower wall."))
cf = v.load("out/cf25.csv"); pan.append(v.panel("Lower wall friction, 25 degrees", "x/H", "cf", [("measured reattachment", [R["xr_H"][A.index(25)]], [0.0])], [("ours, SST", cf["x_H"][cf["x_H"] < 15], cf["cf"][cf["x_H"] < 15])]))
h = [x for x in m if x.get("headline")][0]
v.finish(m, pan, f"Reattachment {h['ours']:.2f} step heights behind the 25 degree step against a measured {h['ref']:.2f}; "
         + ", ".join(f"{x['ours']:.2f} against {x['ref']:.2f} at {x['name'].split(', ')[1]}" for x in m if "Reatt" in x["name"] and not x.get("headline")) + ". "
         + f"Velocity profiles within {min(x['rms_pct'] for x in m if 'rms_pct' in x):.1f} to {max(x['rms_pct'] for x in m if 'rms_pct' in x):.1f} % of the inlet maximum.",
         "The k-omega SST model; the discretisation part is bounded by the three grids. Not separated further.")
