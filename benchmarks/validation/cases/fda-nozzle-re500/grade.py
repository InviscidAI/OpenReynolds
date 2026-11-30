import numpy as np, vkit as v
o, g, r = v.load("out/axis.csv"), v.load("out/grid.csv"), v.load("reference/axis.csv")
UT = 5.20624e-6 / (np.pi * .002**2)
zs = sorted(set(r["z_m"])); mean = np.array([r["u"][r["z_m"] == z].mean() for z in zs]); n = np.array([(r["z_m"] == z).sum() for z in zs])
sd = np.array([r["u"][r["z_m"] == z].std(ddof=1) if (r["z_m"] == z).sum() > 1 else np.nan for z in zs]); zs = np.array(zs)
ok = n >= 3                                     # a mean of at least three of the five sets
ours = v.at(zs, o["z_m"], o["u"])
note = "Three grids, axis velocity at 80 mm: " + ", ".join(f"{int(c):,} cells {x:.4f} m/s" for c, x in zip(g["cells"], g["u_axis_z0.08"]))
m = [v.profile("Axial velocity on the axis, mean of the PIV sets", ours[ok], mean[ok], UT, "mean throat velocity", headline=True, note=note)]
inside = np.abs(ours - mean) <= sd
m[0]["note"] += f"; the sets' own standard deviation averages {100 * np.nanmean(sd[ok]) / UT:.1f}% of the throat velocity and {int(inside[ok].sum())} of {int(ok.sum())} points lie inside it"
pan = [v.panel("Velocity on the axis", "z, mm", "u, m/s", [(f"PIV set {int(c)}", 1000 * r["z_m"][r["code"] == c], r["u"][r["code"] == c]) for c in sorted(set(r["code"]))], [("ours, laminar", 1000 * o["z_m"][o["z_m"] < .1], o["u"][o["z_m"] < .1])])]
for z in (8, 24, 60):
    e, p = v.load(f"reference/u_z{z}.csv"), v.load("out/u_z%g.csv" % (z / 1000))
    rr, uu = np.r_[-p["r_m"][::-1], p["r_m"]], np.r_[p["u"][::-1], p["u"]]
    k = abs(e["r_m"]) < .0059
    m.append(v.profile(f"Velocity profile {z} mm after the expansion, all sets", v.at(e["r_m"][k], rr, uu), e["u"][k], UT, "mean throat velocity"))
    pan.append(v.panel(f"Profile at {z} mm", "r, mm", "u, m/s", [(f"PIV set {int(c)}", 1000 * e["r_m"][e["code"] == c][::3], e["u"][e["code"] == c][::3]) for c in sorted(set(e["code"]))], [("ours, laminar", 1000 * rr, uu)]))
v.finish(m, pan, f"The velocity on the nozzle's axis differs from the mean of the PIV sets by {m[0]['rms_pct']}% of the mean throat velocity (RMS over {m[0]['points']} stations), on {int(g['cells'][-1]):,} cells.",
         "The five PIV sets differ from each other by a similar amount, and the paper puts 5% on flow rate and viscosity. Within that the source of the difference is not established.")
