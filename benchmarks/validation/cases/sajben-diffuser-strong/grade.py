import json, numpy as np, vkit as v
R = "reference/"; g = v.load("out/grid.csv"); m0 = json.load(open("out/meta.json"))
t, b, rt, rb = v.load("out/top.csv"), v.load("out/bottom.csv"), v.load(R + "top.csv"), v.load(R + "bottom.csv")
def cross(x, p, lvl):
    """Where the pressure first climbs through `lvl` behind its minimum downstream of the throat."""
    q = x > 0; x, p = x[q], p[q]; j = np.argmin(np.where(x < 4, p, 9))
    i = [k for k in range(j, len(x) - 1) if p[k] < lvl <= p[k + 1]][0]
    return x[i] + (lvl - p[i]) / (p[i + 1] - p[i]) * (x[i + 1] - x[i])
lvl = 0.45
xr, xs = cross(rt["x_H"], rt["p"], lvl), cross(t["x_H"], t["p"], lvl)
gx = [cross(*(lambda d: (d["x_H"], d["top"]))(v.load(f"out/wall_{f}.csv")), lvl) for f in (0.5, 0.7, 1.0)]
m = [v.scalar("Shock position on the upper wall", xs, xr, "throat heights", headline=True,
     note=f"Where p/p0 climbs through {lvl} behind the shock; the pressure taps are 0.14 to 0.24 apart. Three grids: " + ", ".join(f"{int(c):,} cells {x:.3f}" for c, x in zip(g["cells"], gx)))]
m.append(v.scalar("Lowest pressure on the upper wall over p0", t["p"].min(), rt["p"].min()))
for nm, s, r in (("upper", t, rt), ("lower", b, rb)):
    m.append(v.profile(f"Wall pressure, {nm} wall", v.at(r["x_H"], s["x_H"], s["p"]), r["p"], np.ptp(r["p"]), "measured range of p/p0"))
pan = [v.panel(f"Wall pressure, {nm} wall", "x/H", "p/p0", [("Bogar et al. 1983", r["x_H"], r["p"])], [("ours, SST", s["x_H"], s["p"])]) for nm, s, r in (("upper", t, rt), ("lower", b, rb))]
for j, x in enumerate((2.882, 4.611, 6.340, 7.493)):
    r, s = v.load(R + f"u{j}.csv"), v.load(f"out/u{j}.csv")
    m.append(v.profile(f"Velocity profile, x/H = {x}", v.at(r["y_H"], s["y_Hloc"], s["U"]), r["U"], r["U"].max(), "largest measured velocity"))
    pan.append(v.panel(f"Velocity, x/H = {x}", "u (m/s)", "y/h", [("experiment (LDV)", r["U"], r["y_H"])], [("ours, SST", s["U"], s["y_Hloc"])]))
sep = [x for x in m0["tau_sign_changes_top"] if x > 0]
v.finish(m, pan, f"Shock at {xs:.2f} throat heights against a measured {xr:.2f}; upper wall pressure within {m[2]['rms_pct']:.1f}% rms of its measured range.",
         "Computed two-dimensional, with a uniform core at the inlet; the channel is four throat heights wide and its side-wall layers were sucked away upstream and downstream, not in the diffuser. "
         + (f"The computed upper-wall friction changes sign at x/H = {', '.join('%.2f' % x for x in sep)}. " if sep else "The computed upper wall does not separate. ") + "How much each effect contributes is not established.")
