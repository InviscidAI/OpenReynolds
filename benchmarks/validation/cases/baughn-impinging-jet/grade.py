import numpy as np, vkit as v
g = v.load("out/grid.csv")
m, pan = [], []
for k, name, re in (("2lr", "H/D 2, Re 23,000", 23000), ("2hr", "H/D 2, Re 70,000", 70000), ("6lr", "H/D 6, Re 23,000", 23000)):
    r, s = v.load(f"reference/nu_{k}.csv"), v.load(f"out/nu_{k}_g3.csv")
    y, ref = s["Nu"] / re**0.7, r["Nu_Re07"]
    sim = np.interp(r["r_D"], s["r_D"], y)
    s0 = float(np.interp(0, s["r_D"], y))
    m.append(v.scalar(f"Stagnation Nu, {name}", s0 * re**0.7, ref[0] * re**0.7, headline=(k == "2lr"),
             note="Three grids: " + ", ".join(f"{int(c):,} cells {x:.1f}" for c, x in zip(g["cells"], g["Nu0"])) if k == "2lr" else ""))
    m.append(v.profile(f"Nu along the plate, {name}", sim, ref, ref[0], "measured stagnation value"))
    ok = s["r_D"] < 5.3
    pan.append(v.panel(name, "r/D", "Nu / Re^0.7", [("Baughn et al.", r["r_D"], ref)], [("ours, SST", s["r_D"][ok], y[ok])]))
for rr in (10, 25):
    r, s = v.load(f"reference/u_2lr_{rr}.csv"), v.load(f"out/u_2lr_{rr}.csv")
    m.append(v.profile(f"Velocity profile, H/D 2, Re 23,000, r/D = {rr/10}", v.at(r["y_D"], s["y_D"], s["U_Ub"]), r["U_Ub"], 1.0, "bulk velocity"))
    pan.append(v.panel(f"Velocity, r/D = {rr/10}", "|U|/Ub", "y/D", [("Cooper et al. 1993", r["U_Ub"], r["y_D"])], [("ours, SST", s["U_Ub"], s["y_D"])]))
ch = {}
for k in ("2lr", "2hr", "6lr"):
    a, b = v.load(f"out/nu_{k}_g2.csv"), v.load(f"out/nu_{k}_g3.csv")
    q = np.linspace(.1, 5, 50)
    ch[k] = 100 * np.max(np.abs(np.interp(q, b["r_D"], b["Nu"]) / np.interp(q, a["r_D"], a["Nu"]) - 1))
v.finish(m, pan, "Stagnation Nusselt number " + ", ".join(f"{x['error_pct']:+.1f}" for x in m[:6:2]) + " percent from the measurement at H/D 2 (Re 23,000 and 70,000) and H/D 6 (Re 23,000); along the plate " + ", ".join(f"{x['rms_pct']:.1f}" for x in m[1:6:2]) + " percent RMS of the stagnation value.",
         f"Between the two finest grids Nu within r/D = 5 changes by at most {ch['2lr']:.0f} percent (H/D 2, Re 23,000), {ch['2hr']:.0f} percent (H/D 2, Re 70,000) and {ch['6lr']:.0f} percent (H/D 6); the runs stop after 5,000 iterations with temperature and k residuals near 1e-5, so the outer plate is the least settled part. The solved Nu is too high inside r/D = 1.5 and shows no dip and second peak, which belongs to the turbulence model at this resolution; which term is responsible was not established. The value on the axis carries a kink of about 1 percent from the wedge's first cell.")
