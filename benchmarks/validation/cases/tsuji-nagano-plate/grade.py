import numpy as np, vkit as v
g = v.load("out/grid.csv")
m, pan = [], []
lg = lambda q, x, y: np.exp(v.at(np.log(q), np.log(x), np.log(y)))
for key, name in (("60", "wall 60 C"), ("100", "wall 100 C")):
    r, s = v.load(f"reference/nu_tw{key}.csv"), v.load(f"out/nu_{key}_g3.csv")
    sim = lg(r["GrPr"], s["GrPr"], s["Nu"])
    tb, lam = r["GrPr"] > 3.5e9, r["GrPr"] < 1.5e9
    rel = sim / r["Nu"] - 1
    m.append(v.profile(f"Nusselt number, turbulent range, {name}", sim[tb] / r["Nu"][tb], np.ones(tb.sum()), 1.0, "measured value, point by point", headline=(key == "60"),
             note="Three grids, Nu at x = 2.535 m: " + ", ".join(f"{int(c):,} cells {x:.1f}" for c, x in zip(g["cells"], g["Nu_2535"])) if key == "60" else f"mean {100*rel[tb].mean():+.1f} percent"))
    m.append(v.profile(f"Nusselt number, laminar range (Gr Pr below 1.5e9), {name}", sim[lam] / r["Nu"][lam], np.ones(lam.sum()), 1.0, "measured value, point by point", note=f"mean {100*np.nanmean(rel[lam]):+.1f} percent; solved turbulent from the leading edge"))
    if key == "60": mean60 = 100 * rel[tb].mean()
    ok = s["GrPr"] > 5e6
    pan.append(v.panel(f"Nusselt number, {name}", "Gr Pr", "Nu", [("Tsuji & Nagano 1988", r["GrPr"], r["Nu"], 0.06 * r["Nu"])], [("ours, SST", s["GrPr"][ok], s["Nu"][ok])], logx=True, logy=True))
r, s = v.load("reference/tau.csv"), v.load("out/nu_60_g3.csv")
sim = v.at(np.log(r["Gr"]), np.log(s["Gr"]), s["tau"]); tb = r["Gr"] > 1e10
m.append(v.profile("Wall shear over rho Ub^2, Gr above 1e10", sim[tb] / r["tau"][tb], np.ones(tb.sum()), 1.0, "measured value, point by point"))
ok = s["Gr"] > 1e8
pan.append(v.panel("Wall shear", "Gr", "tau / (rho Ub^2)", [("Tsuji & Nagano 1988", r["Gr"], r["tau"], 0.04 * r["tau"])], [("ours, SST", s["Gr"][ok], s["tau"][ok])], logx=True))
for x in (1438, 2535, 3244):
    e, o = v.load(f"reference/prof_{x}.csv"), v.load(f"out/prof_{x}.csv")
    m.append(v.profile(f"Velocity, x = {x/1000} m", v.at(e["y_mm"], o["y_mm"], o["U"]), e["U"], np.nanmax(e["U"]), "measured peak"))
    m.append(v.profile(f"Temperature, x = {x/1000} m", v.at(e["y_mm"], o["y_mm"], o["theta"]), e["theta"], 1.0, "plate minus ambient"))
    y = np.unique(np.searchsorted(o["y_mm"], np.geomspace(.24, 250, 150)).clip(0, len(o["y_mm"]) - 1))
    pan.append(v.panel(f"Profiles, x = {x/1000} m", "distance from the plate, mm", "theta, and U in m/s", [("theta, measured", e["y_mm"], e["theta"]), ("U, measured", e["y_mm"], e["U"])], [("theta, ours", o["y_mm"][y], o["theta"][y]), ("U, ours", o["y_mm"][y], o["U"][y])], logx=True))
v.finish(m, pan, f"Nusselt number in the turbulent range {mean60:+.1f} percent from the measurements on average at a 60 C wall ({m[0]['rms_pct']:.1f} percent RMS of the points, 6 percent stated uncertainty).",
         "Raising the ambient turbulence tenfold changed Nu at 2.535 m by %+.1f percent on the middle grid. The grid study bounds the discretisation part; the rest is the model, the unmodelled ambient stratification and the data, not separated." % (100 * (np.interp(2.535, *[v.load("out/nu_60_k1e-4.csv")[k] for k in ("x_m", "Nu")]) / np.interp(2.535, *[v.load("out/nu_60_g2.csv")[k] for k in ("x_m", "Nu")]) - 1)))
