import numpy as np, vkit as v
m, pan = [], []
for k, head in (("sphere", True), ("cylinder", False)):
    o, r, g = v.load(f"out/{k}.csv"), v.load(f"reference/{k}.csv"), v.load(f"out/grid_{k}.csv")
    e = o["Re_radius"] * (o["cp_stag"] - 1)
    ours = v.at(np.log10(r["Re_radius"]), np.log10(o["Re_radius"]), e)
    note = "Three grids at Re 20, eps: " + ", ".join(f"{int(c):,} cells {20 * (x - 1):.4f}" for c, x in zip(g["cells"], g["cp_stag"]))
    m.append(v.profile(f"eps = Re (cp0 - 1), {k}", ours, r["eps"], r["eps"].mean(), "mean measured eps", headline=head, note=note))
    m.append(v.scalar(f"Mean of eps over the measured points, {k}", np.nanmean(ours), r["eps"][np.isfinite(ours)].mean()))
    cp, rc = 1 + ours / r["Re_radius"], 1 + r["eps"] / r["Re_radius"]
    m.append(v.profile(f"Stagnation pressure coefficient, {k}", cp, rc, 1.0, "dynamic pressure"))
    pan.append(v.panel(f"Viscous excess, {k}", "Re on the radius", "Re (cp0 - 1)", [("Homann 1936", r["Re_radius"], r["eps"])], [("ours, laminar", o["Re_radius"], e)], logx=True))
    pan.append(v.panel(f"Stagnation pressure, {k}", "Re on the radius", "cp0", [("Homann 1936", r["Re_radius"], rc)], [("ours, laminar", o["Re_radius"], o["cp_stag"])], logx=True))
v.finish(m, pan, f"The viscous rise of stagnation pressure, Re (cp0 - 1), is within {m[0]['rms_pct']}% RMS of the measured points on the sphere and {m[3]['rms_pct']}% on the cylinder; the pressure coefficient itself within {m[2]['rms_pct']}% and {m[5]['rms_pct']}% of the dynamic pressure.",
         "Ours is below the measurements at every point of the sphere and nearly every one of the cylinder, on grids that agree to 1 to 3%. The bodies were 8 to 20 mm across in an oil channel 148 mm wide; the author corrected for its walls and for the size of the pressure hole, but not point by point in print, so how much of the gap those corrections leave is not established. Multiplying by Re also magnifies the scatter at high Re, where the excess is a few per cent of the dynamic pressure.")
