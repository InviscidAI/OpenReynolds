import json, numpy as np, vkit as v
H, G = 0.300, 9.81
T = np.sqrt(H / G)
meta = json.load(open("out/meta.json"))
F = meta["grids"][-1]["dx"]
tag = lambda n, d=F: v.load(f"out/{n}_{d:g}.csv")
def vfront(f):
    """Straight line through x/H against t* for t* > 1, before the wall: the paper's average front velocity."""
    ts, x = f["t_s"] / T, f["x_m"] / H
    k = (ts > 1) & (x < 1.0 / H)
    return np.polyfit(ts[k], x[k], 1)[0]
vs = [(g["cells"], vfront(tag("front", g["dx"]))) for g in meta["grids"]]
m = [v.scalar("Surge-front speed over sqrt(gH), t* > 1", vs[-1][1], 1.56, "", headline=True, note="Grids: " + ", ".join(f"{c:,} cells {u:.3f}" for c, u in vs))]
rf, fr = v.load("reference/front.csv"), tag("front")
ours = v.at(rf["tstar"], fr["t_s"] / T, fr["x_m"] / H)
m.append(v.profile("Front position x/H", ours, rf["x_H"], 1.010 / H, "distance from the gate to the wall, 3.37 H"))
lev = tag("levels")
pan = [v.panel("Surge front on the dry bed", "t sqrt(g/H)", "x/H", [("Lobovsky et al. 2014", rf["tstar"][::4], rf["x_H"][::4])], [("ours", fr["t_s"][fr["x_m"] < 1.005] / T, fr["x_m"][fr["x_m"] < 1.005] / H)])]
for n in ("H1", "H2", "H3", "H4"):
    r = v.load(f"reference/{n}.csv")
    s = v.at(r["tstar"], lev["t_s"] / T, lev[n] / H)
    m.append(v.profile(f"Water level at {n}, whole record", s, r["h_H"], 1.0, "initial depth H"))
    k = r["tstar"] < 5.0
    m.append(v.profile(f"Water level at {n}, primary wave (t* < 5)", s[k], r["h_H"][k], 1.0, "initial depth H"))
    w = lev["t_s"] / T < r["tstar"][-1]
    pan.append(v.panel(f"Water level at {n}", "t sqrt(g/H)", "h/H", [("Lobovsky et al. 2014", r["tstar"][::2], r["h_H"][::2])], [("ours", lev["t_s"][w] / T, lev[n][w] / H)]))
pk, pr = v.load("reference/peaks_300.csv"), tag("pressure")
ours_pk = []
for i in range(4):
    p = pr[f"P{i+1}"] / 100
    # sensor 4 peaks later, as the water falls back (t* = 5.9 in the paper's Fig. 17); the others peak on the first impact
    k = pr["t_s"] / T < (6.0 if i == 3 else 5.0)
    ours_pk.append(p[k].max())
    lo, md, hi = pk["lo_mb"][i], pk["median_mb"][i], pk["hi_mb"][i]
    m.append(v.scalar(f"Impact pressure peak, sensor {i+1} ({pk['z_mm'][i]:g} mm)", p[k].max(), md, "mbar",
                      note=f"{'fall-back, t* < 6' if i == 3 else 'first impact, t* < 5'}; measured median of 100 runs, 95% of runs between {lo:g} and {hi:g} mbar; ours is {'inside' if lo <= p[k].max() <= hi else 'outside'} that band"))
pan.append(v.panel("Impact peaks up the end wall", "height, mm", "peak pressure, mbar", [("median of 100 runs", pk["z_mm"], pk["median_mb"]), ("97.5 percentile", pk["z_mm"], pk["hi_mb"]), ("2.5 percentile", pk["z_mm"], pk["lo_mb"])], [("ours", pk["z_mm"], ours_pk)]))
pw = [x["rms_pct"] for x in m if "primary wave" in x["name"]]
v.finish(m, pan, f"The surge front runs at {vs[-1][1]:.2f} sqrt(gH) against a measured 1.56, and the four water levels follow the primary wave to {min(pw):.1f} to {max(pw):.1f}% of the initial depth, on {meta['cells']:,} cells.",
         "The gate is removed instantly here; in the experiment it took 0.069 s (median), 0.39 time units, and it dragged a sheet of water up with it. How much of the front and pressure difference that accounts for is not established by these runs. Between t* = 6 and 7 the solve has one spike near 314 to 329 mbar on every sensor, when the falling water closes an air cavity in an incompressible two-dimensional solve; the experiment has nothing like it, and it is left out of the peaks above. The flow is laminar and two-dimensional in the solve; after the secondary wave breaks (t* about 6) the levels are sensitive to entrained air.")
