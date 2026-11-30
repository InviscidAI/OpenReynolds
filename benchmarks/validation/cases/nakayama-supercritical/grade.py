import numpy as np, vkit as v
PHI = {"0.693": -6.02, "0.893": -12.04, "0.949": -15.31, "1.000": -19.68}   # surface angle, deg, from the coordinate file
g = v.load("out/grid.csv"); R = "reference/"; IN = 1 / 24
w = {s: v.load(f"out/wall_a4_{s}.csv") for s in ("upper", "lower")}
for s in w:
    o = np.argsort(w[s]["x_c"]); w[s] = {k: a[o] for k, a in w[s].items()}
cp = {s: v.load(R + f"cp_{s}.csv") for s in w}
bl = {s: v.load(R + f"bl_{s}.csv") for s in w}
cpr = np.concatenate([cp[s]["cp"][1:-1] for s in w])
cpo = np.concatenate([v.at(cp[s]["x_c"][1:-1], w[s]["x_c"], w[s]["cp"]) for s in w])
m = [v.profile("Surface pressure coefficient, both surfaces", cpo, cpr, np.ptp(cpr), "measured range of Cp", headline=True,
               note="Quoted uncertainty 0.03 in Cp. The nose and trailing-edge taps at x/c = 0 and 1 are left out: the two surfaces share them. Lift on three grids: " + ", ".join(f"{int(c):,} cells {x:.4f}" for c, x in zip(g["cells"], g["cl"])))]
pan = [v.panel("Surface pressure", "x/c", "Cp", [(f"Nakayama, {s}", cp[s]["x_c"], cp[s]["cp"], .03) for s in w], [(f"ours, {s}", w[s]["x_c"], w[s]["cp"]) for s in w])]
ex, si = [], []
for s in w:
    ut = np.sign(w[s]["cf"]) * np.sqrt(np.abs(w[s]["cf"]) / 2)   # negative where ours is reversed
    x = bl[s]["x_c"]; k = x < 1
    m.append(v.profile(f"Friction velocity, {s} surface", v.at(x[k], w[s]["x_c"], ut), bl[s]["ut_uref"][k], bl[s]["ut_uref"][0], "friction velocity at the first station"))
    ex.append((f"Clauser fit, {s}", x, bl[s]["ut_uref"])); q = (w[s]["x_c"] > .4) & (w[s]["x_c"] < .995)
    si.append((f"ours, {s}", w[s]["x_c"][q], ut[q]))
pan.append(v.panel("Friction velocity", "x/c", "u_tau/Uref", ex, si))
for x in ("0.693", "0.893", "0.949", "1.000"):
    e, o = v.load(R + f"u_x{x}.csv"), v.load(f"out/u_x{x}.csv")
    ph = np.radians(PHI[x]); sp = o["ux"] * np.cos(ph) + o["uz"] * np.sin(ph)
    m.append(v.profile(f"Velocity profile, upper surface, x/c = {x}", v.at(e["y_in"] * IN, o["y_c"], sp), e["u"], 1.0, "freestream speed"))
    q = o["y_c"] < 1.15 * (e["y_in"] * IN).max()
    pan.append(v.panel(f"Velocity, x/c = {x}", "U/Uref", "y/c, normal", [("hot wire", e["u"], e["y_in"] * IN)], [("ours, SST", sp[q], o["y_c"][q])]))
v.finish(m, pan, f"The surface pressure is within {m[0]['rms']:.3f} RMS in Cp of the measurement, {m[0]['rms_pct']:.1f} percent of its range, on {int(g['cells'][-1]):,} cells.",
         "Not established. The wind-tunnel angle is used as it stands in free air, and the source gives no wall correction, so an effective-angle difference cannot be separated from the model's.")
