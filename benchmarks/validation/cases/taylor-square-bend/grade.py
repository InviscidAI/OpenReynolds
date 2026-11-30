import numpy as np, vkit as v
g = v.load("out/grid.csv"); m, pan = [], []
def cmp(k, f):
    o, r = v.load(f"out/{k}.csv"), v.load(f"reference/{k}.csv"); s = []
    for rs in (.1, .3, .5, .7, .9):
        a, b = abs(o["r_star"] - rs) < .01, abs(r["r_star"] - rs) < .01
        s += list(v.at(r["z_star"][b], np.r_[-o["z_star"][a][:1], o["z_star"][a]], np.r_[o[f][a][:1], o[f][a]]))
    return np.array(s), r[f], o, r
note = "Three grids, U at 60 degrees, r* = 0.7, z* = 0: " + ", ".join(f"{int(c):,} cells {x:.4f}" for c, x in zip(g["cells"], g["u60_r0.7_z0"]))
for k, t in (("m0.5", "0.5 widths before the bend"), ("t30", "30 degrees"), ("t60", "60 degrees"), ("t77.5", "77.5 degrees")):
    s, e, o, r = cmp(k, "U")
    m.append(v.profile(f"Streamwise velocity, {t}", s, e, 1.0, "bulk velocity", headline=k == "t60", note=note if k == "t60" else ("The inflow condition was set from the centre point of this station" if k == "m0.5" else "")))
    if k != "m0.5":
        s, e, _, _ = cmp(k, "V"); m.append(v.profile(f"Radial velocity, {t}", s, e, 1.0, "bulk velocity"))
        q = [.1, .5, .9]
        pan.append(v.panel(f"U, {t}", "z*", "U / bulk", [(f"r* = {a}", r["z_star"][abs(r["r_star"] - a) < .01], r["U"][abs(r["r_star"] - a) < .01]) for a in q], [(f"ours, {a}", o["z_star"][abs(o["r_star"] - a) < .01], o["U"][abs(o["r_star"] - a) < .01]) for a in q]))
h = [x for x in m if x.get("headline")][0]
v.finish(m, pan, f"The streamwise velocity 60 degrees into the bend is within {h['rms_pct']}% of the bulk velocity, RMS, at fifty measured points; the stations at 30 and 77.5 degrees within {m[1]['rms_pct']}% and {m[5]['rms_pct']}%, on {int(g['cells'][-1]):,} cells.",
         "The measured inflow is not quite the developing-duct profile used here (it already differs half a width before the bend); how much of the rest follows from it is not established. The two finest grids differ far less than the gap.")
