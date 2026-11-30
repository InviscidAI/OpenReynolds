import numpy as np, vkit as v
R = "reference/"; g = v.load("out/grid.csv")
cp, cf, o, of = v.load(R + "cp.csv"), v.load(R + "cf.csv"), v.load("out/cp.csv"), v.load("out/cf.csv")
assert np.allclose(cp["x_L"], o["x_L"]) and np.allclose(cf["phi"], of["phi"])
rg = np.ptp(cp["cp"])
gr = [100 * v.rms(v.load(f"out/{t}cp.csv")["cp"], cp["cp"]) / rg for t in ("g0_", "g1_", "")]
m = [v.profile("Surface pressure coefficient, whole body", o["cp"], cp["cp"], rg, "measured range of Cp", headline=True,
               note="The 42 readings of the nose-tip tap are inside the first surface face and are dropped. Three grids: " + ", ".join(f"{int(c):,} cells {x:.2f} percent" for c, x in zip(g["cells"], gr)))]
pan = []
for ph, lab in ((0.0, "windward meridian"), (91.2, "side"), (180.0, "leeward meridian")):
    k = cp["phi"] == ph; s = np.argsort(cp["x_L"][k])
    m.append(v.profile(f"Pressure coefficient, {lab}", o["cp"][k], cp["cp"][k], rg, "measured range of Cp"))
    pan.append(v.panel(f"Pressure, {lab}", "x/L", "Cp", [("Kreplin", cp["x_L"][k], cp["cp"][k])], [("ours, SST", o["x_L"][k][s], o["cp"][k][s])]))
m.append(v.profile("Wall shear coefficient, all stations past the trip", of["cf"], cf["cf"], cf["cf"].mean(), "mean measured cf"))
for x in (0.48, 0.738, 0.936):
    k = cf["x_L"] == x
    m.append(v.profile(f"Wall shear coefficient, x/L = {x}", of["cf"][k], cf["cf"][k], cf["cf"][k].mean(), "mean measured cf at the station"))
    s = np.argsort(cf["phi"][k])
    pan.append(v.panel(f"Wall shear, x/L = {x}", "phi, deg from windward", "cf", [("hot film", cf["phi"][k], cf["cf"][k])], [("ours, SST", of["phi"][k][s], of["cf"][k][s])]))
v.finish(m, pan, f"Surface pressure over the whole body is within {m[0]['rms']:.3f} RMS in Cp ({m[0]['rms_pct']:.1f} percent of its range) on {int(g['cells'][-1]):,} cells; wall shear within {m[4]['rms_pct']:.0f} percent of its mean.",
         "Not established. The rear sting, the open-jet tunnel and the transition strip are not modelled; the first affects the last few percent of the length.")
