import numpy as np, vkit as v
R = "reference/"
a, s = v.load(R + "axial.csv"), v.load("out/axial.csv")
c = [v.load(f"out/axial_g{k}.csv") for k in ("0.5", "0.75")]
note = "Centreline temperature at half the flame length on three grids: " + ", ".join(f"{np.interp(337.5, q['s_mm'], q['T']):.0f} K" for q in c + [s])
m = [v.profile("Centreline temperature", v.at(a["x_mm"], s["s_mm"], s["T"]), a["T"], np.ptp(a["T"]), "measured range of centreline temperature", headline=True, note=note),
     v.profile("Centreline mixture fraction", v.at(a["x_mm"], s["s_mm"], s["Z"]), a["Z"], np.ptp(a["Z"]), "measured range"),
     v.profile("Centreline water mass fraction", v.at(a["x_mm"], s["s_mm"], s["YH2O"]), a["YH2O"], np.ptp(a["YH2O"]), "measured range")]
u = v.load(R + "velocity.csv")
m.append(v.profile("Centreline velocity", v.at(u["x_mm"], s["s_mm"], s["Ux"]), u["u_ms"], np.ptp(u["u_ms"]), "measured range", note="Against the ETH Zurich velocity data for the same flame."))
pan = [v.panel("Hydrogen jet flame, centreline", "x (mm)", "temperature (K)", [("Barlow & Carter", a["x_mm"], a["T"])], [("ours, k-epsilon and EDC", s["s_mm"], s["T"])]),
       v.panel("Centreline mixture fraction", "x (mm)", "mixture fraction", [("Barlow & Carter", a["x_mm"], a["Z"])], [("ours", s["s_mm"][s["s_mm"] > 80], s["Z"][s["s_mm"] > 80])])]
pan.append(v.panel("Centreline velocity", "x (mm)", "velocity (m/s)", [("ETH Zurich LDV", u["x_mm"], u["u_ms"])], [("ours", s["s_mm"][s["s_mm"] > 30], s["Ux"][s["s_mm"] > 30])]))
for q, l, x in (("x14", "1/4", 168.75), ("x12", "1/2", 337.5), ("x34", "3/4", 506.25)):
    r, o = v.load(R + q + ".csv"), v.load(f"out/{q}.csv")
    m.append(v.profile(f"Temperature across the flame at {l} of its length", v.at(r["r_mm"], o["s_mm"], o["T"]), r["T"], np.ptp(r["T"]), "measured range"))
    pan.append(v.panel(f"Temperature at {l} of the flame length", "r (mm)", "temperature (K)", [("Barlow & Carter", r["r_mm"], r["T"])], [("ours", o["s_mm"][o["s_mm"] < 90], o["T"][o["s_mm"] < 90])]))
i, j = int(np.argmax(a["T"])), int(np.argmax(s["T"]))
print(note)
v.finish(m, pan, f"Centreline temperature is within {m[0]['rms_pct']:.0f} percent of its measured range (RMS); it peaks at {s['T'][j]:.0f} K at {s['s_mm'][j]:.0f} mm, against {a['T'][i]:.0f} K at {a['x_mm'][i]:.0f} mm measured.", f"The three grids agree to about one percent in temperature, so the difference is the model. Fuel and air mix too slowly on the axis (mixture fraction {np.interp(337.5, s['s_mm'], s['Z']):.3f} against {a['Z'][3]:.3f} at half the flame length), which makes the flame too long and its edge too wide, while the axial velocity is {np.mean(v.at(u['x_mm'], s['s_mm'], s['Ux']) / u['u_ms'] - 1) * 100:.0f} percent above the measured one on average. reactingFoam diffuses species with the full turbulent viscosity (a turbulent Schmidt number of one), C1 = 1.6 slows the spreading further, and radiation and buoyancy are left out; their shares were not established.")
