import numpy as np, vkit as v
d, r, q, s = v.load("reference/door.csv"), v.load("reference/room.csv"), v.load("reference/rates.csv"), v.load("out/rows.csv")
o, p, o1 = v.load("out/door.csv"), v.load("out/room.csv"), v.load("out/door_q1.csv")
i = int(np.argmin(s["dx_m"])); seven = s["convective_fraction"] == 0.7; one = int(np.argmax(s["convective_fraction"]))
g = lambda k: ", ".join(f"{int(c):,} cells {x:.3f}" for c, x in sorted(zip(s["cells"][seven], s[k][seven])))
m = [v.profile("Doorway velocity on the centreline", v.at(d["z_m"], o["z_m"], o["v_ms"]), d["v_ms"], np.ptp(d["v_ms"]), "measured range of velocity", headline=True),
     v.profile("Doorway temperature on the centreline", v.at(d["z_m"], o["z_m"], o["T_C"]), d["T_C"], np.ptp(d["T_C"]), "measured range of temperature", note="Bare thermocouples, uncorrected, as in the table."),
     v.profile("Room temperature in the front corner", v.at(r["z_m"], p["z_m"], p["T_C"]), r["T_C"], np.ptp(r["T_C"]), "measured range of temperature"),
     v.scalar("Mass flow out of the door", s["out_kgs"][i], q["out_kgs"][0], "kg/s", note="Three grids: " + g("out_kgs") + f". With all of the heat given to the gas: {s['out_kgs'][one]:.3f}."),
     v.scalar("Mass flow in through the door", s["in_kgs"][i], q["in_kgs"][0], "kg/s", note="Three grids: " + g("in_kgs")),
     v.scalar("Neutral-plane height", s["zn_m"][i], q["zn_m"][0], "m", note="Three grids: " + g("zn_m"))]
pan = [v.panel("Doorway of a burning room", "height (m)", "outflow velocity (m/s)", [("Steckler et al., test 14", d["z_m"], d["v_ms"])], [("ours, k-epsilon", o["z_m"], o["v_ms"])]),
       v.panel("Doorway temperature", "height (m)", "temperature (C)", [("Steckler et al., test 14", d["z_m"], d["T_C"])], [("ours, 70 percent of the heat", o["z_m"], o["T_C"]), ("all of the heat", o1["z_m"], o1["T_C"])]),
       v.panel("Room, front corner", "height (m)", "temperature (C)", [("Steckler et al., test 14", r["z_m"], r["T_C"])], [("ours", p["z_m"], p["T_C"])])]
print(s)
v.finish(m, pan, f"The doorway velocity profile is within {m[0]['rms_pct']:.0f} percent of its measured range (RMS); the computed outflow is {s['out_kgs'][i]:.3f} kg/s against 0.571 and the neutral plane {s['zn_m'][i]:.2f} m against 1.03 m.",
         "XX")
