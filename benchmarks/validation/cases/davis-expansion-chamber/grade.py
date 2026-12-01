import numpy as np, vkit as v
r, s, g = v.load("reference/fig9.csv"), v.load("out/tl.csv"), v.load("out/grid.csv")
# NACA 1192 Table I: the correction the authors subtracted from the measured level drop
MEAS = [0, .87, 1.74, 3.52, 5.38, 7.16, 9.54, 12.04, 15.07, 19.09, 21.82, 25.58, 31.83, 36.35, 45.98, 52.02, 66.02]
CORR = [0, .42, .83, 1.58, 2.28, 2.92, 3.52, 4.08, 4.61, 5.11, 5.34, 5.58, 5.80, 5.90, 5.98, 6.00, 6.02]
drop = 20 * np.log10((1 + s["R"]) / s["T"])
att = drop - np.interp(drop, MEAS, CORR)
M = {1: (4, 24), 2: (16, 24), 3: (36, 24), 4: (64, 24), 5: (16, 6), 6: (16, 12), 7: (16, 48)}
sim, per, pan = np.full(len(r["f_hz"]), np.nan), [], []
top = r["att_db"].max()
for k, (mr, L) in M.items():
    a, b = r["muffler"] == k, s["muffler"] == k
    sim[a] = v.at(r["f_hz"][a], s["f_hz"][b], att[b])
    per.append(v.profile(f"Muffler {k}: area ratio {mr}, {L} in long", sim[a], r["att_db"][a], top, "largest measured attenuation"))
    pan.append((k, v.panel(f"Area ratio {mr}, chamber {L} in", "frequency, Hz", "attenuation, dB", [("NACA 1192, measured", r["f_hz"][a], r["att_db"][a])], [("ours, processed as measured", s["f_hz"][b], att[b])])))
head = v.profile("Attenuation, all seven mufflers", sim, r["att_db"], top, "largest measured attenuation", headline=True,
                 note="Three meshes each; the largest change in peak attenuation from the middle to the finest is %.3f dB" % max(abs(g["tl_max"][i * 3 + 2] - g["tl_max"][i * 3 + 1]) for i in range(7)))
i700 = (r["muffler"] == 4) & (r["f_hz"] == 700)
m = [head] + per + [v.scalar("Muffler 4 at 700 Hz, above the first radial mode's cut-on", sim[i700][0], r["att_db"][i700][0], "dB")]
order = [2, 4, 3, 1, 7, 6, 5]
med = float(np.median(sim - r["att_db"]))
v.finish(m, [dict(pan)[k] for k in order],
         f"RMS difference {head['rms']:.1f} dB over {head['points']} measured points on seven mufflers with attenuations up to {top:.0f} dB.",
         f"The median signed difference is {med:+.1f} dB. The three meshes agree far more closely than that, so the mesh is not the difference. The calculation has no losses and no wall motion, and its troughs are sharp; the measured points scatter by a few dB about a smooth curve.")
