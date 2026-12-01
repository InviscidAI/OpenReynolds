import numpy as np, vkit as v
g = v.load("out/grid.csv")
m, pan, S = [], [], {1: "4 cm cylinders", 2: "2 cm cylinders"}
spread = 0
for s in S:
    o = v.load(f"out/sample{s}.csv")
    spread = max(spread, np.abs(o["T"] - o["T_mic_from_centre"])[o["f_hz"] >= 200].max())
    for q, name in (("T", "transmittance"), ("R", "reflectance")):
        r = v.load(f"reference/{q}_sample{s}.csv")
        m.append(v.profile(f"Power {name}, {S[s]}", v.at(r["f_hz"], o["f_hz"], o[q]), r["value"], 1.0, "incident power",
                           headline=(s == 1 and q == "T"),
                           note="Three meshes: lowest transmittance " + ", ".join("%.4f" % x for x in g["T_min"][g["sample"] == s]) if q == "T" else ""))
        pan.append(v.panel(f"{name.capitalize()}, {S[s]}", "frequency, Hz", f"power {name}", [("measured", r["f_hz"], r["value"])], [("ours", o["f_hz"], o[q])]))
r, o = v.load("reference/T_sample1.csv"), v.load("out/sample1.csv")
b = (r["f_hz"] >= 1350) & (r["f_hz"] <= 1750)
ours = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
gap = (o["f_hz"] >= 1350) & (o["f_hz"] <= 1750)
mean = ours(o["T"][gap], o["f_hz"][gap]) / np.ptp(o["f_hz"][gap])
m.insert(1, v.scalar("Mean transmittance in the band gap, 1350 to 1750 Hz", mean, r["value"][b].mean(), "", note=f"Mean of {int(b.sum())} measured points"))
v.finish(m, pan, f"In the band gap the barrier passes {100 * mean:.0f}% of the incident power against a measured {100 * r['value'][b].mean():.0f}%; RMS difference in transmittance {m[0]['rms']:.2f} over 0.2 to 2.8 kHz.",
         f"The meshes agree to the third decimal. Placing the rear microphone 10 cm from the cylinder's centre instead of its surface, which the paper leaves open, changes the transmittance by up to {spread:.2f}. The measured points scatter by about 0.2 around a smooth curve even where the barrier is transparent; the cause of that scatter is not established here.")
