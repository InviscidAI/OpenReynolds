import numpy as np, vkit as v
o, r, g, s = v.load("out/tones.csv"), v.load("reference/fig10.csv"), v.load("out/grid.csv"), v.load("out/spectra.csv")
dom = r["dominant"] == 1
def nearest(M):
    i = np.nonzero(dom)[0]; return i[np.argmin(abs(r["M"][i] - M))]
idx = [nearest(M) for M in o["M"]]
assert all(abs(r["M"][i] - M) < .01 for i, M in zip(idx, o["M"]))
meas = r["f_hz"][idx]
rel = o["f_dominant_hz"] / meas - 1
hi = o["M"] >= .79
m = [v.profile("Dominant frequency, seven Mach numbers, relative difference", rel, 0 * rel, 1.0, "measured frequency at each Mach number", headline=True,
               note="Grids at M = 0.8: " + ", ".join("%d cells %.0f Hz" % (a, b) for a, b in zip(g["cells"], g["f_dominant_hz"])))]
for M, f, q in zip(o["M"], o["f_dominant_hz"], meas):
    m.append(v.scalar(f"Dominant frequency, M = {M:g}", f, q, "Hz"))
sub = o["M"] < 1
m.append(v.scalar("Displacement thickness ahead of the lip", 1e3 * np.mean(o["delta_star_m"]), .105 * 25.4, "mm", note="A check on the set-up: mean over the runs, 20 mm upstream of the lip, against 0.105 in without the cavity"))
m.append(v.scalar("Boundary-layer thickness ahead of the lip, subsonic runs", 1e3 * np.mean(o["delta99_m"][sub]), .65 * 25.4, "mm", note="A check on the set-up. Left out above Mach 1, where the lip's compression wave crosses the sampled line and the 99% point is not the layer's edge"))
pan = [v.panel("Cavity tones, length to depth 2", "Mach number", "frequency, Hz", [("Rossiter, dominant", r["M"][dom], r["f_hz"][dom]), ("Rossiter, others present", r["M"][~dom], r["f_hz"][~dom])],
               [("ours, dominant", o["M"], o["f_dominant_hz"])])]
for M in (.8, .95):
    i = nearest(M); k = (r["M"] > M - .02) & (r["M"] < M + .02)
    y = s[f"M{M:g}"]
    pan.append(v.panel(f"Pressure spectrum at x/L = 0.9, M = {M:g}", "frequency, Hz", "dB re q squared per Hz", [("Rossiter's tones", r["f_hz"][k], np.full(k.sum(), y.max()))], [("ours", s["f_hz"], y)]))
v.finish(m, pan, f"The dominant tone is within {100 * abs(rel[hi]).max():.0f}% of the measured frequency at the five Mach numbers from 0.8 to 1.2 (median {100 * np.median(abs(rel[hi])):.0f}%) and {100 * m[0]['rms']:.0f}% RMS over all seven from 0.5.",
         f"The three grids at Mach 0.8 differ by {100 * (g['f_dominant_hz'].max() / g['f_dominant_hz'].min() - 1):.1f}%. At Mach 0.6 the calculation settles on a tone between the two the experiment lists, 757 and 1126 Hz. The calculation is two-dimensional where the cavity was 2 in wide, its frequencies sit a few per cent high at most Mach numbers, and the stagnation temperature that sets the speed is assumed; how much each contributes is not established. The analyser in the experiment had a bandwidth of 15.5%.")
