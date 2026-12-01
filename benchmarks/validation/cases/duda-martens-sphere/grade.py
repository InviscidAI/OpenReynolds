import json
import numpy as np, vkit as v
r, s, g = v.load("reference/fig9.csv"), v.load("out/hrtf.csv"), v.load("out/grid.csv")
meta = json.load(open("out/meta.json"))
mu = s["mu"]
def smooth(H):
    """Mean of |H|^2 over a 10% band, as the authors smoothed theirs."""
    f = np.linspace(.95, 1.05, 21)
    return 10 * np.log10(np.mean([np.interp(mu * a, mu, H * H) for a in f], axis=0))
names = {150: "150 degrees", 180: "180 degrees (bright spot)", 0: "0 degrees (facing the source)", 90: "90 degrees"}
span = np.ptp(r["response_db"])
sim, pan, per = np.full(len(r["mu"]), np.nan), [], []
for t in (150, 180, 0, 90):
    a = r["theta_deg"] == t; y = smooth(s[f"H{t}"])
    sim[a] = v.at(r["mu"][a], mu, y)
    per.append(v.profile(names[t], sim[a], r["response_db"][a], span, "measured range, 150 to 0 degrees"))
    pan.append(v.panel(f"Incidence {names[t]}", "ka", "level re free field, dB", [("Duda & Martens, measured", r["mu"][a], r["response_db"][a])], [("ours", mu, y)], logx=True))
head = v.profile("Response at four angles", sim, r["response_db"], span, "measured range", headline=True,
                 note="Three meshes: at mu = 40 the 150 degree level is " + ", ".join("%.3f" % x for x in g["db150_at_mu40"]) + " dB")
lo = r["mu"] < 12
m = [head, v.profile("Response at four angles, ka below 12", sim[lo], r["response_db"][lo], span, "measured range")] + per
def both(t): a = r["theta_deg"] == t; return r["mu"][a], r["response_db"][a]
first = v.panel("Facing the source and in the shadow", "ka", "level re free field, dB", [(f"measured, {t} degrees", *both(t)) for t in (0, 150)],
                [(f"ours, {t} degrees", mu, smooth(s[f"H{t}"])) for t in (0, 150)], logx=True)
v.finish(m, [first] + pan, f"RMS difference {head['rms']:.1f} dB over {head['points']} measured points whose levels span {span:.0f} dB; {m[1]['rms']:.1f} dB below ka = 12.",
         f"The solver agrees with the exact series for a rigid sphere to {meta['rms_error_vs_series_db']:.3f} dB RMS, so the numerical part is not the difference. The largest gap is at 180 degrees above ka = 12, where the measured level falls below that of a point on a rigid sphere; the authors' own theory line shows the same gap. Its cause is not established.")
