import numpy as np, vkit as v
r, s, c, f = v.load("reference/points.csv"), v.load("out/points.csv"), v.load("out/curve.csv"), v.load("out/refined.csv")
assert np.allclose(r["T_K"], s["T_K"])
ln = np.log; q = ln(s["tau_us"] / r["tau_us"]); ref = 100 * np.max(np.abs(f["tau_refined_us"] / f["tau_us"] - 1))
m = [v.profile("Ignition delay, 16 shocks", ln(s["tau_us"]), ln(r["tau_us"]), 1.0, "unit of the natural logarithm, so 10 percent here is a 10 percent ratio", headline=True, note=f"Every fourth reactor repeated with four times the steps and a hundredfold tighter tolerance: largest change {ref:.2f} percent."),
     v.scalar("Geometric mean of computed over measured delay", np.exp(q.mean()), 1.0)]
for lo, hi in ((1020, 1200), (980, 1020)):
    i = (r["T_K"] >= lo) & (r["T_K"] < hi)
    m.append(v.profile(f"Ignition delay from {r['T_K'][i].min():.0f} to {r['T_K'][i].max():.0f} K", ln(s["tau_us"][i]), ln(r["tau_us"][i]), 1.0, "unit of the natural logarithm", note=f"Geometric mean ratio {np.exp(q[i].mean()):.2f}"))
pan = [v.panel("Hydrogen ignition in air, 2 atm", "1000/T (1/K)", "ignition delay (microseconds)", [("Slack 1977", 1000 / r["T_K"], r["tau_us"], r["tau_us"] * r["rel_sd"])], [("ours, chemFoam", 1000 / c["T_K"], c["tau_us"])], logy=True)]
v.finish(m, pan, f"Computed ignition delays are on average {np.exp(q.mean()):.2f} times the 16 measured ones, with an RMS scatter of {100*np.sqrt(np.mean(q*q)):.0f} percent against a 17 percent standard deviation of the measurements.",
         f"The integration error is at most {ref:.1f} percent, so the difference is the mechanism and the idealised adiabatic constant-volume reactor. The delay rises steeply below 1,020 K, where a few kelvin change it by a factor. Their shares were not established.")
