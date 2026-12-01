import numpy as np, vkit as v
r, s, c, f = v.load("reference/points.csv"), v.load("out/points.csv"), v.load("out/curve.csv"), v.load("out/refined.csv")
assert np.allclose(r["T_K"], s["T_K"]) and np.allclose(r["mix"], s["mix"])
ln = lambda a: np.log(np.asarray(a))
scale = "unit of the natural logarithm, so 10 percent here is a 10 percent ratio"
q = ln(s["tau_us"] / r["tau_us"])
ref = np.max(np.abs(f["tau_refined_us"] / f["tau_us"] - 1)) * 100
names = {1: "equivalence ratio 1.0 in argon", 2: "equivalence ratio 0.3 in nitrogen and argon", 3: "equivalence ratio 1.33 in nitrogen", 4: "equivalence ratio 0.4 in nitrogen"}
m = [v.profile("Ignition delay, all 94 shocks", ln(s["tau_us"]), ln(r["tau_us"]), 1.0, scale, headline=True,
               note=f"Every sixth reactor repeated with four times the steps and a hundredfold tighter tolerance: largest change {ref:.2f} percent."),
     v.scalar("Geometric mean of computed over measured delay", np.exp(q.mean()), 1.0)]
for k in names:
    i = r["mix"] == k
    m.append(v.profile(f"Ignition delay, {names[k]}", ln(s["tau_us"][i]), ln(r["tau_us"][i]), 1.0, scale, note=f"Geometric mean ratio {np.exp(q[i].mean()):.2f}; the reference's own relative standard deviation averages {100*np.mean(r['rel_sd'][i]):.0f} percent."))
pan = []
for k in (4, 2, 1, 3):
    i, j = r["mix"] == k, c["mix"] == k
    pan.append(v.panel(f"CH4, {names[k]}", "1000/T (1/K)", "ignition delay (microseconds)", [("Levy et al. 2006", 1000 / r["T_K"][i], r["tau_us"][i], r["tau_us"][i] * r["rel_sd"][i])],
                       [(f"ours, chemFoam, {np.mean(c['p_Pa'][j])/101325:.1f} atm", 1000 / c["T_K"][j], c["tau_us"][j])], logy=True,
                       note="The line is at the set's mean pressure; the grade uses each shock's own pressure."))
within = np.mean(np.abs(q) < np.log(1 + 2 * r["rel_sd"]))
v.finish(m, pan, f"Computed ignition delays are on average {np.exp(q.mean()):.2f} times the measured ones over 94 shocks, with an RMS scatter of {100*np.sqrt(np.mean(q*q)):.0f} percent; {100*within:.0f} percent of the points fall within two standard deviations of the reference.",
         "The integration error is below " + f"{max(ref, 0.1):.1f} percent, so the difference is the mechanism and the idealised adiabatic constant-volume reactor against a real shock tube. Which of the two was not established.")
