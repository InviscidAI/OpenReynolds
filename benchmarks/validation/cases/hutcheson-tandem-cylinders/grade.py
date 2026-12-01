import numpy as np, vkit as v
o, r = v.load("out/strouhal.csv"), v.load("reference/fig13.csv")
fine = o["coarsening"] == 1.0
F = {k: a[fine] for k, a in o.items()}
St = v.at(r["L_over_D"], F["L_over_D"], F["St"])
g = o["L_over_D"] == 3.7; k = np.argsort(o["cells"][g])
far, near = r["L_over_D"] >= 3.4, r["L_over_D"] <= 2.5
m = [v.profile("Strouhal number at six spacings", St, r["St"], r["St"].mean(), "mean measured Strouhal number", headline=True,
               note="Grids at L/D = 3.7: " + ", ".join("%d cells %.4f" % (a, b) for a, b in zip(o["cells"][g][k], o["St"][g][k]))),
     v.scalar("Strouhal number, L/D 3.4 and 3.7", St[far].mean(), r["St"][far].mean()),
     v.scalar("Strouhal number, L/D 1.435 to 2.5", St[near].mean(), r["St"][near].mean()),
     v.scalar("Strouhal number, L/D = 3", St[r["L_over_D"] == 3][0], r["St"][r["L_over_D"] == 3][0])]
t = v.load("out/lift_3.7.csv")
pan = [v.panel("Tone of two cylinders in line", "spacing L/D", "Strouhal number", [("Hutcheson et al., tone in the noise", r["L_over_D"], r["St"])], [("ours", F["L_over_D"], F["St"])]),
       v.panel("Drag of each cylinder", "spacing L/D", "mean drag coefficient", [], [("ours, upstream", F["L_over_D"], F["Cd_up"]), ("ours, downstream", F["L_over_D"], F["Cd_down"])]),
       v.panel("Lift at L/D = 3.7", "time, D/U", "lift coefficient", [], [("ours, upstream", t["t"], t["Cl_up"]), ("ours, downstream", t["t"], t["Cl_down"])])]
L = F["L_over_D"]; weak = L < 2.2
v.finish(m, pan, f"At spacings of 3.4 and 3.7 diameters, where both cylinders shed, the Strouhal number is {St[far].mean():.3f} against a measured {r['St'][far].mean():.2f}; over all six spacings the RMS difference is {m[0]['rms_pct']:.0f}% of the mean, because the calculation misses the flow regime below 3 diameters.",
         f"The three grids at L/D = 3.7 differ by {100 * (o['St'][g].max() / o['St'][g].min() - 1):.0f}% and rise toward the finest, away from the measurement. Below the change of regime the disagreement is of kind: at 2.5 diameters the calculation already sheds from both cylinders, where the experiment is still in the reattaching regime, and at 1.435 and 2 the lift is nearly steady (RMS {F['Cl_rms_down'][weak].max():.2f} on the downstream cylinder), so its frequency is that of a weak residual oscillation. The calculation is two-dimensional URANS with fully turbulent boundary layers; which of these moves the regime change is not established.")
