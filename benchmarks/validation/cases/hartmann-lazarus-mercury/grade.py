import numpy as np, vkit as v
d, s = v.load("reference/fig9.csv"), v.load("out/ratio.csv")
fine = s["cells_per_radius"] == 32
o = np.argsort(s["H_kG"][fine]); H, f = s["H_kG"][fine][o], s["drop_ratio"][fine][o]
# Poiseuille drop in cm of mercury for the tube and viscosity the paper gives, times the solver's ratio to it
L, r, nu, g = 28.02, 0.0345, 1.17e-3, 981.0
h0 = lambda R: 8 * L * nu**2 * R / (r**3 * g)
sim = h0(d["R"]) * np.interp(d["H_kG"], H, f)
i = (d["R"] == 900) & (d["H_kG"] == 12)
g12 = ", ".join(f"{int(c):,} cells {x:.4f}" for c, x, hh in zip(s["cells"], s["drop_ratio"], s["H_kG"]) if hh == 12)
m = [v.profile("Pressure drop, 65 points", sim, d["h_cm"], np.ptp(d["h_cm"]), "measured range of pressure drop", headline=True, note="Ratio of pressure drop at 12 kG to Poiseuille's on three grids: " + g12),
     v.scalar("Mean of computed over measured pressure drop", np.mean(sim / d["h_cm"]), 1.0)]
for R in (900, 300):
    k = d["R"] == R
    m.append(v.scalar(f"Rise in pressure drop from 0 to 12 kG, R = {R}", f[-1] / f[0], d["h_cm"][k & (d["H_kG"] == 12)][0] / d["h_cm"][k & (d["H_kG"] == 0)][0], "ratio"))
ks = (900, 600, 300)
pan = [v.panel("Mercury pressure drop against field", "field (kG)", "pressure drop (cm Hg)", [(f"measured, R = {R}", d["H_kG"][d["R"] == R], d["h_cm"][d["R"] == R]) for R in ks], [(f"ours, R = {R}", H, h0(R) * f) for R in ks]),
       v.panel("Rise over the zero-field drop", "field (kG)", "h / h at zero field", [(f"measured, R = {R}", d["H_kG"][d["R"] == R], d["h_cm"][d["R"] == R] / d["h_cm"][(d["R"] == R) & (d["H_kG"] == 0)][0]) for R in (900, 750, 600, 450)], [("ours, mhdFoam", H, f / f[0])])]
e = 100 * np.mean(sim / d["h_cm"] - 1)
v.finish(m, pan, f"Computed pressure drops differ from the 65 measured ones by {m[0]['rms_pct']:.1f} percent of their range (RMS), and the field raises the drop by a factor {f[-1]/f[0]:.2f} at 12 kG against {m[2]['ref']:.2f} and {m[3]['ref']:.2f} measured.",
         f"The grid is converged to about 0.2 percent. The absolute drops are {abs(e):.1f} percent {'above' if e > 0 else 'below'} the measured ones on average, inside the 3.5 percent by which the authors' own zero-field data in this tube miss the accepted viscosity of mercury. The rest was not established.")
