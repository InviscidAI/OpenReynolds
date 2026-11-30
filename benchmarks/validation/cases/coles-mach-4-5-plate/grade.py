import numpy as np, vkit as v
R = "reference/"; g, w = v.load("out/grid.csv"), v.load("out/wall.csv")
S = {n: v.load(R + f) for n, f in (("fence trip", "fence_trip.csv"), ("air jet trip", "air_jet_trip.csv"), ("sand trip", "sand_trip.csv"))}
x = np.concatenate([s["Rex"] for s in S.values()]); y = np.concatenate([s["cf"] for s in S.values()]); q = x > 4e6
f = lambda x: v.at(x, w["Rex"], w["cf"])
m = [v.profile("Local skin friction, all trips, Re_x above 4 million", f(x[q]), y[q], y[q].mean(), "mean measured cf there", headline=True,
     note="cf at Re_x = 8 million on three grids: " + ", ".join(f"{int(n):,} cells {c*1e3:.4f}e-3" for n, c in zip(g["cells"], g["cf_8e6"])))]
for n, s in S.items():
    i = np.argmax(s["Rex"]); m.append(v.scalar(f"cf at the highest Re_x, {n}", f(s["Rex"][i]), s["cf"][i], note=f"Re_x = {s['Rex'][i]:.3g}"))
pan = [v.panel("Skin friction, Mach 4.512, adiabatic", "Re_x", "cf", [(n, s["Rex"], s["cf"]) for n, s in S.items()], [("ours, SST", w["Rex"][w["Rex"] > 2e5], w["cf"][w["Rex"] > 2e5])], note="The measured points below about 3 million are transitional.")]
b = f(x[q]) / y[q] - 1
v.finish(m, pan, f"Skin friction within {m[0]['rms_pct']:.1f}% rms of Coles' three tripped series above Re_x = 4 million (mean difference {100*b.mean():+.1f}%).",
         f"The three trips differ among themselves by up to 8% at the same Re_x, because each moves the start of the turbulent layer; ours is turbulent from near the leading edge. Viscosity is Sutherland's law carried down to 60 K.")
