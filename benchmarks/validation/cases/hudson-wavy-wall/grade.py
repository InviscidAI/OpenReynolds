import numpy as np, vkit as v
g, w = v.load("out/grid.csv"), v.load("out/wall.csv"); yw = lambda x: 0.1 * np.cos(2 * np.pi * x + 0.144)
S = {"U": [[], []], "V": [[], []]}; pan = []; near = [[], []]
for i in range(10):
    o, r = v.load(f"out/u_{i}.csv"), v.load(f"reference/u_{i}.csv"); y = o["y_h"] - yw(i / 10)
    for c in "UV":
        S[c][0] += list(v.at(r["y_h"], y, o[c])); S[c][1] += list(r[c])
    if i in (0, 2, 3, 5, 7, 9):
        k = y < 1.1
        pan.append(v.panel(f"x/lambda = {i/10:g}", "U/Ub", "height above the wall / h", [("Hudson et al.", r["U"], r["y_h"])], [("ours, SST", o["U"][k], y[k])]))
m = [v.profile("Streamwise velocity, 10 stations over the wave", *S["U"], 1.0, "bulk velocity of the lower half", headline=True, note="Grids: " + ", ".join(f"{int(c):,} cells {100*b:.2f} % rms" for c, b in zip(g["cells"], g["rms_u"]))),
     v.profile("Vertical velocity, 10 stations over the wave", *S["V"], 1.0, "bulk velocity of the lower half"),
     v.scalar("Friction velocity of the wavy wall over the bulk velocity", g["utau_wave"][-1], 1.29 / 12, "", note="Ours: all the drag of the wavy wall, pressure and friction, from the force balance. Measured: 1.29 cm/s at 12 cm/s as the readme gives it. Grids: " + ", ".join(f"{b:.4f}" for b in g["utau_wave"]))]
v.finish(m, pan, f"Streamwise velocity within {m[0]['rms_pct']:.1f} % rms of the bulk velocity over ten stations of the wave; friction velocity of the wavy wall {m[2]['ours']:.4f} of the bulk velocity against a measured {m[2]['ref']:.4f} ({m[2]['error_pct']:+.1f} %).",
         f"The gap is not the grid: three grids agree to {100*(g['rms_u'][0]-g['rms_u'][-1]):.1f} points of it. The steady k-omega SST solution separates over x/lambda = {w['x_lambda'][w['cf'] < 0].min():.2f} to {w['x_lambda'][w['cf'] < 0].max():.2f} and its reversed layer in the trough is thicker than the measured one, which carries over to the next crest. Whether a scale-resolving run closes it was not tried.")
