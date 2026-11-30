import numpy as np, vkit as v
g, ex = v.load("out/grid.csv"), v.load("out/exit.csv")
S, R, pan = [], [], []; m = []
for r in (5, 10, 15, 20, 25, 30):
    o, q = v.load(f"out/u_{r}.csv"), v.load(f"reference/u_{r}.csv")
    S += list(v.at(q["y_D"], o["y_D"], o["u"])); R += list(q["u"])
    pan.append(v.panel(f"r/D = {r/10:g}", "U/Ub", "y/D", [("Cooper et al.", q["u"], q["y_D"])], [("ours, SST", o["u"][o["y_D"] < .4], o["y_D"][o["y_D"] < .4])]))
    if r in (10, 20, 30):
        w = o["y_D"] < 0.4
        m.append(v.scalar(f"Peak wall-jet velocity, r/D = {r/10:g}", o["u"][w].max(), q["u"].max(), "bulk velocity", unc=0.02 * q["u"].max(), note="Stated accuracy 2 %."))
m.insert(0, v.profile("Mean velocity profiles, r/D = 0.5 to 3", S, R, 1.0, "bulk velocity", headline=True, note="Grids: " + ", ".join(f"{int(c):,} cells {100*b:.2f} % rms" for c, b in zip(g["cells"], g["rms_u"]))))
v.finish(m, pan, f"Mean velocity within {m[0]['rms_pct']:.1f} % rms of the bulk velocity over six stations, and the peak at r/D = 1 is {m[1]['ours']:.3f} against a measured {m[1]['ref']:.3f} ({m[1]['error_pct']:+.1f} %).",
         "The pipe's wall thickness is not given and was taken as 0.05 D. A single hot wire reads the speed including the turbulence where the flow is slow, which the outer edge of the profiles contains. The grids bound the discretisation part. Not separated further.")
