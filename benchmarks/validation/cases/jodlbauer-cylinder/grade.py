import numpy as np, vkit as v
g = v.load("out/grid.csv")
A = (0, 30, 60, 90, 120, 150)
S = {a: v.load(f"out/p_{a}.csv") for a in A}
T = {a: v.load(f"reference/t_{a}.csv") for a in A}
U = {a: v.load(f"reference/u_{a}.csv") for a in A[1:]}
sT = {a: v.at(T[a]["eta"], S[a]["eta"], S[a]["theta"]) for a in A}
sU = {a: v.at(U[a]["eta"], S[a]["eta"], S[a]["P"]) for a in U}
cat = lambda d: np.concatenate(list(d.values()))
m = [v.profile("Temperature, six azimuths", cat(sT), cat({a: T[a]["theta"] for a in A}), 1.0, "wall minus room temperature", headline=True,
               note="Three grids, theta at eta = 1, 90 degrees: " + ", ".join(f"{int(c):,} cells {x:.4f}" for c, x in zip(g["cells"], g["theta1_90"]))),
     v.profile("Velocity, five azimuths", cat(sU), cat({a: U[a]["P"] for a in U}), 0.276, "Hermann's peak, 0.276")]
for a in U:
    m.append(v.scalar(f"Peak velocity, {a} degrees", S[a]["P"].max(), U[a]["P"].max(), "(Hermann's units)", note="against the highest measured point"))
pan = []
for a in A:
    ok = S[a]["eta"] < 5
    e = [("Jodlbauer, theta", T[a]["eta"], T[a]["theta"])] + ([("velocity x 2", U[a]["eta"], 2 * U[a]["P"])] if a else [])
    s = [("ours, theta", S[a]["eta"][ok], S[a]["theta"][ok])] + ([("ours, velocity x 2", S[a]["eta"][ok], 2 * S[a]["P"][ok])] if a else [])
    pan.append(v.panel(f"Azimuth {a} degrees", "eta", "theta, 2 P", e, s))
v.finish(m, pan, f"Temperature within {m[0]['rms_pct']:.1f} percent RMS of the wall to room difference over six azimuths; velocity within {m[1]['rms_pct']:.1f} percent of its peak over five.",
         "The report itself finds irregular velocities far from the wall at 60 and 90 degrees and records a possible disturbance of the field by the thermocouple. The grid study bounds the discretisation part; the rest is not established.")
