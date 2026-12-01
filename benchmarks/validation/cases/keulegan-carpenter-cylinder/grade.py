import json, numpy as np, vkit as v
e, o, g = v.load("reference/table3.csv"), v.load("out/coeffs.csv"), v.load("out/grid.csv")
meta = json.load(open("out/meta.json"))
idx = [int(np.where(e["run"] == r)[0][0]) for r in o["run"]]
eCd, eCm, KC = e["Cd"][idx], e["Cm"][idx], o["KC"]
cyc = max(r["Cd_cycle_std"] for r in meta["runs"].values())
m = [v.profile("Drag coefficient, 11 runs", o["Cd"], eCd, float(eCd.mean()), "mean measured value", headline=True,
               note="Three grids at Um T/D = 6.7: " + ", ".join(f"{int(c):,} cells {x:.3f}" for c, x in zip(g["cells"], g["Cd"])) + f". Cycle to cycle the drag coefficient varies by up to {cyc:.2f}."),
     v.profile("Inertia coefficient, 11 runs", o["Cm"], eCm, float(eCm.mean()), "mean measured value",
               note="Three grids at Um T/D = 6.7: " + ", ".join(f"{int(c):,} cells {x:.3f}" for c, x in zip(g["cells"], g["Cm"])))]
for kc in (2.7, 5.7, 9.9, 14.5, 35.6):
    i = int(np.argmin(np.abs(KC - kc)))
    m.append(v.scalar(f"Drag coefficient, Um T/D = {kc}", o["Cd"][i], eCd[i]))
    m.append(v.scalar(f"Inertia coefficient, Um T/D = {kc}", o["Cm"][i], eCm[i]))
pan = [v.panel("Drag coefficient", "Um T / D", "Cd", [("Keulegan and Carpenter 1958", e["KC"], e["Cd"])], [("ours, SST", KC, o["Cd"])], logx=True),
       v.panel("Inertia coefficient", "Um T / D", "Cm", [("Keulegan and Carpenter 1958", e["KC"], e["Cm"])], [("ours, SST", KC, o["Cm"])], logx=True)]
v.finish(m, pan, f"Drag coefficient within {m[0]['rms_pct']:.0f}% and inertia coefficient within {m[1]['rms_pct']:.0f}% of the measured values over 11 runs (RMS).",
         "The solve is two-dimensional with a turbulence model in open water; the experiment's vortices are three-dimensional and its cylinder sits under a free surface. Runs with the same period parameter but other diameters differ in the experiment itself, as the plotted points show. Not established further.")
