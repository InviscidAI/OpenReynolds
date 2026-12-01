import numpy as np, vkit as v
r, L, T = v.load("reference/disk.csv"), v.load("out/lam.csv"), v.load("out/tur.csv")
gl, gt = v.load("out/grid_lam.csv"), v.load("out/grid_tur.csv")
R, C = r["logR"], 10 ** r["logCM"]
lc = lambda x: 10 ** v.at(x, L["logR"], np.log10(L["cm"]))
tc = lambda x: 10 ** v.at(x, T["logR"], np.log10(T["cm"]))
turb = (r["set"] == 2) & (R > 5.85)
lam1, lam2, trip = r["set"] == 1, (r["set"] == 2) & (R < 5.49), r["set"] == 3
gn = lambda g: "Three grids: " + ", ".join(f"{int(c):,} cells {x:.5f}" for c, x in zip(g["cells"], g["cm"]))
m = [v.profile("Torque coefficient, turbulent, Re above 700,000", tc(R[turb]), C[turb], C[turb].mean(), "mean measured value", headline=True, note=gn(gt) + " at Re 1 million"),
     v.profile("Torque coefficient, laminar, small disks, Re 4,000 to 11,000", lc(R[lam1]), C[lam1], C[lam1].mean(), "mean measured value", note=gn(gl) + " at Re 11,200"),
     v.profile("Torque coefficient, laminar, 24-inch disk, Re 119,000 to 300,000", lc(R[lam2]), C[lam2], C[lam2].mean(), "mean measured value", note=f"The measured points scatter upward from the laminar line by up to {100 * float(np.max(C[lam2] / lc(R[lam2]) - 1)):.0f}%."),
     v.profile("Torque coefficient, tripped disk, Re 314,000 to 578,000", tc(R[trip]), C[trip], C[trip].mean(), "mean measured value", note="Tripped by an air jet in the experiment; solved turbulent."),
     v.scalar("Torque coefficient at Re 1 million", float(tc(5.999)), 10 ** -2.033)]
s = r["set"]
pan = [v.panel("Torque of a disk in still air", "Re = omega a^2 / nu", "C_M, both faces",
               [("small disks", 10 ** R[s == 1], C[s == 1]), ("24-in disk", 10 ** R[s == 2], C[s == 2]), ("24-in disk, tripped", 10 ** R[s == 3], C[s == 3])],
               [("ours, laminar", 10 ** L["logR"], L["cm"]), ("ours, SST", 10 ** T["logR"], T["cm"])], logx=True, logy=True)]
k = R > 5.48
pan.append(v.panel("Turbulent range", "Re = omega a^2 / nu", "C_M, both faces", [("24-in disk", 10 ** R[k & (s == 2)], C[k & (s == 2)]), ("24-in disk, tripped", 10 ** R[k & (s == 3)], C[k & (s == 3)])], [("ours, SST", 10 ** T["logR"], T["cm"])], logx=True))
sg = m[4]
v.finish(m, pan, f"Turbulent torque within {m[0]['rms_pct']:.1f}% of the measured points above Re 700,000 (RMS), and laminar torque within {m[1]['rms_pct']:.1f}% for the small disks. At Re 1 million the coefficient is {sg['ours']:.5f} against {sg['ref']:.5f}.",
         "The natural transition between Re 310,000 and 700,000 is not modelled, so the two branches bracket the rising part of the data. The laminar points of the 24-inch disk scatter above the line in the experiment itself, and the disks' own thickness and drive are not in the model. What is left in the turbulent range is not established.")
