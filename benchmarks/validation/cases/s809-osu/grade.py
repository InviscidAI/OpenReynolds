import numpy as np, vkit as v
g, p = v.load("out/grid.csv"), v.load("out/polar.csv")
r = v.load("reference/polar.csv"); A = p["alpha"]; NAME = "Reuss Ramsay et al. 1995"
j = np.array([int(np.where(r["alpha"] == a)[0][0]) for a in np.round(A, 1)])
cl, cd, cm = r["cl"][j], r["cdw"][j], r["cm"][j]
i = int(np.argmin(abs(A - 4.1)))
m = [v.scalar("Drag coefficient, 4.1 degrees", p["cd"][i], cd[i], headline=True, note="Measured by wake survey. Three grids: " + ", ".join(f"{int(c):,} cells {d:.5f}" for c, d in zip(g["cells"], g["cd"]))),
     v.scalar("Lift coefficient, 4.1 degrees", p["cl"][i], cl[i]),
     v.profile("Lift coefficient, seven angles", p["cl"], cl, 1.03, "measured maximum lift coefficient"),
     v.profile("Drag coefficient, seven angles", p["cd"], cd, cd[i], "measured drag at 4.1 degrees"),
     v.profile("Pitching moment, seven angles", p["cm"], cm, abs(cm[i]), "measured moment at 4.1 degrees")]
pan = [v.panel("Lift", "alpha, deg", "cl", [(NAME, r["alpha"], r["cl"])], [("ours, SST-LM", A, p["cl"])]),
       v.panel("Drag, wake survey", "alpha, deg", "cd", [(NAME, r["alpha"], r["cdw"])], [("ours, SST-LM", A, p["cd"])]),
       v.panel("Moment about quarter chord", "alpha, deg", "cm", [(NAME, r["alpha"], r["cm"])], [("ours, SST-LM", A, p["cm"])])]
v.finish(m, pan, f"Drag at 4.1 degrees is {p['cd'][i]:.4f} against a measured {cd[i]:.4f}, and lift {p['cl'][i]:.3f} against {cl[i]:.2f}, on {int(g['cells'][-1]):,} cells.",
         "Not established beyond the grid study. The tested model had a thickened trailing edge and the report states no tunnel turbulence, so the transition onset is not pinned by the experiment.")
