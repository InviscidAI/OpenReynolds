import numpy as np, vkit as v
NAME, MAIN = "Selig & McGranahan 2004", 4.0
g, p = v.load("out/grid.csv"), v.load("out/polar.csv")
L, D = v.load("reference/lift.csv"), v.load("reference/drag.csv")
o = np.argsort(L["alpha"]); L = {k: a[o] for k, a in L.items()}
o = np.argsort(D["alpha"]); D = {k: a[o] for k, a in D.items()}
A = p["alpha"]
clr, cdr = v.at(A, L["alpha"], L["cl"]), v.at(A, D["alpha"], D["cd"])
i = int(np.argmin(abs(A - MAIN)))
m = [v.scalar(f"Drag coefficient, {MAIN:g} degrees", p["cd"][i], cdr[i], headline=True,
              note="Measured value interpolated linearly between the neighbouring angles. Three grids: " + ", ".join(f"{int(c):,} cells {d:.5f}" for c, d in zip(g["cells"], g["cd"]))),
     v.scalar(f"Lift coefficient, {MAIN:g} degrees", p["cl"][i], clr[i], note="Measured value interpolated linearly between the neighbouring angles."),
     v.profile("Lift coefficient, all angles run", p["cl"], clr, np.nanmax(L["cl"]), "measured maximum lift coefficient"),
     v.profile("Drag coefficient, all angles run", p["cd"], cdr, cdr[i], f"measured drag at {MAIN:g} degrees")]
pan = [v.panel("Lift", "alpha, deg", "cl", [(NAME, L["alpha"], L["cl"])], [("ours, SST-LM", A, p["cl"])]),
       v.panel("Drag", "alpha, deg", "cd", [(NAME, D["alpha"], D["cd"])], [("ours, SST-LM", A, p["cd"])]),
       v.panel("Drag polar", "cd", "cl", [(NAME, D["cd"], D["cl"])], [("ours, SST-LM", p["cd"], p["cl"])])]
if "cm" in L:
    m.append(v.profile("Pitching moment, all angles run", p["cm"], v.at(A, L["alpha"], L["cm"]), abs(v.at(MAIN, L["alpha"], L["cm"])), f"measured moment at {MAIN:g} degrees"))
    pan.append(v.panel("Moment about quarter chord", "alpha, deg", "cm", [(NAME, L["alpha"], L["cm"])], [("ours, SST-LM", A, p["cm"])]))
v.finish(m, pan, f"Drag at {MAIN:g} degrees is {p['cd'][i]:.4f} against a measured {cdr[i]:.4f}, and lift {p['cl'][i]:.3f} against {clr[i]:.3f}, on {int(g['cells'][-1]):,} cells.",
         "Not established. The three grids span 4 percent in drag at 4 degrees. The drag ripples over a range of 13 percent from iteration to iteration there, and the mean of the last quarter is quoted. The built model departs from the design shape by the amount the report tabulates, and the tunnel turbulence is known only to lie below about 0.1 percent.")
