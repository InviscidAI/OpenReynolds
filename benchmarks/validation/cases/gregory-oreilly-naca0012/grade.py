import numpy as np, vkit as v
F = v.load("out/forces.csv")
m, pan = [], []
for a in (10, 0, 15):
    r, s = v.load(f"reference/cp_a{a}.csv"), v.load(f"out/surface_a{a}.csv")
    up = s["upper"] > .5
    x, cp = s["x_c"][up], s["cp"][up]
    m.append(v.profile(f"Upper-surface pressure, {a} degrees", v.at(r["x_c"], x, cp), r["cp"], np.ptp(r["cp"]), "measured range of Cp", headline=a == 10,
                       note="Points at x/c = 0 and beyond our last face centre are not extrapolated to."))
    pan.append(v.panel(f"{a} degrees", "x/c", "Cp", [("Gregory and O'Reilly 1970", r["x_c"], r["cp"])], [("ours, SST", x, cp)]))
    if a:
        k = F["alpha"] == a
        m.append(v.scalar(f"Suction peak, {a} degrees", cp.min(), r["cp"].min(), "Cp", note="Lowest value on each side; the measured one is the lowest orifice, digitised. CL on the grids: " + ", ".join(f"{int(c):,} cells {q:.4f}" for c, q in zip(F["cells"][k], F["cl"][k]))))
v.finish(m, sorted(pan, key=lambda p: int(p["title"].split()[0])), f"Upper-surface pressure at 10 degrees within {m[0]['rms_pct']:.1f}% of its measured range, on {int(F['cells'].max()):,} cells.",
         "Not established beyond the source's own statement that the points were digitised from a photocopy and are approximate; near the leading edge the measured points rise so steeply that a small error in x moves Cp a lot.")
