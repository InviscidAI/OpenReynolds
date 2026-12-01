import numpy as np, vkit as v
r, s = v.load("reference/table.csv"), v.load("out/u.csv")
f = s["grid"] == 18
u = s["u_ms"][f]
assert list(s["case"][f]) == list(r["case"])
m = [v.profile("Maximum settling speed, four oils", u * 1e3, r["u_max_ms"] * 1e3, np.mean(r["u_max_ms"]) * 1e3, "mean measured speed, mm/s", headline=True)]
for i in range(4):
    g = ", ".join(f"{int(c):,} cells {1e3*x:.2f}" for c, x, k in zip(s["cells"], s["u_ms"], s["case"]) if k == i + 1)
    m.append(v.scalar(f"Maximum settling speed, E{i+1} (Re {r['Re'][i]:g})", 1e3 * u[i], 1e3 * r["u_max_ms"][i], "mm/s", note="Three grids: " + g))
pan = [v.panel("Sphere settling in a box", "Re on the unbounded speed", "maximum settling speed (mm/s)", [("ten Cate et al. 2002", r["Re"], r["u_max_ms"] * 1e3)], [("ours, steady balance", r["Re"], u * 1e3)], logx=True),
       v.panel("Speed over the unbounded value", "Re on the unbounded speed", "u max / u unbounded", [("ten Cate et al. 2002", r["Re"], r["ratio"])], [("ours", r["Re"], u / r["u_inf_ms"])], logx=True, note="The unbounded speeds are table I's, rounded to two or three figures.")]
e = 100 * (u / r["u_max_ms"] - 1)
v.finish(m, pan, f"Maximum settling speeds in the three thinner oils come within {max(abs(e[1:])):.1f} percent of the measured ones; in the thickest oil the computed speed is {abs(e[0]):.1f} percent low.",
         "The three grids agree to 0.1 percent. The comparison assumes the sphere reaches a steady speed at mid height. Of the 4 percent at Re 1.5, up to 1.3 percent is the rounding of the 0.038 m/s the paper normalises by; the rest was not established.")
