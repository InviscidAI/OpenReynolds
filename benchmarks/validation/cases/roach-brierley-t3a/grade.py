import json, numpy as np, vkit as v
g, cf, b, r = v.load("out/grid.csv"), v.load("out/cf.csv"), v.load("out/bl.csv"), v.load("reference/bl.csv")
meta = json.load(open("out/meta.json")); T = json.load(open("case.json"))["slug"][-3:].upper()

def midpoint(x, c, after=0):
    """Rex where cf has risen half way from its first minimum to the maximum that follows it."""
    lo = [i for i in range(1, len(c) - 1) if x[i] > after and c[i + 1] > c[i]][0]
    hi = lo + int(np.argmax(c[lo:])); m = 0.5 * (c[lo] + c[hi])
    j = lo + int(np.argmax(c[lo:hi + 1] > m))
    return x[j - 1] + (m - c[j - 1]) / (c[j] - c[j - 1]) * (x[j] - x[j - 1])

def lomin(x, c, after):
    return [c[i] for i in range(1, len(c) - 1) if x[i] > after and c[i + 1] > c[i]][0]

ours, ref = g["Rex_mid"][-1], midpoint(r["Rex"], r["cf"])
pk = r["cf"][np.argmin(r["cf"][:8]):].max()
m = [v.scalar("Transition midpoint, Re_x", ours, ref, "", headline=True, note="Where cf has risen half way from its laminar minimum to its turbulent maximum, on both curves. The measured station before that point is at Re_x = {:,.0f} and the one after at {:,.0f}. Grids: ".format(r["Rex"][r["Rex"] < ref].max(), r["Rex"][r["Rex"] > ref].min())
              + ", ".join(f"{int(c):,} cells {x:,.0f}" for c, x in zip(g["cells"], g["Rex_mid"]))),
     v.scalar("Friction minimum before transition", lomin(cf["Rex"], cf["cf"], 1e4), lomin(r["Rex"], r["cf"], 0)),
     v.profile("Skin friction", v.at(r["Rex"], cf["Rex"], cf["cf"]), r["cf"], pk, "measured turbulent peak cf"),
     v.profile("Shape factor", b["H"], r["H"], np.ptp(r["H"]), "measured range of H"),
     v.profile("Momentum thickness Reynolds number", b["Retheta"], r["Retheta"], r["Retheta"].max(), "largest measured value"),
     v.profile("Free-stream turbulence intensity (an input)", b["Tu_pct"], r["Tu_pct"], r["Tu_pct"].max(), "largest measured value", note="The inlet k and omega were set so that the decay passes through these points.")]
s = cf["Rex"] > 5e3
pan = [v.panel("Skin friction", "Re_x", "cf", [(f"{T}, measured", r["Rex"], r["cf"])], [("ours, gamma-Re_theta SST", cf["Rex"][s], cf["cf"][s])], logx=True, logy=True),
       v.panel("Shape factor", "Re_x", "H", [("measured", r["Rex"], r["H"])], [("ours", b["Rex"], b["H"])]),
       v.panel("Momentum thickness", "Re_x", "Re_theta", [("measured", r["Rex"], r["Retheta"])], [("ours", b["Rex"], b["Retheta"])]),
       v.panel("Free-stream turbulence", "x, m", "Tu, %", [("measured", r["x_mm"] / 1e3, r["Tu_pct"])], [("ours", b["x_mm"] / 1e3, b["Tu_pct"])])]
e = m[0]["error_pct"]
v.finish(m, pan, f"Transition midpoint at Re_x = {ours:,.0f} against {ref:,.0f} in the measured friction ({e:+.1f} %), on {int(g['cells'][-1]):,} cells; friction along the plate within {m[2]['rms_pct']:.1f} % rms of its turbulent peak.",
         "The plate is a flat sheet with a sharp edge, without the experiment's 0.75 mm nose and slight incidence. The rest of the difference is the transition model's; not separated further.")
