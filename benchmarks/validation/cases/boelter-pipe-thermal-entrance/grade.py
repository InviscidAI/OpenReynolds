import numpy as np, vkit as v
g = v.load("out/grid.csv")
m, pan = [], []
for u in (48800, 36400, 27200):
    r, s, l = v.load(f"reference/fc_{u}.csv"), v.load(f"out/fc_{u}_g3.csv"), v.load(f"out/local_{u}_g3.csv")
    sim = v.at(r["x_D"], s["x_D"], s["fc"])
    m.append(v.profile(f"Local conductance, Re {u:,}, 17 sections", sim, r["fc"], np.mean(r["fc"]), "mean measured conductance", headline=(u == 48800),
             note="Three grids, conductance at x/D = 14.2: " + ", ".join(f"{int(c):,} cells {x:.3f}" for c, x in zip(g["cells"], g["fc_xD14"])) + " Btu/(hr ft2 F)" if u == 48800 else ""))
    far = r["x_D"] > 9
    m.append(v.scalar(f"Conductance downstream (x/D 9.7 to 14.2), Re {u:,}", np.mean(sim[far]), np.mean(r["fc"][far]), "Btu/(hr ft2 F)", unc=0.05 * np.mean(r["fc"][far])))
    ok = (l["x_D"] > .05) & (l["x_D"] < 15)
    pan.append(v.panel(f"Re {u:,}", "x/D", "conductance, Btu/(hr ft2 F)", [("Boelter, Young & Iversen 1948", r["x_D"], r["fc"], 0.05 * r["fc"])], [("ours, local", l["x_D"][ok], l["fc"][ok]), ("ours, section average", s["x_D"][:17], s["fc"][:17])]))
v.finish(m, pan, f"Downstream heat-transfer coefficient {m[1]['error_pct']:+.1f}, {m[3]['error_pct']:+.1f} and {m[5]['error_pct']:+.1f} percent from the measurement at Re 48,800, 36,400 and 27,200, where the report estimates 5 percent error; {m[0]['rms_pct']:.1f} percent RMS over all sections at the highest rate.",
         f"The two finest grids differ by {100*abs(g['fc_xD14'][2]/g['fc_xD14'][1]-1):.1f} percent downstream, the finer one higher. Sections the report attributes to condensate leakage are included and carry part of the RMS. The entering air temperature is inferred and the shape of the calming tube's lip is not given; their effect was not separated.")
