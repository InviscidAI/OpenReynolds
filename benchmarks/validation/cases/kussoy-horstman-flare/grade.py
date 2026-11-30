import json, numpy as np, vkit as v
R = "reference/"; g, w, rp, rq, pr = v.load("out/grid.csv"), v.load("out/wall.csv"), v.load(R + "pw.csv"), v.load(R + "qw.csv"), v.load(R + "prof.csv")
m0 = json.load(open("out/meta.json"))["freestream"]; s = v.load("out/prof.csv")
s["y_cm"] = (s["y_cm"] + 10.15) / np.cos(np.radians(1)) - 10.15  # the sampled line is the mid-plane of a 1 degree half-angle wedge
TT = s["T"] + 0.5 * s["u"]**2 / 1004.675; TTi = m0["T"] + 0.5 * m0["U"]**2 / 1004.675
gr = lambda k, f="{:.2f}": "Three grids: " + ", ".join(f"{int(n):,} cells " + f.format(x) for n, x in zip(g["cells"], g[k]))
m = [v.profile("Wall pressure over its upstream level", v.at(rp["S_cm"], w["S_cm"], w["p"]), rp["p"], rp["p"].max(), "largest measured value", headline=True),
     v.scalar("Wall pressure ratio on the flare, S = 10.1 cm", v.at(10.1, w["S_cm"], w["p"]), v.at(10.1, rp["S_cm"], rp["p"]), note=gr("p_S10")),
     v.profile("Wall heat transfer over its upstream level", v.at(rq["S_cm"], w["S_cm"], w["q"]), rq["q"], rq["q"].max(), "largest measured value"),
     v.scalar("Heat transfer ratio on the flare, S = 10.1 cm", v.at(10.1, w["S_cm"], w["q"]), v.at(10.1, rq["S_cm"], rq["q"]), note=gr("q_S10")),
     v.scalar("Largest heat transfer ratio", w["q"].max(), rq["q"].max()),
     v.profile("Velocity profile 6 cm upstream", v.at(pr["y_cm"], s["y_cm"], s["u"] / m0["U"]), pr["u"], 1.0, "free-stream speed"),
     v.profile("Total temperature profile 6 cm upstream", v.at(pr["y_cm"], s["y_cm"], TT / TTi), pr["Tt"], 1.0, "free-stream total temperature")]
q = s["y_cm"] < 3
pan = [v.panel("Wall pressure", "S (cm)", "p / p upstream", [("Kussoy & Horstman 1989", rp["S_cm"], rp["p"])], [("ours, SST", w["S_cm"], w["p"])]),
       v.panel("Wall heat transfer", "S (cm)", "q / q upstream", [("Kussoy & Horstman 1989", rq["S_cm"], rq["q"])], [("ours, SST", w["S_cm"], w["q"])]),
       v.panel("Velocity, 6 cm upstream", "u/Uinf", "y (cm)", [("experiment", pr["u"], pr["y_cm"])], [("ours, SST", s["u"][q] / m0["U"], s["y_cm"][q])]),
       v.panel("Total temperature, 6 cm upstream", "Tt/Tt inf", "y (cm)", [("experiment", pr["Tt"], pr["y_cm"])], [("ours, SST", (TT / TTi)[q], s["y_cm"][q])])]
v.finish(m, pan, f"Wall pressure through the corner within {m[0]['rms_pct']:.1f}% rms of its measured peak, and {m[1]['error_pct']:+.1f}% on the flare at S = 10.1 cm.",
         "Heat transfer behind a shock is where eddy-viscosity models with a constant turbulent Prandtl number are known to be weakest; nothing here separates that from the rest.")
