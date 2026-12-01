import numpy as np, vkit as v
g, t4 = v.load("out/grid.csv"), v.load("reference/table4.csv")
R = {"8290": "8290", "39800": "39800_g3", "101300": "101300"}
S = {k: v.load(f"out/nu_{f}.csv") for k, f in R.items()}
def halves(s):
    th, n = s["angle_deg"], s["Nu"]
    return n[th < 90].mean(), n[th > 90].mean(), n.mean()
m, pan = [], []
for k in ("39800", "8290", "101300"):
    row = t4["Re"] == float(k)
    f, b, a = halves(S[k])
    m.append(v.scalar(f"Mean Nu, Re {int(k):,}", a, t4["Nu"][row][0], headline=(k == "39800"),
             note="Three grids: " + ", ".join(f"{int(c):,} cells {x:.1f}" for c, x in zip(g["cells"], g["Nu"])) if k == "39800" else ""))
    m.append(v.scalar(f"Front half Nu, Re {int(k):,}", f, t4["Nu_front"][row][0]))
    m.append(v.scalar(f"Back half Nu, Re {int(k):,}", b, t4["Nu_back"][row][0]))
r, s = v.load("reference/nu_39800.csv"), S["39800"]
# our curve averaged over the 14.3 degree heated strip, folded at both ends, as the instrument averages
th = np.r_[-s["angle_deg"][::-1], s["angle_deg"], 360 - s["angle_deg"][::-1]]; nn = np.r_[s["Nu"][::-1], s["Nu"], s["Nu"][::-1]]
strip = np.array([np.interp(np.linspace(a - 7.15, a + 7.15, 101), th, nn).mean() for a in r["angle_deg"]])
fr = r["angle_deg"] <= 70
m.append(v.profile("Local Nu, 0 to 70 degrees, Re 39,800", strip[fr], r["Nu"][fr], 195, "stagnation value"))
m.append(v.profile("Local Nu, 80 to 180 degrees, Re 39,800", strip[~fr], r["Nu"][~fr], 195, "stagnation value"))
c, o = v.load("reference/cp_39800.csv"), v.load("out/cp_39800_g3.csv")
m.append(v.profile("Pressure coefficient, Re 39,800", v.at(c["angle_deg"], np.r_[0, o["angle_deg"], 180], np.r_[o["Cp"][0], o["Cp"], o["Cp"][-1]]), c["Cp"], 1.0, "dynamic pressure"))
pan.append(v.panel("Local Nu, Re 39,800", "angle from the front, deg", "Nu", [("Schmidt & Wenner 1941", r["angle_deg"], r["Nu"])], [("ours", s["angle_deg"], s["Nu"]), ("ours, strip average", r["angle_deg"], strip)]))
pan.append(v.panel("Pressure, Re 39,800", "angle from the front, deg", "Cp", [("Schmidt & Wenner 1941", c["angle_deg"], c["Cp"])], [("ours", o["angle_deg"], o["Cp"])]))
x = sorted(S, key=int)
pan.append(v.panel("Mean Nu", "Re", "Nu", [("Table IV, mean", t4["Re"], t4["Nu"]), ("front half", t4["Re"], t4["Nu_front"])], [("ours, mean", [float(k) for k in x], [halves(S[k])[2] for k in x]), ("ours, front half", [float(k) for k in x], [halves(S[k])[0] for k in x])], logx=True, logy=True))
v.finish(m, pan, f"Mean Nusselt number {m[0]['error_pct']:+.1f} percent from the measurement at Re 39,800 ({m[1]['error_pct']:+.1f} on the front half, {m[2]['error_pct']:+.1f} on the back), {m[3]['error_pct']:+.1f} percent at 8,290 and {m[6]['error_pct']:+.1f} at 101,300.",
         "At the front stagnation point Nu and pressure follow the measurement; from 60 degrees the solved pressure falls far below it, as two-dimensional shedding does. The front half is a laminar boundary layer; the back half is a wake that a two-dimensional unsteady RANS solution does not resolve in the third direction. How much of the back half's error is that and how much the model was not established, nor what the nozzle stream of the tests, which is not modelled, contributes. The tests themselves give a mean of 141 on the 100 mm cylinder and 118 on the 250 mm one at nearly the same Reynolds number.")
