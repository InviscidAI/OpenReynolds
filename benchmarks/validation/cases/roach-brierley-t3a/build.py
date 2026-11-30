import sys
from m2 import *
f = float(sys.argv[1])
NU = 1.495e-5  # x UO / REX of the reference table
R = table("reference/bl.csv")
U = float(np.mean(R["U0"]))
XI = -0.10  # inlet, m; the plate starts at x = 0

# Free-stream turbulence: the inlet k and omega that make k-omega's own decay pass through the
# measured free-stream intensities (least squares on log Tu), nothing else.
from scipy.optimize import least_squares
bp, b2 = 0.09, 0.0828
def decay(p, x):
    k0, w0 = np.exp(p); t = (x - XI) / U
    return k0 * (1 + b2 * w0 * t) ** (-bp / b2)
res = least_squares(lambda p: 0.5 * np.log(decay(p, R["x_mm"] / 1e3) / (1.5 * (R["Tu_pct"] / 100 * R["U0"]) ** 2)), np.log([1.5 * (0.04 * U) ** 2, 100.0]))
k, om = map(float, np.exp(res.x))
tu = float(R["Tu_pct"][0])
ret = 331.5 * (tu - 0.5658) ** -0.671  # Langtry-Menter correlation, at the first station's Tu

L, HT = 1.75, 0.30
xs = [nodes(-XI, 8e-3, 4e-4, 8e-3, f), nodes(L, 4e-4, 8e-3, 8e-3, f, g=0.03)]
ys = [nodes(HT, 1.6e-5, 0.012, 0.012, f, g=0.09)]
X = [XI, 0, L]
n = mesh(xs, ys, {(0, 0), (1, 0)}, lambda i, j: (X[i], HT * j),
         lambda i, j, s: {"W": "inlet", "E": "outlet", "N": "symtop"}.get(s) or (("symup", "walls")[i]), axi=False)
sy = {"*": "type symmetryPlane;"}
fields(U, k, om, "inlet", axi=False, extra={"symtop": sy, "symup": sy})
for nm, v in (("gammaInt", 1.0), ("ReThetat", ret)):
    z = "type zeroGradient;"
    fk.field(f"0/{nm}", "[0 0 0 0 0 0 0]", f"uniform {v:g}", {"walls": z, "inlet": f"type fixedValue; value uniform {v:g};", "outlet": z,
             '"sym.*"': "type symmetryPlane;", "sides": "type empty;"})
fk.transport(NU); fk.turbulence("kOmegaSSTLM"); fk.steady(tol=1e-8, rU=0.8, rt=0.7); fk.control("simpleFoam", 12000)
fk.solve("simpleFoam", parallel=False)
s = fk.wall_shear("walls", "simpleFoam")
lines = {f"p{int(x)}": ((x / 1e3, 0, 0), (x / 1e3, 0.1, 0)) for x in R["x_mm"]}
edge = {"edge": ((1e-3, 0.1, 0), (L - 1e-3, 0.1, 0))}
P = fk.sample_lines("profU", lines, ["U"], n=4000, axis="y")
eU = fk.sample_lines("edgeU", edge, ["U"], n=2000, axis="x")["edge"]
ek = fk.sample_lines("edgek", edge, ["k"], n=2000, axis="x")["edge"]
Ue = lambda x: np.interp(x, eU[:, 0], eU[:, 1])
ue = Ue(s[:, 0])
cf = -s[:, 3] / (0.5 * ue**2); rex = s[:, 0] * ue / NU
fk.csv("out/cf.csv", "x_m,Rex,cf", [s[:, 0], rex, cf])
rows = []
for x in R["x_mm"]:
    a = P[f"p{int(x)}"]; y, u = a[:, 0], a[:, 1]
    U0 = Ue(x / 1e3); r = np.clip(u / U0, 0, None)
    i = np.argmax(r > 0.995) + 1  # integrate to the edge of the layer only
    th = np.trapezoid((r * (1 - r))[:i], y[:i]); ds = np.trapezoid((1 - r)[:i], y[:i])
    rows.append((x, x / 1e3 * U0 / NU, ds / th, th * U0 / NU, 100 * np.sqrt(2 / 3 * np.interp(x / 1e3, ek[:, 0], ek[:, 1])) / U0))
fk.csv("out/bl.csv", "x_mm,Rex,H,Retheta,Tu_pct", list(zip(*rows)))
lo = [i for i in range(1, len(cf) - 1) if rex[i] > 1e4 and cf[i + 1] > cf[i]][0]  # the first minimum
hi = lo + np.argmax(cf[lo:]); mid = 0.5 * (cf[lo] + cf[hi]); j = lo + np.argmax(cf[lo:hi + 1] > mid)
rt = rex[j - 1] + (mid - cf[j - 1]) / (cf[j] - cf[j - 1]) * (rex[j] - rex[j - 1])
fk.csv("out/grid.csv", "cells,Rex_mid", [[n], [rt]])
finish(n, k_inlet=k, omega_inlet=om, Tu_inlet_pct=100 * float(np.sqrt(2 / 3 * k)) / U, nut_ratio_inlet=k / om / NU, U=U, ReThetat_inlet=ret, Rex_mid=float(rt))
