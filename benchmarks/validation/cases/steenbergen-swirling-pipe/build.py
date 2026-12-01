import sys
from m2 import *
f = float(sys.argv[1])
# Pipe diameter = 1, bulk velocity = 1. x/D counts from the experiment's reference plane; the inlet is its first station, 4.4.
NU, X0, L = 1 / 5.0e4, 4.4, 105.0
xs = [nodes(L, 0.04, 1.0, 0.5, f, 0.02)]
rs = [nodes(0.5, 0.010, 3e-4, 0.010, f, 0.10)]
n = mesh(xs, rs, {(0, 0)}, lambda i, j: (X0 + L * i, 0.5 * j), lambda i, j, s: {"W": "inlet", "E": "outlet"}.get(s))

I = table("reference/mean_4.4.csv"); K = table("reference/stress_4.4.csv")
r = 0.5 * np.array(I["r_R"]); y1 = 0.5 - r[-1]  # r ascending from the axis
q1 = np.hypot(I["U"][-1], I["W"][-1])
reich = lambda yp: np.log(1 + 0.41 * yp) / 0.41 + 7.8 * (1 - np.exp(-yp / 11) - yp / 11 * np.exp(-yp / 3))
from scipy.optimize import brentq
ut = brentq(lambda t: t * reich(y1 * t / NU) - q1, 1e-3, 0.5)  # wall friction from the outermost measured point and Reichardt's law
C = centres("inlet"); y = 0.5 - C[:, 1]
g = np.where(y < y1, ut * reich(y * ut / NU) / q1, 1.0)
u, w = (g * np.interp(0.5 - y, r, I[c]) for c in ("U", "W"))
u /= 2 * np.sum(u * C[:, 1] * np.gradient(np.sort(C[:, 1]))[np.argsort(np.argsort(C[:, 1]))]) / 0.25  # bulk exactly 1
ks = 0.5 * (K["uu"] + K["vv"] + K["ww"]); rk = 0.5 * K["r_R"]
yk = 30 * NU / ut
k = np.interp(0.5 - y, np.r_[rk, 0.5 - yk] if 0.5 - yk > rk[-1] else rk, np.r_[ks, ut**2 / 0.3] if 0.5 - yk > rk[-1] else ks) * np.minimum(1, y / yk) ** 2
R_ = C[:, 1] / 0.5; lm = np.minimum(0.41 * y, 0.5 * (0.14 - 0.08 * R_**2 - 0.06 * R_**4))  # Nikuradse's mixing length
om = np.maximum(np.sqrt(k) / (0.09**0.25 * lm), 6 * NU / (0.075 * y**2))
fields(1.0, 0.003, 1.0, "inlet", uin=vec(np.c_[u, 0 * u, w]), kin=scal(k), oin=scal(om))
fk.transport(NU); fk.turbulence("kOmegaSST"); fk.steady(tol=1e-8, rU=0.8, rt=0.7); fk.control("simpleFoam", 8000)
fk.solve("simpleFoam", parallel=False)
st = (4.4, 7.6, 9.6, 14.5, 28.1, 55.2, 96.0)
tag = lambda x: f"x{x:g}".replace(".", "p")
P = fk.sample_lines("prof", {tag(x): ((x + (1e-3 if x == X0 else 0), 1e-6, 0), (x + (1e-3 if x == X0 else 0), 0.5, 0)) for x in st}, ["U"], n=1500, axis="y", interp="cell")
P = {k: uncell(a, wall=0.5) for k, a in P.items()}
X = np.linspace(X0 + 0.01, 100, 60)
Q = fk.sample_lines("swirl", {f"s{i}": ((x, 1e-6, 0), (x, 0.5, 0)) for i, x in enumerate(X)}, ["U"], n=600, axis="y", interp="cell")
Q = {k: uncell(a, wall=0.5) for k, a in Q.items()}
sw = [2 * np.trapezoid(a[:, 1] * a[:, 3] * (2 * a[:, 0]) ** 2, 2 * a[:, 0]) for a in (Q[f"s{i}"] for i in range(len(X)))]
fk.csv("out/swirl.csv", "x_D,S", [X, sw])
for x in st:
    a = P[tag(x)]; fk.csv(f"out/mean_{x:g}.csv", "r_R,U,W", [2 * a[:, 0], a[:, 1], a[:, 3]])
S = [float(np.interp(x, X, sw)) for x in st]
fk.csv("out/grid.csv", "cells,decay", [[n], [-np.polyfit(st, np.log(S), 1)[0]]])
finish(n, utau_inlet=float(ut))
