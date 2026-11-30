import sys
from m2 import *
case, f = sys.argv[1], float(sys.argv[2])  # A: L/d = 1, B: L/d = 0.04
# Lengths in H = 12.5 mm (pipe radius 2, ring bore radius 1), velocities in Umax. x = 0 at the ring's downstream end.
Lr = {"A": 2.0, "B": 0.08}[case]
NU = 2.0 / 2.2e4  # Re = Umax d / nu, d = 2 H
R = table(f"reference/u_{case}.csv")
r, u = np.r_[0, R["r_R"][::-1], 1], np.r_[R["xm16"][-1], R["xm16"][::-1], 0]  # measured x/H = -16
UB = float(2 * np.trapezoid(u * r, r))
h, hx = 1.2e-3, 2.5e-3
X = [-Lr - 240, -Lr, 0, 144]
mx = nodes(Lr, hx, hx, 0.05, f, 0.12)
xs = [nodes(240, 2.0, hx, 2.0, f, 0.06), mx, nodes(144, hx, 1.0, 1.0, f, 0.035)]
rs = [nodes(1, 0.03, h, 0.03, f, 0.12), nodes(1, h, 3 * h, 0.04, f, 0.12)]
n = mesh(xs, rs, {(i, j) for i in range(3) for j in range(2)} - {(1, 1)}, lambda i, j: (X[i], float(j)),
         lambda i, j, s: {"W": "inlet" if i == 0 else None, "E": "outlet" if i == 2 else None}.get(s))
k = 1.5 * (0.05 * UB) ** 2; om = k**0.5 / (0.09**0.25 * 0.07 * 4)
fields(UB, k, om, "inlet")
fk.transport(NU); fk.turbulence("kOmegaSST"); steady(tol=1e-7, rU=0.8, rt=0.6); fk.control("simpleFoam", 8000)
fk.solve("simpleFoam", parallel=False)
st = {"A": (-16, -4, -.8, .04, .8, 2, 4, 6, 8, 10, 12, 16, 28), "B": (-16, -4, -2, -.8, .8, 2, 4, 6, 8, 10, 12, 16, 24, 32)}[case]
tag = lambda x: "x" + f"{x:g}".replace("-", "m").replace(".", "p")
lines = {tag(x): ((x - Lr if x < 0 else x, 1e-6, 0), (x - Lr if x < 0 else x, 2.0, 0)) for x in st}
P = fk.sample_lines("prof", lines, ["U"], n=1500, axis="y")
C = fk.sample_lines("axis", {"c": ((-Lr - 30, 1e-5, 0), (40, 1e-5, 0)), "w": ((.5, 1.992, 0), (30, 1.992, 0))}, ["U"], n=4000, axis="x")
um = C["c"][:, 1].max()
for x in st:
    fk.csv(f"out/u_{case}_{tag(x)}.csv", "r_R,u", [P[tag(x)][:, 0] / 2, P[tag(x)][:, 1] / um])
fk.csv(f"out/axis_{case}.csv", "x_H,u", [C["c"][::4, 0], C["c"][::4, 1] / um])
w = C["w"]; i = [i for i in range(len(w) - 1) if w[i, 0] > 3 and w[i, 1] < 0 <= w[i + 1, 1]][0]
xr = w[i, 0] - w[i, 1] * (w[i + 1, 0] - w[i, 0]) / (w[i + 1, 1] - w[i, 1])  # at r/R = 0.996, where the experiment's outermost row is
fk.csv(f"out/grid_{case}.csv", "cells,xr_H,umax_over_assumed", [[n], [xr], [um]])
finish(n, case=case, Ubulk=UB, umax_over_assumed=float(um), xr=float(xr))
Path("out/meta.json").rename(f"out/meta_{case}.json") if case == "B" else None
