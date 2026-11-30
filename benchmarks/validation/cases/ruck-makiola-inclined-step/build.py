import sys
from m2 import *
ang, f = int(sys.argv[1]), float(sys.argv[2])
# Step height H = inlet channel height h1 = 1, reference velocity Uo (maximum at x/H = -2) = 1. x = 0 at the upper edge.
NU = 1 / 64000.0
R = table(f"reference/u_{ang}.csv")
q = R["x_H"] == -2
UB = float(np.trapezoid(R["u"][q], R["y_H"][q]))  # bulk velocity of the measured profile, channel height 1
Lx = 1 / np.tan(np.radians(ang))
X, yl = [-100.0, 0.0, Lx, 45.0], [1.0, 1.0, 0.0, 0.0]
xs = [nodes(100, 1.0, 0.01, 1.0, f, 0.05), nodes(Lx, 0.01, 0.02, 0.04, f, 0.04), nodes(45 - Lx, 0.02, 0.5, 0.5, f, 0.018)]
rs = [nodes(1, 3e-4, 4e-4, 0.0115, f, 0.10)]
n = mesh(xs, rs, {(i, 0) for i in range(3)}, lambda i, j: (X[i], 2.0 if j else yl[i]),
         lambda i, j, s: {"W": "inlet", "E": "outlet", "S": "wallslow", "N": "walltop"}.get(s), axi=False)
k = 1.5 * (0.05 * UB) ** 2; om = k**0.5 / (0.09**0.25 * 0.07 * 2)
fields(UB, k, om, "inlet", walls="wall", axi=False)
fk.transport(NU); fk.turbulence("kOmegaSST"); steady(swirl=True, tol=1e-7, nonorth=1, rU=0.8, rt=0.6); fk.control("simpleFoam", 10000)
fk.solve("simpleFoam", parallel=False)
low = lambda x: 1.0 if x <= 0 else max(0.0, 1 - x / Lx)
st = list(dict.fromkeys(R["x_H"]))
tag = lambda x: f"x{x:g}".replace("-", "m")
P = fk.sample_lines("prof", {tag(x): ((x, low(x), 0), (x, 2.0, 0)) for x in st}, ["U"], n=2500, axis="y")
U0 = P["xm2"][:, 1].max()
D = []
for x in st:
    a = P[tag(x)]; q = R["x_H"] == x
    D += list(np.interp(R["y_H"][q], a[:, 0], a[:, 1] / U0) - R["u"][q])
    fk.csv(f"out/u{ang}_{tag(x)}.csv", "y_H,u", [a[::4, 0], a[::4, 1] / U0])
s = fk.wall_shear("wallslow", "simpleFoam"); s = s[(s[:, 0] > -3) & (s[:, 0] < 40)]
t = -s[:, 3]; fk.csv(f"out/cf{ang}.csv", "x_H,cf", [s[:, 0], t / (0.5 * U0**2)])
i = [i for i in range(len(t) - 1) if t[i] < 0 <= t[i + 1] and s[i, 0] > 0.5 * Lx]
xr = s[i[-1], 0] - t[i[-1]] * (s[i[-1] + 1, 0] - s[i[-1], 0]) / (t[i[-1] + 1] - t[i[-1]]) if i else 0.0
fk.csv(f"out/grid{ang}.csv", "cells,xr_H,rms_u", [[n], [xr], [np.sqrt(np.mean(np.square(D)))]])
finish(n, angle=ang, Ubulk=UB, Uo=float(U0), xr=float(xr))
if ang != 25: Path("out/meta.json").rename(f"out/meta_{ang}.json")
