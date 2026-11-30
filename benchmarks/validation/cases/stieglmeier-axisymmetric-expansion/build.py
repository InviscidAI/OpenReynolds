import sys
from m2 import *
ang, f = int(sys.argv[1]), float(sys.argv[2])
# Millimetres, bulk velocity in the 50 mm pipe = 1. x = 0 at the corner where the wall turns outward.
NU = 50.0 / 1.56e4
R1, R2 = 25.0, 40.0
XE = (R2 - R1) / np.tan(np.radians(ang))
X = [-4000.0, 0.0, XE, 900.0]
h = 0.045
xs = [nodes(4000, 40, 0.25, 40, f, 0.05), nodes(XE, 0.25, 0.5, 0.8, f, 0.04), nodes(X[3] - XE, 0.5, 10, 10, f, 0.02)]
rs = [nodes(R1, 0.6, h, 0.6, f, 0.08)]
wall = [R1, R1, R2, R2]
n = mesh(xs, rs, {(i, 0) for i in range(3)}, lambda i, j: (X[i], wall[i] * j),
         lambda i, j, s: {"W": "inlet", "E": "outlet"}.get(s))
k = 1.5 * 0.05**2; om = k**0.5 / (0.09**0.25 * 0.07 * 50)
fields(1.0, k, om, "inlet")
fk.transport(NU); fk.turbulence("kOmegaSST"); steady(tol=1e-7, nonorth=1, rU=0.8, rt=0.6); fk.control("simpleFoam", 8000)
fk.solve("simpleFoam", parallel=False)
st = [int(a) for a in sys.argv[3].split(",")]
rw = lambda x: R1 if x <= 0 else min(R2, R1 + x * np.tan(np.radians(ang)))
lines = {f"x{x}".replace("-", "m"): ((x, 1e-4, 0), (x, rw(x), 0)) for x in st}
P = fk.sample_lines("prof", lines, ["U"], n=2000, axis="y")
U0 = fk.sample_lines("cl", {"c": ((-40, 1e-4, 0), (-20, 1e-4, 0))}, ["U"], n=3, axis="x")["c"][1, 1]  # x = -30 mm
for x in st:
    a = P[f"x{x}".replace("-", "m")]; fk.csv(f"out/u{ang}_{x}.csv", "r_mm,u", [a[:, 0], a[:, 1] / U0])
s = fk.wall_shear("walls", "simpleFoam"); s = s[(s[:, 0] > 5) & (s[:, 0] < 400)]
t = -s[:, 3]
sep = [i for i in range(len(t) - 1) if t[i] < 0]
xr = np.nan if not sep else s[sep[-1], 0] - t[sep[-1]] * (s[sep[-1] + 1, 0] - s[sep[-1], 0]) / (t[sep[-1] + 1] - t[sep[-1]])
rms = []
for x in st:
    r = table(f"reference/u{ang}_{x}.csv"); a = P[f"x{x}".replace("-", "m")]
    rms += list(np.interp(r["r_mm"], a[:, 0], a[:, 1] / U0) - r["u"])
fk.csv(f"out/grid{ang}.csv", "cells,xr_mm,rms_u", [[n], [xr], [np.sqrt(np.mean(np.square(rms)))]])
finish(n, angle=ang, centreline_over_bulk=float(U0), reattach_mm=float(xr))
if ang != 14: Path("out/meta.json").rename(f"out/meta_{ang}.json")
