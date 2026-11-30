import sys
from m2 import *
f = float(sys.argv[1])
# Hill height h = 28 mm = 1, centreline velocity of the undisturbed channel U0 = 1. Hill crest at x = 0, channel height 170 mm.
NU, H, XI, XO = 1 / 6.0e4, 170 / 28, -300 / 28, 40.0
def hill(x):
    """The measured hill as the source's piecewise cubics (geom.dat), x and h in mm, over 28 mm."""
    x = np.abs(np.atleast_1d(np.asarray(x, float))) * 28
    c = [(9, (28.0, 0, 6.775070969851e-3, -2.124527775800e-3)), (14, (25.07355893131, .9754803562315, -.1016116352781, 1.889794677828e-3)),
         (20, (25.79601052357, .8206693007457, -9.055370274339e-2, 1.626510569859e-3)), (30, (40.46435022819, -1.379581654948, 1.945884504128e-2, -2.070318932190e-4)),
         (40, (17.92461334664, .8743920332081, -5.567361123058e-2, 6.277731764683e-4)), (54, (56.39011190988, -2.010520359035, 1.644919857549e-2, 2.674976141766e-5))]
    out, lo = np.zeros_like(x), 0.0
    for hi, p in c:
        m = (x >= lo) & (x <= hi); out[m] = np.clip(sum(a * x[m] ** i for i, a in enumerate(p)), 0, 28); lo = hi
    return out / 28
def warp(P):
    P = P.copy(); b = hill(P[:, 0]); P[:, 1] = b + P[:, 1] / H * (H - b); return P
X = [XI, -2.5, 8.0, XO]
xs = [nodes(X[1] - X[0], 0.15, 0.03, 0.15, f, 0.05), nodes(X[2] - X[1], 0.03, 0.06, 0.05, f, 0.04), nodes(X[3] - X[2], 0.06, 0.5, 0.5, f, 0.04)]
rs = [nodes(H, 3e-4, 3e-4, 0.045, f, 0.07)]
n = mesh(xs, rs, {(i, 0) for i in range(3)}, lambda i, j: (X[i], H * j),
         lambda i, j, s: {"W": "inlet", "E": "outlet", "S": "walllow", "N": "walltop"}.get(s), axi=False, warp=warp)
I, K = table("reference/inlet.csv"), table("reference/inlet_w.csv")
ut = 0.079 / 2.147
reich = lambda yp: np.log(1 + 0.41 * yp) / 0.41 + 7.8 * (1 - np.exp(-yp / 11) - yp / 11 * np.exp(-yp / 3))
C = centres("inlet"); y = np.minimum(C[:, 1], H - C[:, 1])
y1 = I["y_h"][0]
u = np.where(y < y1, reich(y * ut / NU) / reich(y1 * ut / NU), 1.0) * np.interp(y, I["y_h"], I["U"])
ks = 0.5 * (I["uu"] + I["vv"] + np.interp(I["y_h"], K["y_h"], K["ww"]))
v0 = I["vv"] > 0  # v' was not measured at the first points
ks = np.interp(y, I["y_h"][v0], ks[v0]); yk = 30 * NU / ut
k = ks * np.minimum(1, y / yk) ** 2
R_ = 1 - 2 * y / H; lm = np.minimum(0.41 * y, 0.5 * H * (0.14 - 0.08 * R_**2 - 0.06 * R_**4))  # Nikuradse's mixing length
om = np.maximum(np.sqrt(k) / (0.09**0.25 * lm), 6 * NU / (0.075 * y**2))
fields(1.0, 0.003, 1.0, "inlet", walls="wall", axi=False, uin=vec(np.c_[u, 0 * u, 0 * u]), kin=scal(k), oin=scal(om))
fk.transport(NU); fk.turbulence("kOmegaSST"); steady(swirl=True, tol=1e-7, nonorth=1, rU=0.8, rt=0.6); fk.control("simpleFoam", 10000)
fk.solve("simpleFoam", parallel=False)
st = (-50, -20, 0, 30, 50, 70, 90, 120, 134, 150, 185, 225, 300, 500)
tag = lambda x: f"x{x}".replace("-", "m")
P = fk.sample_lines("prof", {tag(x): ((x / 28, float(hill(x / 28)[0]), 0), (x / 28, H, 0)) for x in st}, ["U"], n=3000, axis="y")
D = []
for x in st:
    a = P[tag(x)]; fk.csv(f"out/u_{x}.csv", "y_h,u", [a[::6, 0], a[::6, 1]])
    r = table(f"reference/u_{x}.csv"); D += list(np.interp(r["y_h"], a[:, 0], a[:, 1]) - r["u"])
s = fk.wall_shear("walllow", "simpleFoam"); s = s[(s[:, 0] > -3) & (s[:, 0] < 15)]
t = -s[:, 3]; fk.csv("out/cf.csv", "x_h,cf", [s[:, 0], t / 0.5])
i = [i for i in range(len(t) - 1) if t[i] < 0 <= t[i + 1] and s[i, 0] > 1.5][-1]
xr = s[i, 0] - t[i] * (s[i + 1, 0] - s[i, 0]) / (t[i + 1] - t[i])
fk.csv("out/grid.csv", "cells,rms_u,xr_h", [[n], [np.sqrt(np.mean(np.square(D)))], [xr]])
finish(n, reattach_h=float(xr))
