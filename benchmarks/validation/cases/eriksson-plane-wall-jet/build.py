import sys
from m2 import *
f = float(sys.argv[1])
# Slot height b = 1, inlet velocity = 1. Jet along the floor of a tank 1.4 m (146 b) deep; the end wall above the slot is solid.
NU, LX, HT = 1 / 9.6e3, 400.0, 146.0
xs = [nodes(LX, 0.02, 4.0, 4.0, f, 0.025)]
rs = [nodes(1.0, 2e-3, 8e-3, 0.03, f, 0.10), nodes(HT - 1, 8e-3, 4.0, 4.0, f, 0.04)]
Y = [0.0, 1.0, HT]
def patch(i, j, s):
    return {"E": "outlet", "S": "wallfloor", "N": "symtop"}.get(s) or ("inlet" if j == 0 else "wallend")
n = mesh(xs, rs, {(0, 0), (0, 1)}, lambda i, j: (LX * i, Y[j]), patch, axi=False)
# Inlet: the measured floor boundary layer, mirrored to the upper lip (the source reports 1.4 mm layers on both walls).
I = table("reference/inlet.csv"); C = centres("inlet")
y = np.minimum(C[:, 1], 1 - C[:, 1])
u = np.interp(y, np.r_[0, I["y_b"], 1], np.r_[0, I["u"], 1])
k = 1.5 * 0.01**2; om = k**0.5 / (0.09**0.25 * 0.07)  # 1 % turbulence, the measured upper bound
fields(0.0, k, om, "inlet", walls="wall", axi=False, uin=vec(np.c_[u, 0 * u, 0 * u]), extra={"symtop": {"*": "type symmetryPlane;"}})
fk.transport(NU); fk.turbulence("kOmegaSST"); steady(swirl=True, tol=1e-8, rU=0.8, rt=0.6)
X = np.unique(np.r_[np.linspace(2, 30, 15), np.linspace(35, 200, 34)])
def widths():
    P = fk.sample_lines("prof", {f"s{i}": ((x, 0, 0), (x, 60, 0)) for i, x in enumerate(X)}, ["U"], n=6000, axis="y")
    um, yh = [], []
    for i, x in enumerate(X):
        a = P[f"s{i}"]; j = int(np.argmax(a[:, 1])); m = a[j, 1]
        h = j + int(np.argmax(a[j:, 1] < 0.5 * m))
        um.append(m); yh.append(a[h - 1, 0] + (0.5 * m - a[h - 1, 1]) / (a[h, 1] - a[h - 1, 1]) * (a[h, 0] - a[h - 1, 0]))
    return P, np.array(um), np.array(yh)
w = (X >= 40) & (X <= 150); hist = []
N = 15000  # the tank's recirculation settles slowly; the growth rate is recorded on the way to show that it has
for e in (N // 3, 2 * N // 3, N):
    fk.control("simpleFoam", e, write_every=N // 3); c = Path("system/controlDict"); c.write_text(c.read_text().replace("startFrom startTime", "startFrom latestTime"))
    fk.solve("simpleFoam", parallel=False)
    P, um, yh = widths(); hist.append(float(np.polyfit(X[w], yh[w], 1)[0])); print(f, e, hist[-1], flush=True)
s = fk.wall_shear("wallfloor", "simpleFoam")
cf = np.interp(X, s[:, 0], -s[:, 3]) / (0.5 * um**2)
fk.csv("out/growth.csv", "x_b,yh_b,um,cf", [X, yh, um, cf])
for x in (40, 70, 100, 150):
    i = int(np.argmin(abs(X - x))); assert abs(X[i] - x) < 1e-6, (x, X[i])
    a = P[f"s{i}"]; q = a[:, 0] < 3.5 * yh[i]; z = np.unique(np.r_[0:60, 60:q.sum():max(1, q.sum() // 300)])
    fk.csv(f"out/u_{x}.csv", "y_yh,u", [a[z, 0] / yh[i], a[z, 1] / um[i]])
fk.csv("out/grid.csv", "cells,slope,slope_two_thirds", [[n], [hist[-1]], [hist[-2]]])
finish(n, slope_history=hist)
