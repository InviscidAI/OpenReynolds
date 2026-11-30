import sys
from m2 import *
f = float(sys.argv[1])
# Jet diameter D = 1, bulk velocity = 1. The plate is x = 0, the pipe runs from its exit at x = 2 up to x = 82 and the jet goes towards -x.
NU, H, T = 1 / 2.3e4, 2.0, 0.05  # T: pipe wall thickness over D; the source does not give it
X, Y = [0.0, H, H + 2, H + 80], [0.0, 0.5, 0.5 + T, 10.0]
xs = [nodes(H, 4e-4, 0.02, 0.03, f, 0.08), nodes(2, 0.02, 0.1, 0.1, f, 0.08), nodes(78, 0.1, 0.6, 0.6, f, 0.08)]
rs = [nodes(0.5, 0.02, 7e-4, 0.02, f, 0.10), nodes(T, 7e-4, 2e-3, 5e-3, f, 0.15), nodes(10 - Y[2], 2e-3, 0.2, 0.2, f, 0.04)]
B = {(0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0)}
def patch(i, j, s):
    if (i, j, s) == (2, 0, "E"): return "inlet"
    if j == 2 and s == "N": return "outlet" if i == 0 else "ambient"
    if (i, j, s) == (1, 2, "E"): return "ambient"
    if i == 0 and s == "W": return "wallplate"
n = mesh(xs, rs, B, lambda i, j: (X[i], Y[j]), patch)
k = 1.5 * 0.05**2; om = k**0.5 / (0.09**0.25 * 0.07)
z = {"U": "type pressureInletOutletVelocity; value uniform (0 0 0);", "p": "type totalPressure; p0 uniform 0; value uniform 0;",
     "k": "type inletOutlet; inletValue uniform 1e-6; value uniform 1e-6;", "omega": "type inletOutlet; inletValue uniform 0.1; value uniform 0.1;",
     "nut": "type calculated; value uniform 0;"}
fields(0.0, k, om, "inlet", walls="wall", extra={"ambient": z}, uin="uniform (-1 0 0)")
fk.transport(NU); fk.turbulence("kOmegaSST"); fk.steady(tol=1e-7, rU=0.8, rt=0.6); fk.control("simpleFoam", 10000)
fk.solve("simpleFoam", parallel=False)
st = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
P = fk.sample_lines("prof", {f"r{int(10*r)}": ((0, r, 0), (0.5, r, 0)) for r in st}, ["U"], n=3000, axis="x")
D = []
for r in st:
    a = P[f"r{int(10*r)}"]; q = np.hypot(a[:, 1], a[:, 2]); fk.csv(f"out/u_{int(10*r)}.csv", "y_D,u", [a[::3, 0], q[::3]])
    R = table(f"reference/u_{int(10*r)}.csv"); D += list(np.interp(R["y_D"], a[:, 0], q) - R["u"])
E_ = fk.sample_lines("exit", {"e": ((H + 0.5, 1e-6, 0), (H + 0.5, 0.5, 0))}, ["U"], n=200, axis="y")["e"]
fk.csv("out/exit.csv", "r_D,u", [E_[:, 0], -E_[:, 1]])
fk.csv("out/grid.csv", "cells,rms_u,peak_r1", [[n], [np.sqrt(np.mean(np.square(D)))], [np.hypot(P["r10"][:, 1], P["r10"][:, 2])[:1500].max()]])
finish(n, exit_centreline_over_bulk=float(-E_[0, 1]))
