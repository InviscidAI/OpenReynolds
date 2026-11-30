from pathlib import Path
import numpy as np
import tmr, foamkit as fk
# lengths in mm, speeds in 41.54 m/s, so nu = 1/2900
root, UL, TU = Path(".").resolve(), 22.40 / 41.54, 0.003
def patch(b, s, x, y):
    n = {(0, "i0"): "base", (0, "i1"): "outlet", (1, "i0"): "inlow", (2, "i0"): "inhigh", (1, "j1"): "plate", (2, "j0"): "plate"}.get((b, s), "slip")
    return np.full(len(x), n, object)
mesh = lambda lv: tmr.Mesh(tmr.load(root / "grid.xz", lv), patch, {"plate": "wall", "base": "wall"}, tol=1e-7, dz=10)

def domega(m, U, x):
    y, u = tmr.column(m, 0, x, U[0][..., 0]); k = np.abs(y) < 120
    return (1 - UL) / np.gradient(u[k], y[k]).max()

def look(m, nu, t):
    U = m.read("U", t)
    return dict(U=U, row=[domega(m, U, x) for x in (200, 650, 950)])

nu = 1 / 2900
def inlet(u):
    k = 1.5 * (TU * u)**2; v = f"uniform ({u:.8g} 0 0)"
    return dict(U=f"type fixedValue; value {v};", p="type zeroGradient;", k=f"type fixedValue; value uniform {k:g};",
                omega=f"type fixedValue; value uniform {k / nu:g};", nut="type calculated; value uniform 0;")
def plate(m, U):
    """delta99, theta and edge speed on the fast and slow sides of the plate at x = -10 mm."""
    out = []
    for b, sgn in ((2, 1), (1, -1)):
        y, u = tmr.column(m, b, -10, U[b][..., 0]); d = sgn * y; o = np.argsort(d); d, u = d[o] - d.min(), u[o]; e = u[d < 60].max()
        k = d < 40; g = u[k] / e; n = np.argmax(g > .99)
        out += [float(np.interp(.99, g[n - 1:n + 1], d[k][n - 1:n + 1])), float(np.trapezoid(g * (1 - g), d[k])), float(e)]
    return out
def solve(levels, its, hi, lo):
    bc = dict(inlow=inlet(lo), inhigh=inlet(hi), outlet="outlet", plate="wall", base="wall", slip="slip")
    return tmr.chain(root, levels, its, mesh, look, bc, lambda u: nu, tu=TU, ratio=1.0,
                     U0=lambda m: np.concatenate([np.where(y < 0, lo, hi).ravel() for y in m.yc]))
# The stated stream speeds are those at the plate's end. A first coarse run says how much the
# boundary layers speed the streams up on the way, and the inlet speeds allow for it.
m, _, r, _, _ = solve((4,), (3000,), 1.0, UL)
e = plate(m, r["U"]); hi, lo = 1 / e[2], UL * UL / e[5]
m, nu, r, rows, st = solve((4, 2, 1), (4000, 4000, 5000), hi, lo)
U, nut = r["U"], m.read("nut")
for x in (1, 50, 200, 650, 950):
    y, u = tmr.column(m, 0, x, U[0][..., 0]); k = np.abs(y) < 120
    uv = -tmr.column(m, 0, x, nut[0])[1] * np.gradient(u, y)
    fk.csv(f"out/u_x{x}.csv", "y_mm,u,uv", [y[k], u[k], uv[k]])
xs = np.r_[20, 40, 50, 70, np.arange(100, 1060, 25)]
fk.csv("out/delta_omega.csv", "x_mm,delta_omega_mm", [xs, [domega(m, U, x) for x in xs]])
bl = plate(m, U)
fk.csv("out/grid.csv", "cells,dw200,dw650,dw950,e200,e650,e950", list(zip(*rows)))
fk.meta(cells=m.ncells, plate_delta99_theta_ue_fast_slow=bl, inlet_speeds=[float(hi), float(lo)], solver_version="OpenFOAM v2512", **st)
