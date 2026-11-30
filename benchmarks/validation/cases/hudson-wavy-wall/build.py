import sys
from m2 import *
f = float(sys.argv[1])
# Half height of the channel h = 1, wavelength 2, one period, y_w = 0.1 cos(pi x + 0.144) as the source fits the wall, so that
# x = 0 is the source's x/lambda = 0. The flat top is at y = 2. Re_h = U_b h / nu = 3380 with U_b the bulk velocity of the LOWER half.
yw = lambda x: 0.1 * np.cos(np.pi * x + 0.144)
def warp(P):
    P = P.copy(); b = yw(P[:, 0]); P[:, 1] = b + P[:, 1] / 2 * (2 - b); return P
nx = int(round(110 * f))
xs = [np.linspace(0, 1, nx + 1)]; rs = [nodes(2, 2.5e-3, 2.5e-3, 0.025, f, 0.10)]
def patch(i, j, s):
    return {"W": "cycw", "E": "cyce", "S": "wallwave", "N": "walltop"}[s]
n = mesh(xs, rs, {(0, 0)}, lambda i, j: (2.0 * i, 2.0 * j), patch, axi=False, cyclic={"cycw": "cyce", "cyce": "cycw"}, warp=warp)
def run(nu):
    cy = {"cycw": {"*": "type cyclic;"}, "cyce": {"*": "type cyclic;"}}
    fields(1.0, 0.005, 2.0, None, walls="wall", axi=False, outlet=None, extra=cy)
    fk.transport(nu); fk.turbulence("kOmegaSST"); fk.steady(tol=1e-9, nonorth=1, rU=0.8, rt=0.7); fk.control("simpleFoam", 12000)
    fk.write("constant/fvOptions", "momentumSource { type meanVelocityForce; active yes; selectionMode all; fields (U); Ubar (1 0 0); relaxation 0.3; }")
    fk.sh("rm -rf [1-9]* postProcessing"); fk.solve("simpleFoam", parallel=False)
    # bulk velocity of the lower half, at the two places where the wall crosses its mean height
    xz = [(0.5 - 0.144 / np.pi) % 2, (1.5 - 0.144 / np.pi) % 2]
    L = fk.sample_lines("bulk", {f"b{i}": ((x, 0.0, 0), (x, 1.0, 0)) for i, x in enumerate(xz)}, ["U"], n=1500, axis="y")
    return np.mean([np.trapezoid(a[:, 1], a[:, 0]) / 1.0 for a in L.values()])
nu = 0.97 / 3380
for _ in range(2):
    ub = run(nu); nu_used, nu = nu, ub / 3380
P = fk.sample_lines("prof", {f"x{i}": ((0.2 * i, yw(0.2 * i), 0), (0.2 * i, 2.0, 0)) for i in range(10)}, ["U"], n=2000, axis="y")
D = []
for i in range(10):
    a = P[f"x{i}"]; fk.csv(f"out/u_{i}.csv", "y_h,U,V", [a[::4, 0], a[::4, 1] / ub, a[::4, 2] / ub])
    r = table(f"reference/u_{i}.csv"); D += list(np.interp(r["y_h"], a[:, 0] - yw(0.2 * i), a[:, 1] / ub) - r["U"])
t = fk.wall_shear("walltop", "simpleFoam"); tt = float(np.mean(-t[:, 3]))
gp = float(re.findall(r"pressure gradient = ([-\d.e+]+)", Path("log.simpleFoam").read_text())[-1])
utw = float(np.sqrt(gp * 2 - tt) / ub)  # all the drag of the wavy wall, pressure and friction, per plan area
w = fk.wall_shear("wallwave", "simpleFoam"); fk.csv("out/wall.csv", "x_lambda,cf", [w[:, 0] / 2, -w[:, 3] / (0.5 * ub**2)])
fk.csv("out/grid.csv", "cells,rms_u,utau_wave", [[n], [np.sqrt(np.mean(np.square(D)))], [utw]])
finish(n, Ub_lower_over_mean=float(ub), Re_h=float(ub / nu_used), utau_wave_over_Ub=utw, utau_top_over_Ub=float(np.sqrt(tt) / ub))
