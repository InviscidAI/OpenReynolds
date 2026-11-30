from comp import *
from scipy.interpolate import PchipInterpolator
C, M, REC, T = 0.2032, 0.875, 2.763e6, 300.0
a = np.sqrt(GAM * R * T); U = M * a; rho = REC * mu_s(T) / (U * C); p = rho * R * T
ITER = int(os.environ.get("ITER", 7000))
b = np.loadtxt("bump.csv", delimiter=",", skiprows=1)
body = PchipInterpolator(b[:, 0], b[:, 1])

def run(f):
    nx, ny = int(300 * f), int(120 * f)
    xx = np.linspace(b[0, 0], b[-1, 0], 8000)
    dens = 1 + 24 / (1 + (np.abs(xx - 0.75) / 0.45) ** 4) + 12 / (1 + (np.abs(xx - 0.66) / 0.08) ** 4)
    x = spaced(nx, xx, dens)
    s = geo(ny, 1.2e-5 / f, 3.6)
    X = np.repeat(x[:, None], ny + 1, 1); Y = np.empty_like(X)
    for i in range(nx + 1):
        yb = body(x[i]); Y[i] = yb + s * (4.0 - yb) / s[-1]
    n = write_mesh([(X * C, Y * C, {"i0": "inlet", "i1": "outlet", "j0": "wall", "j1": "far"})], wedge=True)
    k, om = turb_in(U, 0.006, 10, mu_s(T) / rho)
    fb = far((U, 0), p, T, k, om)
    fields((U, 0), p, T, k, om, {"inlet": fb, "outlet": fb, "far": fb, "wall": wall(om=1e7)}, WEDGE)
    hisa_case(ITER, co=50)
    two_stage(ITER // 10, ITER - ITER // 10, 50)
    w = patch("wall"); w["cp"] = (w["p"] - p) / (0.5 * rho * U * U); w["cf"] = -w["wallShearStress"][:, 0] / (0.5 * rho * U * U)
    ln = {f"u{i}": ((v * C, body(v) * C + 1e-7, 0), (v * C, (0.375 + 0.2) * C, 0)) for i, v in enumerate(XS)}
    L = lines("prof", ln, ["U"], n=800, axis="y")
    xc, cf = w["x"] / C, w["cf"]
    z = [i for i in range(len(xc) - 1) if cf[i] * cf[i + 1] < 0 and 0.5 < xc[i] < 1.6]
    cr = [float(xc[i] - cf[i] * (xc[i + 1] - xc[i]) / (cf[i + 1] - cf[i])) for i in z]
    i = np.where((w["cp"][:-1] < -0.6) & (w["cp"][1:] >= -0.6) & (xc[:-1] > 0.5))
    i = i[0][0] if len(i[0]) else 0
    xs = float(xc[i] + (-0.6 - w["cp"][i]) / (w["cp"][i + 1] - w["cp"][i]) * (xc[i + 1] - xc[i]))
    return dict(cells=n, w=w, L=L, cross=cr, xs=xs, yp=float(w["yPlus"].max()), res=residuals(), mesh=mesh_note())

XS = (-0.25, 0.688, 0.813, 0.938, 1.0, 1.125, 1.25, 1.375)
if __name__ == "__main__":
    fs = [float(v) for v in os.environ.get("GRIDS", "0.5,0.7,1.0").split(",")]
    g = side_by_side(run, fs); z = g[-1]
    fk.csv("out/grid.csv", "cells,xshock_c,xsep_c,xreatt_c", [[r["cells"] for r in g], [r["xs"] for r in g], [(r["cross"] + [np.nan] * 2)[0] for r in g], [(r["cross"] or [np.nan])[-1] for r in g]])
    q = (z["w"]["x"] / C > -1) & (z["w"]["x"] / C < 2.2)
    fk.csv("out/wall.csv", "x_c,cp,cf", [z["w"]["x"][q] / C, z["w"]["cp"][q], z["w"]["cf"][q]])
    for i, v in enumerate(XS):
        r = z["L"][f"u{i}"]; fk.csv(f"out/u{i}.csv", "y_c,u", [r[:, 0] / C - 0.375, r[:, 1] / U])
    fk.meta(cells=z["cells"], mesh=z["mesh"], yplus_max=z["yp"], residuals=z["res"], residuals_all=[r["res"] for r in g], cross=[r["cross"] for r in g], solver_version="HiSA 1.13 on OpenFOAM v2512")
