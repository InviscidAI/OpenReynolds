from comp import *
M, PT, TT, TW = 5.0, 307.48 * 6894.757, 738 / 1.8, 300.0
fac = 1 + 0.2 * M * M
T, p = TT / fac, PT / fac**3.5
a = np.sqrt(GAM * R * T); U = M * a; rho = p / R / T
ITER = int(os.environ.get("ITER", 6500))
XL, YL = 23.0, 115.0                                   # generator leading edge, mm
XE, YE = XL + 300 * np.cos(np.radians(10)), YL - 300 * np.sin(np.radians(10))

def run(f):
    nx, ny = int(420 * f), int(150 * f)
    xx = np.linspace(0, 510, 8000)
    dens = 1 + 7 / (1 + (np.abs(xx - 352) / 45) ** 4) + 6 * np.exp(-xx / 4)
    x = spaced(nx, xx, dens)
    for v in (XL, XE): x[np.argmin(abs(x - v))] = v
    X = np.repeat(x[:, None], ny + 1, 1); Y = np.empty_like(X)
    for i in range(nx + 1):
        yt = np.interp(x[i], [0, XL, XE, 510], [YL, YL, YE, YE])
        Y[i] = both(ny, 2.2e-3 / f, 6e-3 / f, yt)
    n = write_mesh([(X / 1e3, Y / 1e3, {"i0": "inlet", "i1": "outlet", "j0": "wall", "j1": lambda xm, ym: "symm" if xm < XL / 1e3 else "wall_top"})], dz=0.005)
    k, om = turb_in(U, 0.01, 10, mu_s(T) / rho)
    fields((U, 0), p, T, k, om, {"inlet": fixed((U, 0), p, T, k, om), "outlet": {}, "symm": slip(), "wall": wall(T=TW, om=1e7), "wall_top": wall(T=TW, om=1e7)}, PLANE)
    hisa_case(ITER, co=40, co0=0.1)
    fk.solve("hisa", parallel=False)
    w = patch("wall")
    x, cf = w["x"] * 1e3, -w["wallShearStress"][:, 0] / (0.5 * rho * U * U)
    z = [i for i in range(len(x) - 1) if cf[i] * cf[i + 1] < 0 and 250 < x[i] < 450]
    cr = [float(x[i] - cf[i] * (x[i + 1] - x[i]) / (cf[i + 1] - cf[i])) for i in z]
    return dict(cells=n, x=x, cf=cf, p=w["p"] / p, cross=cr, yp=float(w["yPlus"].max()), res=residuals(), mesh=mesh_note())

if __name__ == "__main__":
    fs = [float(v) for v in os.environ.get("GRIDS", "0.5,0.7,0.9").split(",")]
    g = side_by_side(run, fs); z = g[-1]
    nn = lambda r: r["cross"] + [np.nan] * 2
    fk.csv("out/grid.csv", "cells,xsep_mm,xreatt_mm,cf_max", [[r["cells"] for r in g], [nn(r)[0] for r in g], [nn(r)[1] for r in g], [r["cf"][r["x"] > 350].max() for r in g]])
    fk.csv("out/wall.csv", "x_mm,cf,p_pinf", [z["x"], z["cf"], z["p"]])
    fk.meta(cells=z["cells"], mesh=z["mesh"], yplus_max=z["yp"], residuals=z["res"], residuals_all=[r["res"] for r in g], cross=[r["cross"] for r in g], Re_per_m=rho * U / mu_s(T), solver_version="HiSA 1.13 on OpenFOAM v2512")
