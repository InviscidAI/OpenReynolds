from comp import *
M, p, T = 4.512, 0.0974246 * 6894.757, 108.841 / 1.8
a = np.sqrt(GAM * R * T); U = M * a; rho = p / R / T; mu = mu_s(T); REM = rho * U / mu
ITER = int(os.environ.get("ITER", 5000))

def run(f):
    n1, n2, ny = int(20 * f), int(200 * f), int(120 * f)
    x = np.r_[-geo(n1, 0.002 / f, 0.05)[::-1], geo(n2, 0.0005 / f, 1.3)[1:]]
    Yt = geo(ny, 1.0e-5 / f, 0.25)
    X = np.repeat(x[:, None], ny + 1, 1); Y = np.repeat(Yt[None, :], len(x), 0)
    n = write_mesh([(X, Y, {"i0": "inlet", "i1": "outlet", "j0": lambda xm, ym: "wall" if xm > 0 else "symm", "j1": "far"})])
    k, om = turb_in(U, 0.01, 10, mu / rho)
    fb = fixed((U, 0), p, T, k, om)
    fields((U, 0), p, T, k, om, {"inlet": fb, "outlet": {}, "far": far((U, 0), p, T, k, om), "symm": slip(), "wall": wall(om=1e6)}, PLANE)
    hisa_case(ITER, co=20, co0=0.2)
    fk.solve("hisa", parallel=False)
    w = patch("wall")
    cf = -w["wallShearStress"][:, 0] / (0.5 * rho * U * U)
    return dict(cells=n, rex=w["x"] * REM, cf=cf, Tw=w["T"], pw=w["p"] / p, yp=float(w["yPlus"][5:].max()), res=residuals(), mesh=mesh_note())

if __name__ == "__main__":
    fs = [float(v) for v in os.environ.get("GRIDS", "0.6,0.8,1.1").split(",")]
    g = side_by_side(run, fs); z = g[-1]
    fk.csv("out/grid.csv", "cells,cf_8e6", [[r["cells"] for r in g], [np.interp(8e6, r["rex"], r["cf"]) for r in g]])
    fk.csv("out/wall.csv", "Rex,cf,Tw_K,p_pinf", [z["rex"], z["cf"], z["Tw"], z["pw"]])
    fk.meta(cells=z["cells"], mesh=z["mesh"], yplus_max=z["yp"], residuals=z["res"], residuals_all=[r["res"] for r in g], Re_per_m=REM, T_total_K=T * (1 + 0.2 * M * M), solver_version="HiSA 1.13 on OpenFOAM v2512")
