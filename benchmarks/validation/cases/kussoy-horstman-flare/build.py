from comp import *
M, T, REM, TW, RC, ANG = 7.11, 80.0, 5.706e6, 311.0, 0.1015, np.radians(20)
a = np.sqrt(GAM * R * T); U = M * a; rho = REM * mu_s(T) / U; p = rho * R * T
ITER = int(os.environ.get("ITER", 6000))

def run(f):
    nx, ny = int(320 * f), int(140 * f)
    xx = np.linspace(-0.7839, 0.18, 8000)
    dens = 1 + 8 / (1 + (np.abs(xx - 0.0) / 0.06) ** 4) + 6 / (1 + (np.abs(xx + 0.005) / 0.015) ** 4)
    x = spaced(nx, xx, dens); x[np.argmin(abs(x))] = 0.0
    s = geo(ny, 1.0e-5 / f, 1.0)
    X = np.repeat(x[:, None], ny + 1, 1); Y = np.empty_like(X)
    for i in range(nx + 1):
        yb = RC + max(0, x[i]) * np.tan(ANG); yt = 0.26 + max(0, x[i] + 0.05) * np.tan(np.radians(22))
        Y[i] = yb + (yt - yb) * geo(ny, 8e-6 / f / (yt - yb), 1.0)
    n = write_mesh([(X, Y, {"i0": "inlet", "i1": "outlet", "j0": "wall", "j1": "far"})], wedge=True)
    k, om = turb_in(U, 0.01, 10, mu_s(T) / rho)
    z = {}
    fb = fixed((U, 0), p, T, k, om)
    ff = far((U, 0), p, T, k, om)
    fields((U, 0), p, T, k, om, {"inlet": fb, "outlet": z, "far": ff, "wall": wall(T=TW, om=1e7)}, WEDGE)
    hisa_case(ITER, co=20, co0=0.1)
    fk.solve("hisa", parallel=False)
    w = patch("wall")
    S = np.where(w["x"] < 0, w["x"], w["x"] / np.cos(ANG)) * 100
    L = lines("prof", {"m6": ((-0.06, RC + 1e-7, 0), (-0.06, RC + 0.05, 0))}, ["U", "T", "p"], n=2000, axis="y")["m6"]
    return dict(cells=n, S=S, pw=w["p"], qw=w["wallHeatFlux"], tau=-w["wallShearStress"][:, 0], p6=float(np.interp(-6, S, w["p"])), q6=float(np.interp(-6, S, w["wallHeatFlux"])), L=L, yp=float(w["yPlus"].max()), res=residuals(), mesh=mesh_note())

if __name__ == "__main__":
    fs = [float(v) for v in os.environ.get("GRIDS", "0.5,0.7,1.0").split(",")]
    g = side_by_side(run, fs); z = g[-1]
    fk.csv("out/grid.csv", "cells,p_S10,q_S10,q_max,pw_m6_Pa,qw_m6_W", [[r["cells"] for r in g], [np.interp(10.1, r["S"], r["pw"]) / r["p6"] for r in g], [np.interp(10.1, r["S"], r["qw"]) / r["q6"] for r in g],
        [np.max((r["qw"] / r["q6"])[r["S"] > -5]) for r in g], [r["p6"] for r in g], [r["q6"] for r in g]])
    q = z["S"] > -20
    fk.csv("out/wall.csv", "S_cm,p,q,tau_Pa", [z["S"][q], z["pw"][q] / z["p6"], z["qw"][q] / z["q6"], z["tau"][q]])
    L = z["L"]
    fk.csv("out/prof.csv", "y_cm,u,v,w,T,p", [(L[:, 0] - RC) * 100, *L[:, 1:].T])
    fk.meta(cells=z["cells"], mesh=z["mesh"], yplus_max=z["yp"], residuals=z["res"], residuals_all=[r["res"] for r in g], freestream=dict(U=U, p=p, T=T, rho=rho), solver_version="HiSA 1.13 on OpenFOAM v2512")
