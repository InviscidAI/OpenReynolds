from comp import *
from scipy.interpolate import PchipInterpolator
PREF, TREF, UREF = 15096.2, 138.2, 589.1
PT, TT = 17.086 * PREF, 2.25 * TREF
ITER = int(os.environ.get("ITER", 6500))
nz = np.loadtxt("nozzle.csv", delimiter=",", skiprows=1)
rw = PchipInterpolator(nz[:, 0], nz[:, 1])
XT, XC = 343.59, 343.59 + 25 / np.tan(np.radians(16))   # cone tip and shoulder, mm

def run(a):
    f, prev = a
    nx, ny = int(480 * f), int(130 * f)
    xx = np.linspace(nz[0, 0], nz[-1, 0], 20000)
    dens = 1 + 2.5 / (1 + (np.abs(xx + 400) / 200) ** 4) + 5 / (1 + (np.abs(xx - 400) / 80) ** 4) + 10 / (1 + (np.abs(xx - 505) / 60) ** 4)
    x = spaced(nx, xx, dens)
    for v in (XT, XC): x[np.argmin(abs(x - v))] = v
    X = np.repeat(x[:, None], ny + 1, 1); Y = np.empty_like(X)
    for i in range(nx + 1):
        yb = 0.0 if x[i] <= XT else (25.0 if x[i] >= XC else (x[i] - XT) * np.tan(np.radians(16)))
        h = rw(x[i]) - yb
        lo = 2.4e-3 / f if x[i] >= XT else np.exp(np.interp(x[i], [XT - 150, XT], [np.log(h / ny * 1.5), np.log(2.4e-3 / f)]))
        Y[i] = yb + both(ny, lo, 2.4e-3 / f, h)
    B = [(X / 1e3, Y / 1e3, {"i0": "inlet", "i1": "outlet", "j0": lambda xm, ym: "wall_cone", "j1": "wall"})]
    n = write_mesh(B, wedge=True)
    xc, yc = centres(B)[0]
    u0, p0, T0 = nozzle_1d(xc * 1e3, rw(xc * 1e3) ** 2, nz[np.argmin(nz[:, 1]), 0], PT, TT)
    u0 = u0 * np.clip((rw(xc * 1e3) - yc * 1e3) / 8.0, 0, 1) ** (1 / 7)
    init = {"U": nonuniform(np.c_[u0, 0 * u0, 0 * u0]), "p": nonuniform(p0), "T": nonuniform(T0)}
    if prev: init = prolong(prev, B)
    Uin = 40.0
    k, om = turb_in(Uin, 0.01, 10, mu_s(TT) / (PT / R / TT))
    fields((300, 0), PREF * 3, 200.0, k, om, {"inlet": far((0, 0), PT, TT, k, om, "PressureInletOutlet"), "outlet": {}, "wall": wall(om=1e7), "wall_cone": wall(om=1e7)}, WEDGE, init)
    hisa_case(ITER, co=30, co0=1)
    monitor([(v / 1e3, 0.085 - 3e-5, 0) for v in (460, 473, 476, 480, 490, 494, 500, 520)])
    two_stage(*((ITER // 10, ITER - ITER // 10) if prev is None else (100, int(ITER * 0.65))), 20)
    w = patch("wall")
    H = history()
    ln = {f"u{i}": ((v / 1e3, 0.0255, 0), (v / 1e3, 0.085 - 1e-7, 0)) for i, v in enumerate(XS)}
    ln["ref"] = ((0.3556, 0.045, 0), (0.3556, 0.085 - 1e-7, 0))
    L = lines("prof", ln, ["U"], n=1500, axis="y")
    x, tau = w["x"] * 1e3, -w["wallShearStress"][:, 0]
    cr = [float(x[i]) for i in range(len(x) - 1) if tau[i] * tau[i + 1] < 0 and 440 < x[i] < 600]
    q = (x > 400) & (x < 600)
    return dict(cells=n, shapes=shapes(B), H=H, x=x, p=w["p"] / PREF, tau=tau, L=L, cross=cr, pk=float((w["p"][q] / PREF).max()), yp=float(w["yPlus"].max()), res=residuals(), mesh=mesh_note())

XS = (469.90, 476.25, 482.60, 488.95, 495.30, 508.00, 520.70, 533.40, 546.10, 558.80)
if __name__ == "__main__":
    fs = [float(v) for v in os.environ.get("GRIDS", "0.5,0.7,1.0").split(",")]
    g = in_turn(run, fs); z = g[-1]
    def rise(r):
        q = (r["x"] > 440) & (r["x"] < 500); return np.interp(1.5, np.maximum.accumulate(r["p"][q]), r["x"][q])
    fk.csv("out/grid.csv", "cells,p_peak,x_rise_mm", [[r["cells"] for r in g], [r["pk"] for r in g], [rise(r) for r in g]])
    q = z["x"] > 300
    fk.csv("out/wall.csv", "x_mm,p,tau_Pa", [z["x"][q], z["p"][q], z["tau"][q]])
    for i in range(len(XS)):
        r = z["L"][f"u{i}"]; fk.csv(f"out/u{i}.csv", "y_mm,u", [85 - r[:, 0] * 1e3, r[:, 1] / UREF])
    r = z["L"]["ref"]; fk.csv("out/ref.csv", "y_mm,u", [85 - r[:, 0] * 1e3, r[:, 1]])
    for r, fct in zip(g, fs): fk.csv(f"out/history_{fct}.csv", "it,p460,p473,p476,p480,p490,p494,p500,p520", list(r["H"].T))
    fk.meta(cells=z["cells"], mesh=z["mesh"], yplus_max=z["yp"], residuals=z["res"], residuals_all=[r["res"] for r in g], cross=[r["cross"] for r in g], solver_version="HiSA 1.13 on OpenFOAM v2512")
