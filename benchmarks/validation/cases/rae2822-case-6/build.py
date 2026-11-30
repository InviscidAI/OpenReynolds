from comp import *
from scipy.interpolate import CubicSpline
M, REC, ALPHA, T = 0.729, 6.5e6, np.radians(2.31), 255.56
a = np.sqrt(GAM * R * T); Um = M * a; rho = REC * mu_s(T) / Um; p = rho * R * T
U = (Um * np.cos(ALPHA), Um * np.sin(ALPHA)); Q = 0.5 * rho * Um**2
ITER = int(os.environ.get("ITER", 6500))
g0 = np.array([[float(v) for v in l.split()] for l in open("geom.txt") if l.strip() and l.strip()[0].isdigit()])
X0 = 0.0085 / 2   # focus of the square-root map: half the leading-edge radius inside the nose

def run(f):
    """C-grid: the plane is unwrapped by w = sqrt(z - X0), and lines run straight up in w."""
    nw, nl, nu, ny = int(60 * f), int(130 * f), int(190 * f), int(110 * f)
    xl, yl, yu = g0[:, 0], g0[:, 1] * -1.0, g0[:, 2]
    if yl.mean() > 0: yl = -yl
    z = np.r_[xl[::-1] + 1j * yl[::-1], xl[1:] + 1j * yu[1:]] - X0
    th = np.mod(np.angle(z), 2 * np.pi); nlow = len(xl)
    th[:nlow] = np.where(th[:nlow] < np.pi / 2, th[:nlow] + 2 * np.pi, th[:nlow])
    th[nlow:] = np.where(th[nlow:] > 1.5 * np.pi, th[nlow:] - 2 * np.pi, th[nlow:])
    w = np.sqrt(np.abs(z)) * np.exp(0.5j * th)      # upper surface to the right, lower to the left
    xi, eta = w.real, w.imag
    o = np.argsort(xi)
    # the trailing edge is a kink; a plain spline through the body between its two ends
    body = CubicSpline(xi[o], eta[o])
    xa, xb = xi[o][0], xi[o][-1]
    def on(n, lo, hi, dens):
        t = np.linspace(lo, hi, 4000); return spaced(n, t, dens(t))
    xb2 = lambda t: t**2 + X0
    lower = on(nl, xa, 0.0, lambda t: 1 + 10 * np.exp(-(t - xa) / 0.02))
    upper = on(nu, 0.0, xb, lambda t: 1 + 10 * np.exp(-(xb - t) / 0.02) + 3.5 / (1 + (np.abs(xb2(t) - 0.55) / 0.12) ** 4))
    dte = (upper[-1] - upper[-2])
    wu = xb + geo(nw, dte, np.sqrt(40.0) - xb)
    # cut line: leaves the trailing edge along the mean camber direction and levels off
    zte = 1.0 - X0
    wc = wu + 1j * body(xb) * np.exp(-(wu**2 - wu[0]**2) / 2.0)
    zc = wc**2
    # trailing edge must be the same point from both sides
    zc += zte - zc[0]
    wcu = np.sqrt(zc + 0j); wcu = np.where(wcu.real < 0, -wcu, wcu); wcl = -wcu
    lw, uw = lower + 1j * body(lower), upper + 1j * body(upper)
    uw[-1] = wcu[0]; lw[0] = wcl[0]
    H = np.sqrt(40.0)
    def lift(base):
        W = np.empty((len(base), ny + 1), complex)
        for i, b0 in enumerate(base):
            x = abs(b0) ** 2
            h = 5.0e-6 / f * (1 if x < 1.05 else min(1 + 3 * (x - 1.05), 200.0)) / (2 * abs(b0))
            W[i] = b0 + 1j * geo(ny, h, H)
        return W**2 + X0
    blocks = []
    for base, tag in ((wcl[::-1], None), (lw, "wall_lower"), (uw, "wall_upper"), (wcu, None)):
        Z = lift(base); t = {"j1": "far"}
        if tag: t["j0"] = tag
        blocks.append([Z.real, Z.imag, t])
    blocks[0][2]["i0"] = "far"; blocks[-1][2]["i1"] = "far"
    n = write_mesh([tuple(b) for b in blocks], dz=0.1)
    k, om = turb_in(Um, 0.001, 1, mu_s(T) / rho)
    fb = far(U, p, T, k, om)
    fields(U, p, T, k, om, {"far": fb, "wall_lower": wall(om=1e7), "wall_upper": wall(om=1e7)}, PLANE)
    hisa_case(ITER, co=50, co0=0.2)
    c, s = np.cos(ALPHA), np.sin(ALPHA)
    d = Path("system/controlDict"); d.write_text(d.read_text().replace("functions {", f"""functions {{ fc {{ type forceCoeffs; libs (forces); patches (wall_lower wall_upper); rho rho; rhoInf {rho:.8g};
 liftDir ({-s:.8f} {c:.8f} 0); dragDir ({c:.8f} {s:.8f} 0); CofR (0.25 0 0); pitchAxis (0 0 -1); magUInf {Um:.8g}; lRef 1; Aref 0.1; writeControl timeStep; writeInterval 50; log false; }} """))
    two_stage(ITER // 10, ITER - ITER // 10, 40)
    fc = np.loadtxt(sorted(Path("postProcessing/fc").rglob("coefficient*.dat"))[-1])
    head = [l for l in sorted(Path("postProcessing/fc").rglob("coefficient*.dat"))[-1].read_text().splitlines() if l.startswith("# Time")][0].split()[1:]
    q = {m: fc[:, head.index(m)] for m in ("Cd", "Cl", "CmPitch")}
    lo, up = patch("wall_lower"), patch("wall_upper")
    for r in (lo, up): r["cp"] = (r["p"] - p) / Q
    j = np.where((up["cp"][:-1] < -0.8) & (up["cp"][1:] >= -0.8) & (up["x"][:-1] > 0.3))
    j = j[0][0] if len(j[0]) else 0
    xs = float(up["x"][j] + (-0.8 - up["cp"][j]) / (up["cp"][j + 1] - up["cp"][j]) * (up["x"][j + 1] - up["x"][j]))
    return dict(cells=n, lo=lo, up=up, cl=float(q["Cl"][-1]), cd=float(q["Cd"][-1]), cm=float(q["CmPitch"][-1]), dcl=float(np.ptp(q["Cl"][-10:])), xs=xs,
                yp=float(max(lo["yPlus"].max(), up["yPlus"].max())), res=residuals(), mesh=mesh_note())

if __name__ == "__main__":
    fs = [float(v) for v in os.environ.get("GRIDS", "0.5,0.7,1.0").split(",")]
    g = side_by_side(run, fs); z = g[-1]
    fk.csv("out/grid.csv", "cells,cl,cd,cm,xshock", [[r[k] for r in g] for k in ("cells", "cl", "cd", "cm", "xs")])
    for s in ("lo", "up"):
        r = z[s]; fk.csv(f"out/{s}.csv", "x_c,y_c,cp,tau", [r["x"], r["y"], r["cp"], -r["wallShearStress"][:, 0] / Q])
    fk.meta(cells=z["cells"], mesh=z["mesh"], yplus_max=z["yp"], residuals=z["res"], residuals_all=[r["res"] for r in g], cl_last_500_range=z["dcl"], solver_version="HiSA 1.13 on OpenFOAM v2512")
