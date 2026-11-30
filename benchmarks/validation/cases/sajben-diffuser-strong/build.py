from comp import *
CASE_R = 0.72
H, P0, T0 = 0.044, 135000.0, 300.0   # throat height 44 mm; 19.58 psia
lo, up = np.loadtxt("lower.pts") * 1 / 1.7322, np.loadtxt("upper.pts") / 1.7322

def run(f):
    from scipy.interpolate import PchipInterpolator
    nx, ny = int(260 * f), int(110 * f)
    xx = np.linspace(up[0, 0], up[-1, 0], 4000)
    dens = 1 + 5 / (1 + ((xx - 1.4) / 1.3) ** 4)     # cells gathered at the shock
    x = spaced(nx, xx, dens)
    top = PchipInterpolator(up[:, 0], up[:, 1])(x)
    X = np.repeat(x[:, None], ny + 1, 1); Y = np.empty_like(X)
    h0 = 5.0e-5 / f                                   # 2.2 um: y+ below 1
    for i in range(nx + 1):
        Y[i] = both(ny, h0, h0, top[i])
    n = write_mesh([(X * H, Y * H, {"i0": "inlet", "i1": "outlet", "j0": "wall_bottom", "j1": "wall_top"})], dz=0.01)
    Uin = 150.0
    k, om = turb_in(Uin, 0.01, 10, 1.6e-5 / 1.4)
    pe = CASE_R * P0
    Tin = T0 - Uin**2 / 2 / CP
    bc = {"inlet": far((0, 0), P0, T0, k, om, "PressureInletOutlet"), "outlet": far((0, 0), pe, T0, k, om, "PressureInletOutlet"),
          "wall_bottom": wall(om=1e7), "wall_top": wall(om=1e7)}
    fields((Uin, 0), pe, Tin, k, om, bc, PLANE)
    hisa_case(int(ITER), co=50)
    fk.solve("hisa", parallel=False)
    b, t = patch("wall_bottom"), patch("wall_top")
    s = np.interp(np.linspace(0, 4, 2000), t["x"] / H, t["p"] / P0)
    xs = np.linspace(0, 4, 2000)[np.argmin(s)]
    ln = {f"u{i}": ((v * H, 1e-7, 0), (v * H, np.interp(v, x, top) * H - 1e-7, 0)) for i, v in enumerate((2.882, 4.611, 6.340, 7.493))}
    L = lines("prof", ln, ["U"], n=600, axis="y")
    M = lines("flux", {"in": ((-4.0 * H, 1e-7, 0), (-4.0 * H, 1.411 * H, 0)), "out": ((8.6 * H, 1e-7, 0), (8.6 * H, 1.5 * H, 0))}, ["U", "p", "T"], n=3000, axis="y")
    mf = {k2: float(np.trapezoid(np.nan_to_num(a[:, 4] / R / a[:, 5] * a[:, 1]), a[:, 0])) for k2, a in M.items()}
    return dict(cells=n, xs=float(xs), b=b, t=t, L=L, mf=mf, yp=float(max(b["yPlus"].max(), t["yPlus"].max())), res=residuals(), ok=mesh_note(),
                sep=[float(t["x"][i] / H) for i in range(len(t["x"]) - 1) if t["wallShearStress"][i, 0] * t["wallShearStress"][i + 1, 0] < 0])

ITER = float(os.environ.get("ITER", 6000))
if __name__ == "__main__":
    fs = [float(v) for v in os.environ.get("GRIDS", "0.5,0.7,1.0").split(",")]
    g = side_by_side(run, fs)
    z = g[-1]
    fk.csv("out/grid.csv", "cells,xshock_H,psi4", [[r["cells"] for r in g], [r["xs"] for r in g], [np.interp(4, r["t"]["x"] / H, r["t"]["p"] / P0) for r in g]])
    for r, fct in zip(g, fs):
        fk.csv(f"out/wall_{fct}.csv", "x_H,top", [r["t"]["x"] / H, r["t"]["p"] / P0])
    fk.csv("out/top.csv", "x_H,p,tau", [z["t"]["x"] / H, z["t"]["p"] / P0, -z["t"]["wallShearStress"][:, 0]])
    fk.csv("out/bottom.csv", "x_H,p,tau", [z["b"]["x"] / H, z["b"]["p"] / P0, -z["b"]["wallShearStress"][:, 0]])
    for k2, a in z["L"].items():
        fk.csv(f"out/{k2}.csv", "y_Hloc,U", [a[:, 0] / a[-1, 0], a[:, 1]])
    fk.meta(cells=z["cells"], mesh=z["ok"], yplus_max=z["yp"], mass_in_out=[z["mf"], (z["mf"]["out"] / z["mf"]["in"] - 1) * 100], residuals=z["res"], tau_sign_changes_top=z["sep"], solver_version="HiSA 1.13 on OpenFOAM v2512")
