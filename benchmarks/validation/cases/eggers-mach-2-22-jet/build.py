from comp import *
RE, TT, PA = 0.5035 * 0.0254, 525 / 1.8, 14.7 * 6894.757
PT = PA / 0.09064
MJ = np.sqrt(5 * (0.09064 ** (-2 / 7) - 1)); TJ = TT / (1 + 0.2 * MJ**2); UJ = MJ * np.sqrt(GAM * R * TJ)
UC = 0.01 * np.sqrt(GAM * R * TT)
ITER = int(os.environ.get("ITER", 8000))
inner, outer = np.loadtxt("inner.csv", delimiter=",", skiprows=1), np.loadtxt("outer.csv", delimiter=",", skiprows=1)
lip = outer[-1, 1]

def run(a):
    f, prev = a
    blocks = jet_blocks(inner, outer, -9.13, 60.0, 180.0, f, hw=6e-5, nxin=100, grow=0.025, nx=200, nE=20)
    n = write_mesh([(X * RE, Y * RE, t) for X, Y, t in blocks], wedge=True)
    ctr = centres(blocks)
    xa, ya = ctr[0]
    ua, pa, ta = nozzle_1d(xa, np.interp(xa, inner[:, 0], inner[:, 1]) ** 2, inner[np.argmin(inner[:, 1]), 0], PT, TT)
    xf, yf = ctr[2]; core = yf < 1
    u0 = np.r_[ua * np.clip((np.interp(xa, inner[:, 0], inner[:, 1]) - ya) / 0.1, 0, 1) ** (1 / 7), 0 * ctr[1][0] + UC, np.where(core, UJ * np.clip((1 - yf) / 0.1, 0, 1) ** (1 / 7), UC)]
    init = {"U": nonuniform(np.c_[u0, 0 * u0, 0 * u0]), "p": nonuniform(np.r_[pa, 0 * ctr[1][0] + PA, 0 * xf + PA]),
            "T": nonuniform(np.r_[ta, 0 * ctr[1][0] + TT, np.where(core, TJ, TT)])}
    if prev: init = prolong(prev, blocks)
    nu = mu_s(TT) / (PA / R / TT)
    k, om = turb_in(UJ * 0.1, 0.01, 10, nu / 10); kc, oc = turb_in(UC, 0.01, 1, nu)
    fb = far((UC, 0), PA, TT, kc, oc)
    fields((UC, 0), PA, TT, kc, oc, {"inlet": far((0, 0), PT, TT, k, om, "PressureInletOutlet"), "far": fb, "outlet": far((UC, 0), PA, TT, kc, oc, "PressureInletOutlet"),
        "wall_nozzle": wall(om=1e8), "wall_outer": wall(om=1e6), "wall_base": wall(om=1e7)}, WEDGE, init)
    hisa_case(ITER, co=30, co0=1, write_every=ITER // 2)
    monitor([(v * RE, 0.02 * RE, 0) for v in (25, 50, 100, 140)], "U")
    two_stage(*((ITER // 10, ITER - ITER // 10) if prev is None else (100, int(ITER * 0.65))), 12)
    H = history("U")
    ln = {f"u{i}": ((v * RE + (1e-5 if v == 0 else 0), 1e-5, 0), (v * RE + (1e-5 if v == 0 else 0), 25 * RE, 0)) for i, v in enumerate(XS)}
    ln["cl"] = ((1e-5, 1e-5, 0), (150 * RE, 1e-5, 0))
    L = lines("prof", ln, ["U", "p"], n=1500, axis="xyz")
    return dict(cells=n, shapes=shapes(blocks), H=H, L=L, yp=float(patch("wall_nozzle")["yPlus"].max()), res=residuals(), mesh=mesh_note())

XS = (0, 11.03, 26.93, 51.96, 98.89, 121.30)
if __name__ == "__main__":
    fs = [float(v) for v in os.environ.get("GRIDS", "0.5,0.7,1.0").split(",")]
    g = in_turn(run, fs); z = g[-1]
    at = lambda r, x: np.interp(x, r["L"]["cl"][:, 0] / RE, r["L"]["cl"][:, 3] / UJ)
    fk.csv("out/grid.csv", "cells,u_x25,u_x50,u_x100", [[r["cells"] for r in g]] + [[at(r, x) for r in g] for x in (25, 50, 100)])
    c = z["L"]["cl"]; fk.csv("out/cl.csv", "x_re,u,p", [c[:, 0] / RE, c[:, 3] / UJ, c[:, 6] / PA])
    for i in range(len(XS)):
        c = z["L"][f"u{i}"]; fk.csv(f"out/u{i}.csv", "r_re,u", [c[:, 1] / RE, c[:, 3] / UJ])
    for r, fct in zip(g, fs): fk.csv(f"out/history_{fct}.csv", "it,u1,u2,u3,u4", list(r["H"].T))
    fk.meta(cells=z["cells"], mesh=z["mesh"], yplus_nozzle=z["yp"], residuals=z["res"], residuals_all=[r["res"] for r in g], Uj=UJ, solver_version="HiSA 1.13 on OpenFOAM v2512")
