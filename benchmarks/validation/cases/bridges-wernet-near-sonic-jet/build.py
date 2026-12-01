from comp import *
RJ, T0, PA = 0.0254, 530 / 1.8, 101325.0
PT, TT = 1.861 * PA, T0
aref = np.sqrt(GAM * R * T0); UC = 0.01 * aref
MJ = np.sqrt(5 * (1.861 ** (2 / 7) - 1)); TJ = TT / (1 + 0.2 * MJ**2); UJ = MJ * np.sqrt(GAM * R * TJ)
ITER = int(os.environ.get("ITER", 8000))
inner, outer = np.loadtxt("inner.csv", delimiter=",", skiprows=1), np.loadtxt("outer.csv", delimiter=",", skiprows=1)

def run(a):
    f, prev = a
    blocks = jet_blocks(inner, outer, -12.0, 50.0, 80.0, f)
    n = write_mesh([(X * RJ, Y * RJ, t) for X, Y, t in blocks], wedge=True)
    ctr = centres(blocks)
    xa, ya = ctr[0]
    ua, pa, ta = nozzle_1d(np.minimum(xa, -1e-9), np.interp(xa, inner[:, 0], inner[:, 1]) ** 2 * 1.0003, 0.0, PT, TT)
    xf, yf = ctr[2]; core = yf < 1
    u0 = np.r_[ua * np.clip((np.interp(xa, inner[:, 0], inner[:, 1]) - ya) / 0.1, 0, 1) ** (1 / 7), 0 * ctr[1][0] + UC, np.where(core, UJ * np.clip((1 - yf) / 0.1, 0, 1) ** (1 / 7), UC)]
    init = {"U": nonuniform(np.c_[u0, 0 * u0, 0 * u0]), "p": nonuniform(np.r_[pa, 0 * ctr[1][0] + PA, 0 * xf + PA]),
            "T": nonuniform(np.r_[ta, 0 * ctr[1][0] + T0, np.where(core, TJ, T0)])}
    if prev: init = prolong(prev, blocks)
    nu = mu_s(T0) / (PA / R / T0)
    k, om = turb_in(UJ * 0.2, 0.01, 10, nu); kc, oc = turb_in(UC, 0.01, 1, nu)
    fb = far((UC, 0), PA, T0, kc, oc)
    fields((UC, 0), PA, T0, kc, oc, {"inlet": far((0, 0), PT, TT, k, om, "PressureInletOutlet"), "far": fb, "outlet": far((UC, 0), PA, T0, kc, oc, "PressureInletOutlet"),
        "wall_nozzle": wall(om=1e7), "wall_outer": wall(om=1e6), "wall_base": wall(om=1e7)}, WEDGE, init)
    hisa_case(ITER, co=50, co0=1, write_every=ITER // 2)
    monitor([(v * RJ, 0.02 * RJ, 0) for v in (10, 20, 30, 40)], "U")
    two_stage(*((ITER // 10, ITER - ITER // 10) if prev is None else (100, int(ITER * 0.65))), 40)
    H = history("U")
    ln = {f"u{i}": ((v * 2 * RJ, 1e-5, 0), (v * 2 * RJ, 6 * RJ, 0)) for i, v in enumerate(XS)}
    ln["cl"] = ((1e-4, 1e-5, 0), (30 * 2 * RJ, 1e-5, 0)); ln["exit"] = ((1e-5, 1e-5, 0), (1e-5, RJ, 0))
    L = lines("prof", ln, ["U", "k"], n=1000, axis="xyz")
    return dict(cells=n, shapes=shapes(blocks), H=H, L=L, yp=float(patch("wall_nozzle")["yPlus"].max()), res=residuals(), mesh=mesh_note(), uexit=float(L["exit"][0, 3]))

XS = (2, 5, 10, 15, 20)
if __name__ == "__main__":
    fs = [float(v) for v in os.environ.get("GRIDS", "0.5,0.7,1.0").split(",")]
    g = in_turn(run, fs); z = g[-1]
    at = lambda r, x: np.interp(x, r["L"]["cl"][:, 0] / 2 / RJ, r["L"]["cl"][:, 3] / UJ)
    fk.csv("out/grid.csv", "cells,u_x5,u_x10,u_x15,u_x20", [[r["cells"] for r in g]] + [[at(r, x) for r in g] for x in (5, 10, 15, 20)])
    c = z["L"]["cl"]; fk.csv("out/cl.csv", "x_D,u,k", [c[:, 0] / 2 / RJ, c[:, 3] / UJ, c[:, 6] / UJ**2])
    for i in range(len(XS)):
        c = z["L"][f"u{i}"]; fk.csv(f"out/u{i}.csv", "y_D,u,k", [c[:, 1] / 2 / RJ, c[:, 3] / UJ, c[:, 6] / UJ**2])
    for r, fct in zip(g, fs): fk.csv(f"out/history_{fct}.csv", "it,u1,u2,u3,u4", list(r["H"].T))
    fk.meta(cells=z["cells"], mesh=z["mesh"], yplus_nozzle=z["yp"], residuals=z["res"], residuals_all=[r["res"] for r in g], Uj=UJ, u_exit_axis=z["uexit"], solver_version="HiSA 1.13 on OpenFOAM v2512")
