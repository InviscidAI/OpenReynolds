"""Sound from a point source scattered by a rigid sphere: axisymmetric Helmholtz FEM for the
scattered field, perfectly matched layer outside. Lengths in sphere radii, so k = mu."""
import sys; sys.path.insert(0, "..")
from concurrent.futures import ProcessPoolExecutor
import numpy as np, gmsh, fem, foamkit as fk
from scipy.special import spherical_jn, spherical_yn, eval_legendre
RHO, TH = 20.0, (0, 90, 150, 180)
MU = np.exp(np.arange(np.log(.5), np.log(47.5), .015))

def mesh(h, r1, r2):
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
    g = gmsh.model.geo
    pt = lambda x, y: g.addPoint(x, y, 0, h)
    O = pt(0, 0); P = {r: [pt(r, 0), pt(0, r), pt(-r, 0)] for r in (1, r1, r2)}
    arc = {r: [g.addCircleArc(P[r][0], O, P[r][1]), g.addCircleArc(P[r][1], O, P[r][2])] for r in P}
    Q = pt(-np.cos(np.pi / 6), .5)      # a node exactly at 150 degrees
    arc[1] = [arc[1][0], g.addCircleArc(P[1][1], O, Q), g.addCircleArc(Q, O, P[1][2])]
    for a, b in ((1, r1), (r1, r2)):
        e, w = g.addLine(P[a][0], P[b][0]), g.addLine(P[b][2], P[a][2])
        g.addPlaneSurface([g.addCurveLoop([e, *arc[b], w, *(-c for c in reversed(arc[a]))])])
    g.synchronize()
    gmsh.option.setNumber("Mesh.ElementOrder", 2); gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.option.setNumber("Mesh.MeshSizeMin", h)
    gmsh.model.mesh.generate(2)
    m = fem.Mesh(gmsh, {"s": arc[1]}); gmsh.finalize()
    return m

def inc(k, P):
    R = np.hypot(P[:, 0] - RHO, P[:, 1])
    return np.exp(1j * k * (R - RHO)) / R, R

def field(args):
    m, k, r1, r2 = args
    r = np.hypot(*m.x.T)
    s = 8 / k * (np.clip((r - r1) / (r2 - r1), 0, 1)) ** 2
    x = m.x * ((r + 1j * s) / r)[:, None]
    K, M = fem.assemble(m, x, axi=True)
    def load(P, T):                     # d(incident)/dr on the sphere
        p, R = inc(k, P)
        dRdr = (P[:, 0] * (P[:, 0] - RHO) + P[:, 1] ** 2) / R / np.hypot(*P.T)
        return p * (1j * k - 1 / R) * dRdr
    p = fem.solve(K - k * k * M, fem.edge_load(m, "s", load, True))
    out = []
    for t in TH:
        q = np.array([np.cos(np.radians(t)), np.sin(np.radians(t))])
        i = np.argmin(np.hypot(*(m.x - q).T))
        out.append((p[i] + inc(k, m.x[i:i + 1])[0][0]) * RHO)
    return out

def exact(k, t):
    """Series for a point source and a rigid sphere; used only to check the solver."""
    n = np.arange(int(k) + 30); z = k * RHO
    h = spherical_jn(n, z) + 1j * spherical_yn(n, z)
    dh = spherical_jn(n, k, True) + 1j * spherical_yn(n, k, True)
    with np.errstate(all="ignore"):
        s = (2 * n + 1) * eval_legendre(n, np.cos(np.radians(t))) * h / dh
    s = s[np.isfinite(s)]
    return -RHO / k * s.sum() * np.exp(-1j * z)

if __name__ == "__main__":
    grid = []
    for f in (2.0, 1.4, 1.0):
        lo, hi = mesh(.06 * f, 1.5, 4.0), mesh(.02 * f, 1.5, 1.9)
        jobs = [(lo, k, 1.5, 4.0) if k < 4 else (hi, k, 1.5, 1.9) for k in MU]
        with ProcessPoolExecutor(fk.CORES) as ex:
            H = np.abs(np.array(list(ex.map(field, jobs, chunksize=8))))
        i = np.argmin(abs(MU - 40))
        grid.append((len(hi.tri), *(20 * np.log10(H[i]))))
        print(grid[-1], flush=True)
    E = np.array([[abs(exact(k, t)) for t in TH] for k in MU])
    err = np.abs(20 * np.log10(H / E))
    fk.csv("out/hrtf.csv", "mu," + ",".join(f"H{t}" for t in TH), [MU, *H.T])
    fk.csv("out/grid.csv", "elements," + ",".join(f"db{t}_at_mu40" for t in TH), np.array(grid).T)
    fk.meta(cells=int(len(hi.tri)), max_error_vs_series_db=float(err.max()), rms_error_vs_series_db=float(np.sqrt((err**2).mean())), solver_version="scipy sparse LU, gmsh P2 triangles")
