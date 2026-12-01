"""Plane wave on three rows of nine rigid cylinders: 2D Helmholtz FEM for the scattered
field over the half domain y > 0 (symmetry), perfectly matched layer outside."""
import sys; sys.path.insert(0, "..")
from concurrent.futures import ProcessPoolExecutor
import numpy as np, gmsh, fem, foamkit as fk
A, C = 0.11, 340.0                          # lattice; sound speed implied by the figure's own a/lambda axis
X0, X1, Y1, D = -.30, .52, .68, .22         # inner box and layer thickness
FREQ = np.arange(150, 2901, 10.0)
CYL = [(i * A, j * A) for i in range(3) for j in range(5)]   # upper half of 9 per row

def mesh(dia, h):
    """Wave from the left. Microphones on the axis: 10 cm in front of and behind the cylinder surfaces, and 1.5 cm nearer."""
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
    r = dia / 2
    mics = {"t": 2 * A + r + .10, "t_centre": 2 * A + .10, "far": -r - .10, "near": -r - .085}
    g = gmsh.model.occ
    box = g.addRectangle(X0 - D, 0, 0, X1 - X0 + 2 * D, Y1 + D)
    g.cut([(2, box)], [(2, g.addDisk(x, y, 0, r, r)) for x, y in CYL])
    g.synchronize()
    pts = [g.addPoint(x, 0, 0) for x in mics.values()]
    g.fragment(gmsh.model.getEntities(2), [(0, p) for p in pts]); g.synchronize()
    cyl = []
    for d, t in gmsh.model.getEntities(1):
        x, y, _ = g.getCenterOfMass(1, t)
        if gmsh.model.getType(1, t) != "Line":
            cyl.append(t)
    gmsh.option.setNumber("Mesh.ElementOrder", 2); gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 24)
    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.optimize("HighOrderElastic")
    m = fem.Mesh(gmsh, {"s": cyl}); gmsh.finalize()
    idx = {k: int(np.argmin(np.hypot(m.x[:, 0] - x, m.x[:, 1]))) for k, x in mics.items()}
    # which cylinder each boundary line belongs to, for the outward normal
    return m, idx, mics

def solve(a):
    m, idx, mics, f = a
    k = 2 * np.pi * f / C
    x = m.x.astype(complex)
    S = 8 / k
    x[:, 0] += 1j * S * (np.clip((m.x[:, 0] - X1) / D, 0, 1) ** 2 - np.clip((X0 - m.x[:, 0]) / D, 0, 1) ** 2)
    x[:, 1] += 1j * S * np.clip((m.x[:, 1] - Y1) / D, 0, 1) ** 2
    K, M = fem.assemble(m, x)
    c = np.array(CYL)
    def load(P, T):                        # d(exp(ikx))/dr on each cylinder
        j = np.argmin(np.hypot(P[:, None, 0] - c[None, :, 0], P[:, None, 1] - c[None, :, 1]), axis=1)
        n = (P - c[j]); n /= np.hypot(*n.T)[:, None]
        return 1j * k * n[:, 0] * np.exp(1j * k * P[:, 0])
    p = fem.solve(K - k * k * M, fem.edge_load(m, "s", load))
    tot = {q: p[i] + np.exp(1j * k * m.x[i, 0]) for q, i in idx.items()}
    # two-microphone reflection, distances to the barrier face as in the paper
    H, dd = tot["near"] / tot["far"], mics["near"] - mics["far"]
    R = abs((H - np.exp(1j * k * dd)) / (np.exp(-1j * k * dd) - H)) ** 2
    return abs(tot["t"]) ** 2, R, abs(tot["t_centre"]) ** 2

if __name__ == "__main__":
    grid = []
    for s, dia in ((1, .04), (2, .02)):
        for h in (.036, .025, .017):
            m, idx, mics = mesh(dia, h)
            with ProcessPoolExecutor(fk.CORES) as ex:
                r = np.array(list(ex.map(solve, [(m, idx, mics, f) for f in FREQ], chunksize=8)))
            grid.append((s, len(m.tri), r[:, 0].min(), FREQ[r[:, 0].argmin()])); print(grid[-1], flush=True)
        fk.csv(f"out/sample{s}.csv", "f_hz,T,R,T_mic_from_centre", [FREQ, *r.T])
    fk.csv("out/grid.csv", "sample,elements,T_min,f_at_T_min", np.array(grid).T)
    fk.meta(cells=int(max(g[1] for g in grid)), solver_version="scipy sparse LU, gmsh P2 triangles")
