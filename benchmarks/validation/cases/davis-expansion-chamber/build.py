"""Axisymmetric Helmholtz FEM of the single-expansion-chamber mufflers, anechoic tailpipe."""
import sys; sys.path.insert(0, "..")
import numpy as np, gmsh, fem, foamkit as fk
IN, C = 0.0254, 1140 * 0.3048            # the report's own sound speed, 1,140 ft/s
A = 1.5 * IN                             # 3-inch pipe
MUF = {1: (4, 24), 2: (16, 24), 3: (36, 24), 4: (64, 24), 5: (16, 6), 6: (16, 12), 7: (16, 48)}   # area ratio, length (in)
LP = 6 * IN                              # pipe kept each side: evanescent modes die, plane wave remains
FREQ = np.arange(4, 712, 4.0)

def mesh(mr, length, h):
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
    R, L = A * np.sqrt(mr), length * IN
    g = gmsh.model.geo
    P = [g.addPoint(x, r, 0, hh) for x, r, hh in ((-LP, 0, h), (-LP, A, h), (0, A, h / 8), (0, R, h), (L, R, h), (L, A, h / 8), (L + LP, A, h), (L + LP, 0, h))]
    n = len(P); Ln = [g.addLine(P[i], P[(i + 1) % n]) for i in range(n)]
    g.addPlaneSurface([g.addCurveLoop(Ln)]); g.synchronize()
    gmsh.option.setNumber("Mesh.ElementOrder", 2); gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.model.mesh.generate(2)
    m = fem.Mesh(gmsh, {"in": [Ln[0]], "out": [Ln[6]]}); gmsh.finalize()
    return m

def run(mr, length, h, freqs):
    m = mesh(mr, length, h)
    K, M = fem.assemble(m, axi=True)
    Bi, Bo = fem.edge_mass(m, "in", True), fem.edge_mass(m, "out", True)
    f1 = fem.edge_load(m, "in", lambda P, T: np.ones(len(P)), True)
    area = A * A / 2
    out = []
    for f in freqs:
        k = 2 * np.pi * f / C
        p = fem.solve(K - k * k * M - 1j * k * (Bi + Bo), -2j * k * f1)
        mean = lambda B: np.ones(len(p)) @ (B @ p) / area
        out.append((abs(mean(Bi) - 1), abs(mean(Bo))))
    R, T = np.array(out).T
    return len(m.tri), R, T

rows, grid, energy = [], [], 0.0
for muf, (mr, length) in MUF.items():
    for h in (1.0, .5, .25):
        ne, R, T = run(mr, length, h * IN, FREQ)
        tl = -20 * np.log10(T)
        energy = max(energy, np.abs(R**2 + T**2 - 1).max())
        grid.append((muf, ne, tl.max(), tl[np.argmin(abs(FREQ - 640))]))
        print(muf, h, ne, tl.max(), flush=True)
    rows.append(np.column_stack([np.full(len(FREQ), muf), FREQ, tl, R, T]))
fk.csv("out/tl.csv", "muffler,f_hz,tl_db,R,T", np.vstack(rows).T)
fk.csv("out/grid.csv", "muffler,elements,tl_max,tl_640", np.array(grid).T)
fk.meta(cells=int(max(g[1] for g in grid)), energy_balance_error=float(energy), solver_version="scipy sparse LU, gmsh P2 triangles")
