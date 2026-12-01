"""Radiation from the open end of a thick-walled pipe: axisymmetric Helmholtz FEM, PML outside."""
import sys; sys.path.insert(0, "..")
import numpy as np, gmsh, fem, foamkit as fk
A, B, C = 0.028, 0.035, 343.0              # bore radius (equal area), outer radius, m; sound speed at 20 C
LI, X1, R1, D = 5 * A, 4 * A, 5 * A, 4 * A  # pipe kept inside, box ahead, box radius, layer thickness
FREQ = np.r_[np.arange(60, 2651, 30.0), 210.0 * np.arange(1, 13)]; FREQ = np.unique(FREQ)

def mesh(h, outer=B):
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
    g = gmsh.model.geo; f = h / 6
    P = [g.addPoint(x, y, 0, s) for x, y, s in ((-LI, 0, h), (X1 + D, 0, h), (X1 + D, R1 + D, h), (-LI - D, R1 + D, h), (-LI - D, outer, h), (0, outer, f), (0, A, f), (-LI, A, h))]
    Ln = [g.addLine(P[i], P[(i + 1) % 8]) for i in range(8)]
    g.addPlaneSurface([g.addCurveLoop(Ln)]); g.synchronize()
    gmsh.option.setNumber("Mesh.ElementOrder", 2); gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.model.mesh.generate(2)
    m = fem.Mesh(gmsh, {"in": [Ln[7]]}); gmsh.finalize()
    return m

def run(m, freqs):
    Bi = fem.edge_mass(m, "in", True); f1 = fem.edge_load(m, "in", lambda P, T: np.ones(len(P)), True)
    out = []
    for fr in freqs:
        k = 2 * np.pi * fr / C
        S = 6 / k
        x = m.x.astype(complex)
        back = np.where(m.x[:, 1] > A * 1.0001, np.clip((-LI - m.x[:, 0]) / D, 0, 1), 0)
        x[:, 0] += 1j * S * (np.clip((m.x[:, 0] - X1) / D, 0, 1) ** 2 - back ** 2)
        x[:, 1] += 1j * S * np.clip((m.x[:, 1] - R1) / D, 0, 1) ** 2
        K, M = fem.assemble(m, x, axi=True)
        p = fem.solve(K - k * k * M - 1j * k * Bi, -2j * k * f1)
        Rin = np.ones(len(p)) @ (Bi @ p) / (A * A / 2) - 1
        R = Rin * np.exp(-2j * k * LI)         # referred to the open end
        out.append((abs(R), np.angle(-R) / (2 * k * A)))
    return np.array(out)

grid = []
for h in (.6 * A, .4 * A, .25 * A):
    m = mesh(h); r = run(m, FREQ)
    i = [np.argmin(abs(FREQ - f)) for f in (210, 2520)]
    grid.append((len(m.tri), r[i[0], 1], r[i[1], 0])); print(grid[-1], flush=True)
thin = run(mesh(.25 * A, A * 1.004), [60.0, 210.0])       # nearly no wall: Levine and Schwinger's 0.6133 is the check
print("thin wall", thin)
fk.csv("out/pipe.csv", "f_hz,R_abs,l_over_a", [FREQ, *r.T])
fk.csv("out/grid.csv", "elements,l_over_a_210,R_2520", np.array(grid).T)
fk.meta(cells=int(len(m.tri)), thin_wall_end_correction_60Hz=float(thin[0, 1]), solver_version="scipy sparse LU, gmsh P2 triangles")
