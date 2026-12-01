"""Sphere held at the middle of the box, walls and lids moving past it (the sphere's own frame), quarter domain.
Steady laminar flow at a guessed speed; the speed is corrected until drag balances the submerged weight."""
import sys; sys.path.insert(0, "..")
import re
import numpy as np, foamkit as fk
n, case = int(sys.argv[1]), int(sys.argv[2])
row = [r for r in np.genfromtxt("reference/table.csv", delimiter=",", skip_header=3) if int(r[0]) == case][0]
rho, mu, uinf = row[1], row[2], row[3]
R, A, W, HH = 7.5e-3, 18e-3, 50e-3, 80e-3
nu = mu / rho
WEIGHT = (1120 - rho) * 9.81 * 4 / 3 * np.pi * R**3
# vertices: sphere, cube of half-side A, then the box. Quarter: x >= 0, y >= 0.
P, idx = [], {}
def v(x, y, z):
    k = (round(x, 9), round(y, 9), round(z, 9))
    if k not in idx:
        idx[k] = len(P); P.append((x, y, z))
    return idx[k]
def sph(x, y, z):
    d = R / np.sqrt(x*x + y*y + z*z); return v(x*d, y*d, z*d)
cu = {(i, j, k): v(i*A, j*A, k*A) for i in (0, 1) for j in (0, 1) for k in (-1, 1)}
sp = {q: sph(*q) for q in cu}
m = n                                # cells along half an edge of the cube
nr = int(2.0 * n); gr = 6.0          # radial
xs, ys, zs = [0, A, W], [0, A, W], [-HH, -A, A, HH]
nx = [m, int(1.2 * n)]; nz = [int(2 * n), 2 * m, int(2 * n)]
gx, gz = 3.0, 4.0
bl, quads = [], []
def blk(a, b, c, d, e, f, g, h, cells, gr_):
    bl.append(f"hex ({a} {b} {c} {d} {e} {f} {g} {h}) ({cells[0]} {cells[1]} {cells[2]}) simpleGrading ({gr_[0]} {gr_[1]} {gr_[2]})")
s, c = sp, cu
# radial blocks: +x (y, z, r), +y, +z, -z ; local third direction is outward
blk(s[1,0,-1], s[1,1,-1], s[1,1,1], s[1,0,1], c[1,0,-1], c[1,1,-1], c[1,1,1], c[1,0,1], (m, 2*m, nr), (1, 1, gr))
blk(s[1,1,-1], s[0,1,-1], s[0,1,1], s[1,1,1], c[1,1,-1], c[0,1,-1], c[0,1,1], c[1,1,1], (m, 2*m, nr), (1, 1, gr))
blk(s[0,0,1], s[1,0,1], s[1,1,1], s[0,1,1], c[0,0,1], c[1,0,1], c[1,1,1], c[0,1,1], (m, m, nr), (1, 1, gr))
blk(s[1,0,-1], s[0,0,-1], s[0,1,-1], s[1,1,-1], c[1,0,-1], c[0,0,-1], c[0,1,-1], c[1,1,-1], (m, m, nr), (1, 1, gr))
sphere = [(s[1,0,-1], s[1,1,-1], s[1,1,1], s[1,0,1]), (s[1,1,-1], s[0,1,-1], s[0,1,1], s[1,1,1]), (s[0,0,1], s[1,0,1], s[1,1,1], s[0,1,1]), (s[1,0,-1], s[0,0,-1], s[0,1,-1], s[1,1,-1])]
symx = [(s[0,1,-1], s[0,1,1], c[0,1,1], c[0,1,-1]), (s[0,0,1], s[0,1,1], c[0,1,1], c[0,0,1]), (s[0,0,-1], s[0,1,-1], c[0,1,-1], c[0,0,-1])]
symy = [(s[1,0,-1], s[1,0,1], c[1,0,1], c[1,0,-1]), (s[0,0,1], s[1,0,1], c[1,0,1], c[0,0,1]), (s[0,0,-1], s[1,0,-1], c[1,0,-1], c[0,0,-1])]
wall, bot, top = [], [], []
for i in range(2):
    for j in range(2):
        for k in range(3):
            if (i, j, k) == (0, 0, 1):
                continue
            q = [v(xs[i+a], ys[j+b], zs[k+d]) for d in (0, 1) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
            blk(*q, (nx[i], nx[j], nz[k]), (gx if i else 1, gx if j else 1, (1/gz, 1, gz)[k]))
            if i == 0: symx.append((q[0], q[3], q[7], q[4]))
            if j == 0: symy.append((q[0], q[1], q[5], q[4]))
            if i == 1: wall.append((q[1], q[2], q[6], q[5]))
            if j == 1: wall.append((q[3], q[2], q[6], q[7]))
            if k == 0: bot.append(tuple(q[:4]))
            if k == 2: top.append(tuple(q[4:]))
edges = []
def arc(a, b):
    p = np.array(P[a]) + np.array(P[b]); p *= R / np.linalg.norm(p)
    edges.append("arc %d %d (%.10g %.10g %.10g)" % (a, b, *p))
for k in (-1, 1):
    for a, b in (((0, 0), (1, 0)), ((0, 0), (0, 1)), ((1, 0), (1, 1)), ((0, 1), (1, 1))):
        arc(s[a + (k,)], s[b + (k,)])
for a in ((1, 0), (0, 1), (1, 1)):
    arc(s[a + (-1,)], s[a + (1,)])
fc = lambda L: " ".join("(%d %d %d %d)" % t for t in L)
proj = "geometry { ball { type sphere; origin (0 0 0); radius %g; } }" % R
pf = " ".join(f"project ({a} {b} {d} {e}) ball" for a, b, d, e in sphere)
fk.write("system/blockMeshDict", f"""scale 1; {proj}
vertices ({' '.join('(%.12g %.12g %.12g)' % p for p in P)});
blocks ({chr(10).join(bl)});
edges ({chr(10).join(edges)});
faces ({pf});
boundary ( sphere {{ type wall; faces ({fc(sphere)}); }} symx {{ type symmetryPlane; faces ({fc(symx)}); }} symy {{ type symmetryPlane; faces ({fc(symy)}); }}
 wall {{ type wall; faces ({fc(wall)}); }} bottom {{ type patch; faces ({fc(bot)}); }} top {{ type patch; faces ({fc(top)}); }} ); mergePatchPairs ();""")
fk.turbulence("laminar"); fk.transport(nu); fk.steady(tol=1e-6, nonorth=1, rU=0.9)
fk.control("simpleFoam", 600, functions=f"f {{ type forces; libs (forces); patches (sphere); rho rhoInf; rhoInf {rho}; CofR (0 0 0); writeControl timeStep; writeInterval 1; log no; }}")
fk.sh("blockMesh", "log.blockMesh")
nc = fk.cells()
def drag(u):
    fk.sh("rm -rf [1-9]* postProcessing")
    w = f"type fixedValue; value uniform (0 0 {u:.8g});"          # the box rises past the sphere
    fk.field("0/U", "[0 1 -1 0 0 0 0]", f"uniform (0 0 {u:.8g})", {"sphere": "type noSlip;", "wall": w, "bottom": w, "top": f"type fixedValue; value uniform (0 0 {u:.8g});", '"sym."': "type symmetryPlane;"}, vector=True)
    fk.field("0/p", "[0 2 -2 0 0 0 0]", "uniform 0", {'"(sphere|wall|bottom|top)"': "type zeroGradient;", '"sym."': "type symmetryPlane;"})
    fk.solve("simpleFoam", parallel=False)
    from pathlib import Path
    L = [l for l in next(Path("postProcessing/f").rglob("force.dat")).read_text().splitlines() if not l.startswith("#")]
    t = [float(x) for x in re.findall(r"[-+\d.eE]+", L[-1])]
    return 4 * t[3], len(L)
u0, u1 = 0.85 * uinf, 0.95 * uinf
(f0, _), (f1, _) = drag(u0), drag(u1)
for it in range(6):
    u = u1 + (WEIGHT - f1) * (u1 - u0) / (f1 - f0)
    u0, f0 = u1, f1
    u1 = u; f1, nit = drag(u)
    print(u1, f1, WEIGHT, flush=True)
    if abs(f1 / WEIGHT - 1) < 2e-4:
        break
from pathlib import Path
Path("out").mkdir(exist_ok=True)
Path("out/row.csv").write_text(f"{n},{nc},{case},{u1:.7g},{u1*2*R/nu:.6g},{f1:.7g},{WEIGHT:.7g},{nit}\n")
L = fk.sample_lines("prof", {"ax": ((0, 0, R * 1.0001), (0, 0, HH * .999))}, ["U"], n=200, axis="z")["ax"]
fk.csv("out/wake.csv", "z_mm,w_ms", [L[:, 0] * 1e3, L[:, 3]])
fk.meta(cells=int(nc), mesh_ok=fk.mesh_ok(), residuals=fk.final_residuals("log.simpleFoam"), solver_version="OpenFOAM v2512")
