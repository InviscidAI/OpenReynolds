"""Bare airship hull, axisymmetric: the upper half of a C-grid about the hull's outline, swept as a 5 degree wedge. Length 1, speed 1."""
import airfoil as A, numpy as np, foamkit as fk
import os, shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
L_IN, SHIFT, HALF, VOL23 = 235.44, 1e-5, np.radians(2.5), (115 / 19.62**3) ** (2 / 3)
hull = np.loadtxt("hull.csv", delimiter=",", comments="#", skiprows=2)
X, R = hull[:, 0], hull[:, 1] / L_IN
xy = np.vstack([np.column_stack([X, -R])[::-1], np.column_stack([X, R])[1:]])
RES = (1.234e7, 1.522e7, 1.766e7)
H0, STN = 3.0e-6, {3: 0.317, 5: 0.508, 6: 0.590}

def mesh(f):
    n2 = lambda v: 2 * int(round(v * f / 2))
    na, nw, nj = n2(360), n2(60), n2(110)
    P = A.cgrid(A.surface(xy, na, 2e-3 / f, 1.2e-3 / f), nw, nj, H0 / f, far=20.0)
    if A.min_area(P) <= 0:
        raise SystemExit("folded grid")
    P = P[nw + na // 2:].copy()                       # nose axis line, hull upper side, wake axis
    P[:, :, 1] = np.maximum(P[:, :, 1], 0) + SHIFT     # the axis is a thin slip tube of radius 1e-5 length
    ni, nj1 = P.shape[:2]; nh = na // 2
    idx = np.arange(ni * nj1).reshape(ni, nj1); m = ni * nj1
    r = P[:, :, 1].ravel(); x = P[:, :, 0].ravel()
    pts = np.vstack([np.column_stack([x, r * np.cos(HALF), -r * np.sin(HALF)]), np.column_stack([x, r * np.cos(HALF), r * np.sin(HALF)])])
    cid = lambda i, j: i * (nj1 - 1) + j
    internal, b = [], {k: [] for k in ("hull", "axis", "far", "outlet")}
    quad = lambda a, c: (a, c, c + m, a + m)
    for i in range(ni - 1):
        for j in range(nj1 - 1):
            c = cid(i, j)
            # grid runs nose -> tail with j outward on the LEFT of the direction of travel, so (i,j),(i+1,j),(i+1,j+1),(i,j+1) is anticlockwise
            q = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
            if j < nj1 - 2: internal.append((c, cid(i, j + 1), quad(q[2], q[3])))
            else: b["far"].append((c, quad(q[2], q[3])))
            if i < ni - 2: internal.append((c, cid(i + 1, j), quad(q[1], q[2])))
            else: b["outlet"].append((c, quad(q[1], q[2])))
            if j == 0: b["hull" if i < nh else "axis"].append((c, quad(q[0], q[1])))
            if i == 0: b["axis"].append((c, quad(q[3], q[0])))
    internal.sort(key=lambda t: (t[0], t[1]))
    faces = [t[2] for t in internal]; owner = [t[0] for t in internal]; neigh = [t[1] for t in internal]; patches = []
    for k, typ in (("hull", "wall"), ("axis", "patch"), ("far", "patch"), ("outlet", "patch")):
        s = len(faces); e = sorted(b[k]); faces += [t[1] for t in e]; owner += [t[0] for t in e]; patches.append((k, typ, len(e), s))
    for k, o in (("front", 0), ("back", m)):
        s = len(faces)
        for i in range(ni - 1):
            for j in range(nj1 - 1):
                q = (idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1])
                faces.append(tuple(v + o for v in (q[::-1] if o == 0 else q))); owner.append(cid(i, j))
        patches.append((k, "wedge", (ni - 1) * (nj1 - 1), s))
    d = "constant/polyMesh/"; S = lambda it: f"{len(it)}\n(\n" + "\n".join(it) + "\n)\n"
    fk.write(d + "points", S(["(%.12g %.12g %.12g)" % tuple(p) for p in pts]), "vectorField")
    fk.write(d + "faces", S(["4(%d %d %d %d)" % tuple(t) for t in faces]), "faceList")
    fk.write(d + "owner", S([str(v) for v in owner]), "labelList"); fk.write(d + "neighbour", S([str(v) for v in neigh]), "labelList")
    fk.write(d + "boundary", S([f"{n} {{ type {t}; nFaces {k}; startFace {s}; }}" for n, t, k, s in patches]), "polyBoundaryMesh")

def setup(Re, iters):
    nu = 1 / Re; k = 1.5 * .003**2; om = k / (2 * nu)
    F, E = '"(far|outlet)"', {'"(front|back)"': "type wedge;", "axis": "type slip;"}
    io = lambda v: f"type inletOutlet; inletValue uniform {v:g}; value uniform {v:g};"
    fk.field("0/U", "[0 1 -1 0 0 0 0]", "uniform (1 0 0)", {F: "type freestreamVelocity; freestreamValue uniform (1 0 0); value uniform (1 0 0);", "hull": "type noSlip;", **E}, vector=True)
    fk.field("0/p", "[0 2 -2 0 0 0 0]", "uniform 0", {F: "type freestreamPressure; freestreamValue uniform 0; value uniform 0;", "hull": "type zeroGradient;", **E})
    fk.field("0/k", "[0 2 -2 0 0 0 0]", f"uniform {k:g}", {F: io(k), "hull": "type fixedValue; value uniform 1e-14;", **E})
    fk.field("0/omega", "[0 0 -1 0 0 0 0]", f"uniform {om:g}", {F: io(om), "hull": f"type omegaWallFunction; value uniform {om:g};", **E})
    fk.field("0/nut", "[0 2 -1 0 0 0 0]", "uniform 0", {F: f"type calculated; value uniform {nu:g};", "hull": "type nutLowReWallFunction; value uniform 0;", **E})
    fk.transport(nu); fk.turbulence("kOmegaSST"); fk.steady(tol=1e-8, rU=.85)
    fk.control("simpleFoam", iters, functions=f"fc {{ type forceCoeffs; libs (forces); patches (hull); rho rhoInf; rhoInf 1; log false; liftDir (0 1 0); dragDir (1 0 0); pitchAxis (0 0 1); CofR (0 0 0); magUInf 1; lRef 1; Aref {VOL23 * 2 * HALF / (2 * np.pi):.10g}; }}\n ff {{ type forces; libs (forces); patches (hull); rho rhoInf; rhoInf 1; log false; CofR (0 0 0); }}")

def one(job):
    tag, f, Re = job
    root = Path(f"run_{tag}"); shutil.rmtree(root, ignore_errors=True); root.mkdir(); os.chdir(root)
    try:
        setup(Re, 6000); mesh(f); nc = fk.cells(); ok = fk.mesh_ok()
        fk.solve("simpleFoam", parallel=False)
        pf = sorted(Path("postProcessing/fc").glob("*/coefficient*.dat"))[-1]
        fc = np.loadtxt(pf, comments="#"); t = fc[-len(fc) // 5:]
        sh = fk.wall_shear("hull", "simpleFoam")
        yp = float(np.sqrt(np.linalg.norm(sh[:, 3:6], axis=1)).max() * H0 / f / 2 * Re)
        B = {}
        for s, x in STN.items():
            dr = (np.interp(x + .01, X, R) - np.interp(x - .01, X, R)) / .02; c = 1 / np.hypot(1, dr)
            P = A.surface(xy, 2000, 2e-4, 2e-4); up = P[1000:]; r0 = float(np.interp(x, up[:, 0], up[:, 1])) + SHIFT
            a = fk.sample_lines(f"bl{s}", {"l": ((x, r0, 0.0), (x - dr * c * .02, r0 + c * .02, 0.0))}, ["U"], n=2500)["l"]
            B[s] = np.column_stack([a[:, 0] * L_IN, np.hypot(a[:, 1], a[:, 2])])
        return dict(tag=tag, f=f, Re=Re, cells=nc, ok=ok, cd=t[:, 1].mean(), wob=np.ptp(t[:, 1]), yp=yp, it=fc[-1, 0], B=B, sh=sh, res=fk.final_residuals("log.simpleFoam"))
    finally:
        os.chdir("..")

grids = (0.67, 1.0, 1.5)
jobs = [(f"g{f}_{Re:.3g}", f, Re) for f, Re in [(1.5, r) for r in RES[::-1]] + [(1.0, RES[-1]), (0.67, RES[-1])]]
with ProcessPoolExecutor(fk.CORES) as ex:
    rows = []
    for r in ex.map(one, jobs):
        print(r["tag"], r["cells"], r["ok"], "cd %.5f" % r["cd"], "wobble %.1e y+ %.2f" % (r["wob"], r["yp"]), r["it"], r["res"], flush=True); rows.append(r)
top = rows[0]
for s, a in top["B"].items():
    fk.csv(f"out/bl_{s}.csv", "y_in,speed", [a[::4, 0], a[::4, 1]])
fk.csv("out/cf.csv", "x_L,cf", [top["sh"][:, 0], 2 * np.linalg.norm(top["sh"][:, 3:6], axis=1) * np.sign(-top["sh"][:, 3])])
g = sorted((r for r in rows if r["Re"] == RES[-1]), key=lambda r: r["cells"]); d = sorted((r for r in rows if r["f"] == 1.5), key=lambda r: r["Re"])
for n, q in (("grid", g), ("drag", d)):
    fk.csv(f"out/{n}.csv", "cells,Re,cd,wobble,yplus_max,iterations", [[r[k] for r in q] for k in ("cells", "Re", "cd", "wob", "yp", "it")])
fk.meta(cells=top["cells"], mesh_ok=all(r["ok"] for r in rows), residuals=top["res"], solver_version="OpenFOAM v2512")
