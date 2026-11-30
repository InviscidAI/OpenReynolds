"""6:1 prolate spheroid at 10 degrees, half model (y >= 0), on a confocal cubed-sphere grid. SI lengths, speed 1."""
import sys; sys.path.insert(0, "..")
from pathlib import Path
import numpy as np, foamkit as fk
from scipy.interpolate import LinearNDInterpolator
LEN, B = 2.4, 0.2
A_ = LEN / 2; C2 = A_**2 - B**2
RE, ALPHA = 7.7e6, np.radians(10.0)
NU = LEN / RE
GRIDS = (0.63, 0.8, 1.0)

def geom(d0, length, n):
    lo, hi = 1.0, 3.0
    for _ in range(100):
        r = (lo + hi) / 2
        lo, hi = (r, hi) if d0 * (r**n - 1) / (r - 1 + 1e-15) < length else (lo, r)
    return np.r_[0, np.cumsum(d0 * r ** np.arange(n))] * 1.0

def mesh(f):
    N = 2 * int(round(24 * f)); NX = 2 * int(round(50 * f)); K = int(round(86 * f))
    xi = B + geom(1.3e-5 / f, 15.0, K)
    t = lambda a, b, n: np.tan(np.radians(np.linspace(a, b, n + 1)))
    def face(kind):
        if kind in "Xx":
            s = 1 if kind == "X" else -1
            y, z = np.meshgrid(t(0, 45, N // 2), t(-45, 45, N), indexing="ij"); v = np.stack([s * np.ones_like(y), y, z], -1)
        elif kind == "Y":
            x, z = np.meshgrid(t(-45, 45, NX), t(-45, 45, N), indexing="ij"); v = np.stack([x, np.ones_like(x), z], -1)
        else:
            s = 1 if kind == "Z" else -1
            x, y = np.meshgrid(t(-45, 45, NX), t(0, 45, N // 2), indexing="ij"); v = np.stack([x, y, s * np.ones_like(x)], -1)
        return v / np.linalg.norm(v, axis=-1, keepdims=True)
    pts, hexes, off = [], [], 0
    for kind in "XxYZz":
        n = face(kind); P = n[:, :, None, :] * np.stack([np.sqrt(xi**2 + C2), xi, xi], -1)[None, None]
        I = np.arange(P[..., 0].size).reshape(P.shape[:3]) + off; off += I.size
        pts.append(P.reshape(-1, 3))
        a = I[:-1, :-1, :-1], I[1:, :-1, :-1], I[1:, 1:, :-1], I[:-1, 1:, :-1], I[:-1, :-1, 1:], I[1:, :-1, 1:], I[1:, 1:, 1:], I[:-1, 1:, 1:]
        h = np.stack([q.ravel() for q in a], 1)
        c = P.reshape(-1, 3); e = lambda j: c[h[0, j] - I[0, 0, 0]]
        if np.dot(np.cross(e(1) - e(0), e(3) - e(0)), e(4) - e(0)) < 0:
            h = h[:, [0, 3, 2, 1, 4, 7, 6, 5]]
        hexes.append(h)
    pts = np.vstack(pts); hexes = np.vstack(hexes)
    pts[np.abs(pts[:, 1]) < 1e-12, 1] = 0.0
    _, first, inv = np.unique(np.round(pts, 9), axis=0, return_index=True, return_inverse=True)
    return pts[first], inv.ravel()[hexes]

def write(pts, H, classify, types):
    nc = len(H)
    F = np.concatenate([H[:, q] for q in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (3, 7, 6, 2), (0, 4, 7, 3), (1, 2, 6, 5))])
    own = np.tile(np.arange(nc), 6)
    key = np.sort(F, 1); o = np.lexsort((own, key[:, 3], key[:, 2], key[:, 1], key[:, 0])); k = key[o]
    same = np.all(k[1:] == k[:-1], 1); i0 = np.where(same)[0]
    a, b = o[i0], o[i0 + 1]                         # a owned by the lower cell
    pair = np.zeros(len(o), bool); pair[i0] = pair[i0 + 1] = True
    bd = o[~pair]
    s = np.lexsort((own[b], own[a])); a, b = a[s], b[s]
    faces = [F[a]]; owner = [own[a]]; patches = []; start = len(a)
    lab = classify(pts[F[bd]].mean(1))
    for name, typ in types:
        q = bd[lab == name]; q = q[np.argsort(own[q])]
        faces.append(F[q]); owner.append(own[q]); patches.append((name, typ, len(q), start)); start += len(q)
    faces, owner = np.vstack(faces), np.concatenate(owner)
    d = Path("constant/polyMesh"); d.mkdir(parents=True, exist_ok=True)
    def out(name, cls, arr, fmt):
        with open(d / name, "w") as fh:
            fh.write(fk.HEAD.format(cls=cls, obj=name) + f"{len(arr)}\n(\n"); np.savetxt(fh, arr, fmt=fmt); fh.write(")\n")
    out("points", "vectorField", pts, "(%.12g %.12g %.12g)"); out("faces", "faceList", faces, "4(%d %d %d %d)")
    out("owner", "labelList", owner, "%d"); out("neighbour", "labelList", own[b], "%d")
    fk.write(d / "boundary", f"{len(patches)}\n(\n" + "\n".join(f"{n} {{ type {t}; nFaces {m}; startFace {s}; }}" for n, t, m, s in patches) + "\n)\n", "polyBoundaryMesh")

def classify(c):
    w = (c[:, 0] / A_)**2 + (c[:, 1]**2 + c[:, 2]**2) / B**2
    return np.where(np.abs(c[:, 1]) < 1e-9, "sym", np.where(w < 1.5, "body", "far"))

def setup(iters):
    U = f"({np.cos(ALPHA):.10g} 0 {np.sin(ALPHA):.10g})"; k = 1.5e-6; om = k / NU
    io = lambda v: f"type inletOutlet; inletValue uniform {v:g}; value uniform {v:g};"
    s = {"sym": "type symmetryPlane;"}
    fk.field("0/U", "[0 1 -1 0 0 0 0]", f"uniform {U}", {"far": f"type freestreamVelocity; freestreamValue uniform {U}; value uniform {U};", "body": "type noSlip;", **s}, vector=True)
    fk.field("0/p", "[0 2 -2 0 0 0 0]", "uniform 0", {"far": "type freestreamPressure; freestreamValue uniform 0; value uniform 0;", "body": "type zeroGradient;", **s})
    fk.field("0/k", "[0 2 -2 0 0 0 0]", f"uniform {k:g}", {"far": io(k), "body": "type fixedValue; value uniform 1e-14;", **s})
    fk.field("0/omega", "[0 0 -1 0 0 0 0]", f"uniform {om:g}", {"far": io(om), "body": f"type omegaWallFunction; value uniform {om:g};", **s})
    fk.field("0/nut", "[0 2 -1 0 0 0 0]", "uniform 0", {"far": f"type calculated; value uniform {NU:g};", "body": "type nutLowReWallFunction; value uniform 0;", **s})
    fk.transport(NU); fk.turbulence("kOmegaSST"); fk.steady(tol=1e-9, nonorth=1, rU=.85)
    fk.control("simpleFoam", iters, functions="fc { type forceCoeffs; libs (forces); patches (body); rho rhoInf; rhoInf 1; log false; liftDir (%.8g 0 %.8g); dragDir (%.8g 0 %.8g); pitchAxis (0 1 0); CofR (0 0 0); magUInf 1; lRef 2.4; Aref %.8g; }" % (-np.sin(ALPHA), np.cos(ALPHA), np.cos(ALPHA), np.sin(ALPHA), np.pi * B * B / 2))

def surf(name, col):
    fk.write("system/sp", f"type surfaces; libs (sampling); interpolationScheme cell; surfaceFormat raw; writeControl writeTime; fields ({name}); surfaces {{ body {{ type patch; patches (body); interpolate false; }} }}\n")
    fk.sh("rm -rf postProcessing/sp; postProcess -func sp -latestTime", "log.sp")
    t = sorted(Path("postProcessing/sp").iterdir(), key=lambda p: float(p.name))[-1]
    return np.loadtxt(next(t.glob(f"{name}_body*")), comments="#")

rcp = np.loadtxt("reference/cp.csv", delimiter=",", comments="#", skiprows=2)
rcf = np.loadtxt("reference/cf.csv", delimiter=",", comments="#", skiprows=2)
def interp(a, vals):
    x = (a[:, 0] + A_) / LEN; th = np.arccos(np.clip(1 - 2 * x, -1, 1)); ph = np.degrees(np.arctan2(a[:, 1], -a[:, 2]))
    T = np.r_[th, th, th]; P = np.r_[ph, -ph, 360 - ph]; V = np.r_[vals, vals, vals]
    q = LinearNDInterpolator(np.column_stack([T * 60, P]), V)
    return lambda xl, phi: q(np.arccos(np.clip(1 - 2 * np.asarray(xl), -1, 1)) * 60, np.asarray(phi))

rows = []
for i, f in enumerate(GRIDS):
    fk.sh("rm -rf constant/polyMesh 0 [1-9]* postProcessing processor*")
    write(*mesh(f), classify, (("body", "wall"), ("far", "patch"), ("sym", "symmetryPlane")))
    setup(1000)
    n = fk.cells(); ok = fk.mesh_ok()
    fk.sh("cp log.checkMesh out/checkMesh.log; renumberMesh -overwrite", "log.renumber")
    fk.solve("simpleFoam")
    p = surf("p", 3); cp = interp(p, 2 * p[:, 3])(rcp[:, 0], rcp[:, 1])
    s = fk.wall_shear("body", "simpleFoam"); mag = np.linalg.norm(s[:, 3:6], axis=1)
    cf = interp(s, 2 * mag)(rcf[:, 0], rcf[:, 1])
    yp = float((np.sqrt(mag) * 1.3e-5 / f / 2 / NU).max())
    fc = np.loadtxt(sorted(Path("postProcessing/fc").glob("*/coefficient*.dat"))[-1], comments="#")
    tag = "" if i == len(GRIDS) - 1 else f"g{i}_"
    fk.csv(f"out/{tag}cp.csv", "x_L,phi,cp", [rcp[:, 0], rcp[:, 1], cp]); fk.csv(f"out/{tag}cf.csv", "x_L,phi,cf", [rcf[:, 0], rcf[:, 1], cf])
    ch = fc[-300:]; print("last 300 iterations, change in the two force columns", np.ptp(ch[:, 1]), np.ptp(ch[:, 4]))
    rows.append((n, np.nanmean(np.abs(cp - rcp[:, 2])), yp, fc[-1, 0], *fc[-1, [1, 4]]))
    res = fk.final_residuals("log.simpleFoam"); print(f, rows[-1], ok, res, flush=True)
fk.csv("out/grid.csv", "cells,mean_abs_dcp,yplus_max,iterations,c1,c4", list(zip(*rows)))
fk.meta(cells=n, mesh_ok=ok, residuals=res, solver_version="OpenFOAM v2512")
