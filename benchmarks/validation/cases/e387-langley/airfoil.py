"""A C-grid round a sharp-trailing-edge airfoil by hyperbolic marching, and an angle sweep on it.

Shared by the airfoil cases (each carries its own copy). Chord 1, speed 1, span 0.1.
"""
import sys; sys.path.insert(0, "..")
import os, shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.interpolate import CubicSpline
import foamkit as fk

SPAN = 0.1


def surface(xy, n, te=1.2e-3, le=1.0e-3):
    """n+1 points, lower TE -> LE -> upper TE, from coordinates in the same order.
    The trailing edge is closed by shearing each surface (no-op for a closed section)."""
    xy = np.array(xy, float)
    x0, x1 = xy[:, 0].min(), xy[:, 0].max()
    xy = (xy - [x0, 0]) / (x1 - x0)
    mid = (xy[0] + xy[-1]) / 2
    il = int(np.argmin(xy[:, 0]))
    for s in (slice(0, il), slice(il, None)):
        end = xy[0].copy() if s.start == 0 else xy[-1].copy()
        xy[s, 1] -= (end[1] - mid[1]) * np.clip(xy[s, 0], 0, 1) ** 2
    xy[0] = xy[-1] = [mid[0], mid[1]]
    keep = np.r_[True, np.hypot(*np.diff(xy, axis=0).T) > 1e-9]
    xy = xy[keep]
    t = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    c = CubicSpline(t, xy)
    tf = np.linspace(0, t[-1], 20001)
    tle = tf[int(np.argmin(c(tf)[:, 0]))]
    def side(a, b, m, da, db):
        # two-sided Vinokur-like clustering by a tanh blend of fixed end spacings
        s = np.linspace(0, 1, m + 1)
        L = abs(b - a); A = np.sqrt(db / da); B = L / (m * np.sqrt(da * db))
        lo, hi = 1e-6, 40.0
        for _ in range(100):
            d = (lo + hi) / 2
            lo, hi = (d, hi) if np.sinh(d) / d < B else (lo, d)
        u = 0.5 * (1 + np.tanh(d * (s - .5)) / np.tanh(d / 2))
        return a + (b - a) * u / (A + (1 - A) * u)
    h = n // 2
    tt = np.r_[side(0, tle, h, te, le), side(tle, t[-1], h, le, te)[1:]]
    return c(tt)


def geom_points(d0, length, n):
    lo, hi = 1.0, 3.0
    for _ in range(100):
        r = (lo + hi) / 2
        tot = d0 * n if abs(r - 1) < 1e-9 else d0 * (r**n - 1) / (r - 1)
        lo, hi = (r, hi) if tot < length else (lo, r)
    return np.r_[0, np.cumsum(d0 * r ** np.arange(n))]


def cgrid(af, nw, nj, h0, far=50.0):
    """points[i, j]; i runs lower wake (downstream end) -> airfoil -> upper wake."""
    d0 = np.hypot(*(af[1] - af[0]))
    w = geom_points(d0, far, nw)[1:]
    wake = np.column_stack([af[0, 0] + w, np.full(nw, af[0, 1])])
    r = np.vstack([wake[::-1], af, wake])
    n = len(r); dn = np.diff(geom_points(h0, far, nj))
    grid = [r.copy()]
    ds0 = None
    for j in range(nj):
        xi = np.empty_like(r)
        xi[1:-1] = (r[2:] - r[:-2]) / 2
        xi[0], xi[-1] = r[1] - r[0], r[-1] - r[-2]
        ds = np.hypot(xi[:, 0], xi[:, 1])
        # arc-length target relaxes towards a smoothed distribution as the march goes out
        target = ds.copy()
        a = min(1.0, 2.0 * float(dn[:j].sum()))
        for _ in range(int(20 * a) + 2):
            target[1:-1] = .25 * target[:-2] + .5 * target[1:-1] + .25 * target[2:]
        V = dn[j] * (ds * (1 - a) + target * a)
        g2 = ds**2
        xe = np.column_stack([-xi[:, 1], xi[:, 0]]) * (V / g2)[:, None]
        # B^-1 = B^T / g2; C = B^-1 A
        B = np.empty((n, 2, 2)); B[:, 0] = xi; B[:, 1, 0] = -xi[:, 1]; B[:, 1, 1] = xi[:, 0]
        A = np.empty((n, 2, 2)); A[:, 0] = xe; A[:, 1, 0] = xe[:, 1]; A[:, 1, 1] = -xe[:, 0]
        Bi = np.transpose(B, (0, 2, 1)) / g2[:, None, None]
        C = Bi @ A
        rhs = np.einsum("nij,nj->ni", Bi, np.column_stack([np.zeros(n), V]))
        N = np.sqrt((xe**2).sum(1) / g2)
        S = np.sqrt(j / nj)
        eps = N * (0.6 * S + .2)
        lap = np.zeros_like(r); lap[1:-1] = r[2:] - 2 * r[1:-1] + r[:-2]
        rhs = rhs + eps[:, None] * lap
        th = 1.0 + 0.5
        rows, cols, val = [], [], []
        idx = np.arange(1, n - 1)
        for p in range(2):
            for q in range(2):
                for di, sgn in ((-1, -1), (1, 1)):
                    v = sgn * .5 * th * C[1:-1, p, q] - (2 * eps[1:-1] if p == q else 0)
                    rows.append(2 * idx + p); cols.append(2 * (idx + di) + q); val.append(v)
                v = np.full(n - 2, 1.0 if p == q else 0.0) + (4 * eps[1:-1] if p == q else 0)
                rows.append(2 * idx + p); cols.append(2 * idx + q); val.append(v)
        for i, sgn in ((0, -1), (n - 1, 1)):   # outflow planes: straight up and down
            rows += [np.array([2 * i, 2 * i + 1])]; cols += [np.array([2 * i, 2 * i + 1])]; val += [np.ones(2)]
            rhs[i] = [0, sgn * dn[j]]
        M = sp.csc_matrix((np.concatenate(val), (np.concatenate(rows), np.concatenate(cols))), shape=(2 * n, 2 * n))
        r = r + splu(M).solve(rhs.ravel()).reshape(n, 2)
        grid.append(r.copy())
    return np.stack(grid, axis=1)


def min_area(P):
    a, b, c, d = P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]
    cr = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    return float(np.min([cr(b - a, d - a).min(), cr(c - b, a - b).min(), cr(d - c, b - c).min(), cr(a - d, c - d).min()]))


def write_mesh(P, nw):
    """polyMesh from the C-grid, the wake cut sewn into internal faces."""
    ni, nj = P.shape[:2]
    idx = np.arange(ni * nj).reshape(ni, nj)
    for k in range(nw):
        idx[ni - 1 - k, 0] = idx[k, 0]
    idx[ni - 1 - nw, 0] = idx[nw, 0]
    used = np.unique(idx); new = np.full(ni * nj, -1); new[used] = np.arange(len(used))
    idx = new[idx]; pts = P.reshape(-1, 2)[used]; m = len(pts)
    edges = {}
    nc = 0
    cells = []
    for i in range(ni - 1):
        for j in range(nj - 1):
            q = (idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1])
            cells.append(q)
            for a, b, kind in ((q[0], q[1], "airfoil" if j == 0 else ""), (q[1], q[2], "outlet" if i == ni - 2 else ""),
                               (q[2], q[3], "inlet" if j == nj - 2 else ""), (q[3], q[0], "outlet" if i == 0 else "")):
                key = (a, b) if a < b else (b, a)
                edges.setdefault(key, []).append((nc, a, b, kind))
            nc += 1
    internal, bnd = [], {"airfoil": [], "inlet": [], "outlet": []}
    for v in edges.values():
        if len(v) == 2:
            (c0, a, b, _), (c1, *_r) = sorted(v)
            internal.append((c0, c1, a, b))
        else:
            c0, a, b, kind = v[0]; bnd[kind].append((c0, a, b))
    internal.sort()
    faces, owner, neigh = [], [], []
    for c0, c1, a, b in internal:
        faces.append((a, b, b + m, a + m)); owner.append(c0); neigh.append(c1)
    patches, s = [], len(faces)
    for name in ("airfoil", "inlet", "outlet"):
        for c0, a, b in sorted(bnd[name]):
            faces.append((a, b, b + m, a + m)); owner.append(c0)
        patches.append((name, "wall" if name == "airfoil" else "patch", len(faces) - s, s)); s = len(faces)
    for c, q in enumerate(cells):
        faces.append(q[::-1]); owner.append(c)
    for c, q in enumerate(cells):
        faces.append(tuple(v + m for v in q)); owner.append(c)
    patches.append(("sides", "empty", len(faces) - s, s))
    d = "constant/polyMesh/"
    p3 = [(x, y, 0.0) for x, y in pts] + [(x, y, SPAN) for x, y in pts]
    L = lambda it: f"{len(it)}\n(\n" + "\n".join(it) + "\n)\n"
    fk.write(d + "points", L([f"({x:.12g} {y:.12g} {z:g})" for x, y, z in p3]), "vectorField")
    fk.write(d + "faces", L([f"4({a} {b} {c} {e})" for a, b, c, e in faces]), "faceList")
    fk.write(d + "owner", L([str(v) for v in owner]), "labelList")
    fk.write(d + "neighbour", L([str(v) for v in neigh]), "labelList")
    fk.write(d + "boundary", L([f"{n} {{ type {t}; nFaces {k}; startFace {s}; }}" for n, t, k, s in patches]), "polyBoundaryMesh")


def freestream_k(tu, nu, dist=50.0, ratio=1.0):
    """Far-field k that decays to the tunnel's turbulence level at the airfoil, for a far-field
    eddy viscosity of `ratio` nu: k = k0 (1 + beta w0 t)^(-beta*/beta), w0 = k0/(ratio nu)."""
    kt = 1.5 * tu**2
    lo, hi = kt, 1e3 * kt
    for _ in range(200):
        k0 = np.sqrt(lo * hi)
        k = k0 * (1 + .0828 * k0 / (ratio * nu) * dist) ** (-.09 / .0828)
        lo, hi = (k0, hi) if k < kt else (lo, k0)
    return k0


def setup(Re, alpha, tu, model, iters):
    nu = 1 / Re; a = np.radians(alpha); U = f"({np.cos(a):.10g} {np.sin(a):.10g} 0)"
    k = freestream_k(tu, nu); om = k / nu
    F, W, E = '"(inlet|outlet)"', "airfoil", "sides"
    em = "type empty;"; io = lambda v: f"type inletOutlet; inletValue uniform {v:g}; value uniform {v:g};"
    fk.field("0/U", "[0 1 -1 0 0 0 0]", f"uniform {U}", {F: f"type freestreamVelocity; freestreamValue uniform {U}; value uniform {U};", W: "type noSlip;", E: em}, vector=True)
    fk.field("0/p", "[0 2 -2 0 0 0 0]", "uniform 0", {F: "type freestreamPressure; freestreamValue uniform 0; value uniform 0;", W: "type zeroGradient;", E: em})
    fk.field("0/k", "[0 2 -2 0 0 0 0]", f"uniform {k:g}", {F: io(k), W: "type fixedValue; value uniform 1e-14;", E: em})
    fk.field("0/omega", "[0 0 -1 0 0 0 0]", f"uniform {om:g}", {F: io(om), W: f"type omegaWallFunction; value uniform {om:g};", E: em})
    fk.field("0/nut", "[0 2 -1 0 0 0 0]", f"uniform {nu:g}", {F: f"type calculated; value uniform {nu:g};", W: "type calculated; value uniform 0;", E: em})
    if model == "kOmegaSSTLM":
        T = 100 * tu
        rt = 1173.51 - 589.428 * T + 0.2196 / T**2 if T <= 1.3 else 331.5 * (T - .5658) ** -.671
        fk.field("0/ReThetat", "[0 0 0 0 0 0 0]", f"uniform {rt:g}", {F: io(rt), W: "type zeroGradient;", E: em})
        fk.field("0/gammaInt", "[0 0 0 0 0 0 0]", "uniform 1", {F: io(1), W: "type zeroGradient;", E: em})
    fk.transport(nu); fk.turbulence(model); fk.steady(tol=1e-7, rU=.7)
    c, s = np.cos(a), np.sin(a)
    fk.control("simpleFoam", iters, functions=f"""fc {{ type forceCoeffs; libs (forces); patches (airfoil); rho rhoInf; rhoInf 1; log false;
 liftDir ({-s:.10g} {c:.10g} 0); dragDir ({c:.10g} {s:.10g} 0); pitchAxis (0 0 1); CofR (0.25 0 0); magUInf 1; lRef 1; Aref {SPAN}; }}
 wss {{ type wallShearStress; libs (fieldFunctionObjects); patches (airfoil); executeControl timeStep; writeControl writeTime; log false; }}
 avg {{ type fieldAverage; libs (fieldFunctionObjects); timeStart {iters * .75:g}; writeControl writeTime; fields (p {{ mean on; prime2Mean off; base time; }} wallShearStress {{ mean on; prime2Mean off; base time; }}); }}""")


def one(job):
    """One (grid factor, alpha) run in its own directory; returns the row and writes wall data."""
    tag, f, alpha, Re, tu, model, xy, h0, iters = job
    root = Path(f"run_{tag}"); shutil.rmtree(root, ignore_errors=True); root.mkdir()
    here = os.getcwd(); os.chdir(root)
    try:
        n2 = lambda v: 2 * int(round(v * f / 2))
        nw = n2(64)
        P = cgrid(surface(xy, n2(300), 1.6e-3 / f, 1.0e-3 / f), nw, n2(100), h0 / f)
        if min_area(P) <= 0:
            raise SystemExit(f"folded grid {tag}")
        setup(Re, alpha, tu, model, iters)
        write_mesh(P, nw)
        nc = fk.cells(); ok = fk.mesh_ok()
        fk.solve("simpleFoam", parallel=False)
        fc = np.loadtxt(sorted(Path("postProcessing/fc").glob("*/coefficient*.dat"))[-1], comments="#")
        tail = fc[-max(1, len(fc) // 4):]   # the mean of the last quarter: the force ripples by a percent or so about a steady mean
        names = [l for l in open(sorted(Path("postProcessing/fc").glob("*/coefficient*.dat"))[-1]) if l.startswith("#")][-1][1:].split()
        col = {k: i for i, k in enumerate(names)}
        cd, cl, cm = (tail[:, col[k]].mean() for k in ("Cd", "Cl", "CmPitch"))
        wob = float(np.ptp(tail[:, col["Cl"]])); wobd = float(np.ptp(tail[:, col["Cd"]]))
        # wall pressure and shear are iteration means over the same last quarter as the forces
        fk.write("system/wp", "type surfaces; libs (sampling); interpolationScheme cell; surfaceFormat raw; writeControl writeTime; fields (pMean wallShearStressMean); surfaces { airfoil { type patch; patches (airfoil); interpolate false; } }\n")
        fk.sh("postProcess -func wp -latestTime", "log.wp")
        t = sorted(Path("postProcessing/wp").iterdir(), key=lambda p: float(p.name))[-1]
        s, p = (np.loadtxt(next(t.glob(n + "_airfoil*")), comments="#") for n in ("wallShearStressMean", "pMean"))
        yp = np.sqrt(np.hypot(s[:, 3], s[:, 4])) * (h0 / f / 2) * Re
        # tangential direction from the camber side: sign of tau against x is enough away from the nose
        zm = np.interp(s[:, 0], *camber(xy))
        res = fk.final_residuals("log.simpleFoam"); last = int(fc[-1, 0])
        return dict(tag=tag, f=f, alpha=alpha, cells=nc, ok=ok, cl=cl, cd=cd, cm=cm, wob=wob, wobd=wobd, yplus=float(yp.max()),
                    iters=last, res=res, wall=np.column_stack([s[:, 0], s[:, 1], s[:, 1] > zm, -2 * np.sign(s[:, 3]) * np.hypot(s[:, 3], s[:, 4]), 2 * p[:, 3]]))
    finally:
        os.chdir(here)


def camber(xy):
    """Mean line of the section, to tell upper-surface faces from lower."""
    xy = np.array(xy, float); il = int(np.argmin(xy[:, 0]))
    lo, up = xy[:il + 1][::-1], xy[il:]
    x = np.linspace(0, 1, 400)
    return x, (np.interp(x, lo[:, 0], lo[:, 1]) + np.interp(x, up[:, 0], up[:, 1])) / 2


def sweep(jobs):
    with ProcessPoolExecutor(fk.CORES) as ex:
        for r in ex.map(one, jobs):
            print(r["tag"], r["cells"], r["ok"], "cl %.4f cd %.5f cm %.4f" % (r["cl"], r["cd"], r["cm"]), "wobble %.1e %.1e" % (r["wob"], r["wobd"]), "y+ %.2f" % r["yplus"], r["iters"], r["res"], flush=True)
            yield r
