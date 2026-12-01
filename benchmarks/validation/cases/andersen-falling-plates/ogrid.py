"""An O-grid round a closed smooth curve by hyperbolic marching, written straight to a polyMesh."""
import sys
sys.path.insert(0, "/w"); sys.path.insert(0, "..")
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.interpolate import CubicSpline
import foamkit as fk
SPAN = 0.1

def side(a, b, m, da, db):
    """m cells from a to b, first da and last db (Vinokur)."""
    s = np.linspace(0, 1, m + 1)
    L = abs(b - a); A = np.sqrt(db / da); B = L / (m * np.sqrt(da * db))
    lo, hi = 1e-6, 40.0
    for _ in range(100):
        d = (lo + hi) / 2
        lo, hi = (d, hi) if np.sinh(d) / d < B else (lo, d)
    u = 0.5 * (1 + np.tanh(d * (s - .5)) / np.tanh(d / 2))
    return a + (b - a) * u / (A + (1 - A) * u)

def naca(n, te=4e-4, le=1.0e-3, nt=8):
    """NACA 0012 with its 0.25 percent trailing edge closed by a half ellipse; lower TE -> LE -> upper TE -> round."""
    b = np.linspace(0, np.pi, 2001); x = .5 * (1 - np.cos(b))
    y = .6 * (.2969 * np.sqrt(x) - .126 * x - .3516 * x**2 + .2843 * x**3 - .1015 * x**4)
    xy = np.vstack([np.column_stack([x, -y])[::-1], np.column_stack([x, y])[1:]])
    t = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    c = CubicSpline(t, xy); h = n // 2; tl = t[2000]
    s = np.r_[side(0, tl, h, te, le), side(tl, t[-1], h, le, te)[1:]]
    th = np.linspace(np.pi / 2, -np.pi / 2, nt + 1)[1:-1]; rr = y[-1]
    cap = np.column_stack([1 + rr * np.cos(th), rr * np.sin(th)])
    return np.vstack([c(s), cap])

def geom_points(d0, length, n):
    lo, hi = 1.0, 3.0
    for _ in range(100):
        r = (lo + hi) / 2
        lo, hi = (r, hi) if d0 * (r**n - 1) / (r - 1) < length else (lo, r)
    return np.r_[0, np.cumsum(d0 * r ** np.arange(n))]

def ogrid(r, nj, h0, far):
    n = len(r); dn = np.diff(geom_points(h0, far, nj)); grid = [r.copy()]
    ip, im = np.r_[1:n, 0], np.r_[n - 1, 0:n - 1]
    for j in range(nj):
        xi = (r[ip] - r[im]) / 2
        ds = np.hypot(xi[:, 0], xi[:, 1]); target = ds.copy(); a = min(1.0, 2.0 * float(dn[:j].sum()))
        for _ in range(int(30 * a) + 3):
            target = .25 * target[im] + .5 * target + .25 * target[ip]
        V = dn[j] * (ds * (1 - a) + target * a); g2 = ds**2
        xe = np.column_stack([-xi[:, 1], xi[:, 0]]) * (V / g2)[:, None]
        B = np.empty((n, 2, 2)); B[:, 0] = xi; B[:, 1, 0] = -xi[:, 1]; B[:, 1, 1] = xi[:, 0]
        A = np.empty((n, 2, 2)); A[:, 0] = xe; A[:, 1, 0] = xe[:, 1]; A[:, 1, 1] = -xe[:, 0]
        Bi = np.transpose(B, (0, 2, 1)) / g2[:, None, None]; C = Bi @ A
        rhs = np.einsum("nij,nj->ni", Bi, np.column_stack([np.zeros(n), V]))
        N = np.sqrt((xe**2).sum(1) / g2); eps = N * (0.6 * np.sqrt(j / nj) + .2)
        rhs = rhs + eps[:, None] * (r[ip] - 2 * r + r[im])
        rows, cols, val = [], [], []; idx = np.arange(n)
        for p in range(2):
            for q in range(2):
                for nb, sg in ((im, -1), (ip, 1)):
                    rows.append(2 * idx + p); cols.append(2 * nb + q); val.append(sg * .75 * C[:, p, q] - (2 * eps if p == q else 0))
                rows.append(2 * idx + p); cols.append(2 * idx + q); val.append(np.full(n, 1.0 if p == q else 0.0) + (4 * eps if p == q else 0))
        M = sp.csc_matrix((np.concatenate(val), (np.concatenate(rows), np.concatenate(cols))), shape=(2 * n, 2 * n))
        r = r + splu(M).solve(rhs.ravel()).reshape(n, 2)
        grid.append(r.copy())
    return np.stack(grid, axis=1)

def min_area(P):
    Q = np.concatenate([P, P[:1]]); a, b, c, d = Q[:-1, :-1], Q[1:, :-1], Q[1:, 1:], Q[:-1, 1:]
    cr = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    return float(np.min([cr(b - a, d - a).min(), cr(c - b, a - b).min(), cr(d - c, b - c).min(), cr(a - d, c - d).min()]))

def write_mesh(P, wall="airfoil", far="far"):
    ni, nj = P.shape[0], P.shape[1]; m = ni * nj
    pid = lambda i, j: (i % ni) * nj + j
    cid = lambda i, j: (i % ni) * (nj - 1) + j
    nc = ni * (nj - 1)
    inter = []
    for i in range(ni):
        for j in range(nj - 1):
            c = cid(i, j)
            if j < nj - 2:                                      # face towards larger j
                inter.append((c, cid(i, j + 1), pid(i + 1, j + 1), pid(i, j + 1)))
            o = cid(i + 1, j)                                   # face towards larger i
            a, b = pid(i + 1, j), pid(i + 1, j + 1)
            inter.append((c, o, a, b) if c < o else (o, c, b, a))
    inter.sort()
    F = [(a, b, b + m, a + m) for _, _, a, b in inter]; own = [f[0] for f in inter]; nei = [f[1] for f in inter]
    pat = []; s = len(F)
    for i in range(ni):
        F.append((pid(i, 0), pid(i + 1, 0), pid(i + 1, 0) + m, pid(i, 0) + m)); own.append(cid(i, 0))
    pat.append((wall, "wall", ni, s)); s = len(F)
    for i in range(ni):
        a, b = pid(i + 1, nj - 1), pid(i, nj - 1); F.append((a, b, b + m, a + m)); own.append(cid(i, nj - 2))
    pat.append((far, "patch", ni, s)); s = len(F)
    q = [(pid(i, j), pid(i + 1, j), pid(i + 1, j + 1), pid(i, j + 1)) for i in range(ni) for j in range(nj - 1)]
    for c, v in enumerate(q):
        F.append(v[::-1]); own.append(c)
    for c, v in enumerate(q):
        F.append(tuple(x + m for x in v)); own.append(c)
    pat.append(("sides", "empty", len(F) - s, s))
    pts = P.reshape(-1, 2); L = lambda it: f"{len(it)}\n(\n" + "\n".join(it) + "\n)\n"; d = "constant/polyMesh/"
    fk.write(d + "points", L([f"({x:.14g} {y:.14g} {z:g})" for z in (0, SPAN) for x, y in pts]), "vectorField")
    fk.write(d + "faces", L([f"4({a} {b} {c} {e})" for a, b, c, e in F]), "faceList")
    fk.write(d + "owner", L([str(v) for v in own]), "labelList"); fk.write(d + "neighbour", L([str(v) for v in nei]), "labelList")
    fk.write(d + "boundary", L([f"{n} {{ type {t}; nFaces {k}; startFace {s}; }}" for n, t, k, s in pat]), "polyBoundaryMesh")
