"""Structured 2D grids (planar or axisymmetric) to OpenFOAM and back, and the one steady
SST set-up the boundary-layer cases share. Copies in other cases may differ in the default relaxation only.

A case keeps its grid as grid.xz: NASA's published PLOT3D points, rounded to 1e-10 and
integer-coded. Cells are numbered (block, i, j) and never renumbered, so a solution reads
straight back into structured arrays and no sampling tool comes between it and the CSVs.
"""
import json, lzma, re, subprocess, sys
from pathlib import Path
import numpy as np
for _p in Path(__file__).resolve().parents:
    if (_p / "foamkit.py").exists():
        sys.path.insert(0, str(_p)); break
import foamkit as fk


def load(path="grid.xz", step=1):
    raw = lzma.decompress(Path(path).read_bytes())
    nl = raw.index(b"\n")
    dims, k, out = json.loads(raw[:nl]), nl + 1, []
    for ni, nj in dims:
        pair = []
        for _ in range(2):
            n = ni * nj * 8
            d = np.frombuffer(np.frombuffer(raw[k:k + n], np.uint8).reshape(8, -1).T.tobytes(), np.int64).reshape(ni, nj)
            k += n
            for _ in range(2):
                d = np.cumsum(np.cumsum(d, axis=1), axis=0)
            pair.append(d[::step, ::step] * 1e-10)
        out.append(tuple(pair))
    return out


def _merge(P, outer, tol):
    """Give coincident block-boundary nodes one number."""
    from scipy.spatial import cKDTree
    idx = np.arange(len(P))
    ids = np.unique(outer)
    for a, b in cKDTree(P[ids]).query_pairs(tol):
        a, b = sorted((ids[a], ids[b]))
        ra, rb = idx[a], idx[b]
        idx[idx == max(ra, rb)] = min(ra, rb) if ra != rb else ra
    keep, inv = np.unique(idx, return_inverse=True)
    return P[keep], inv


class Mesh:
    """blocks: [(X, Y)] node arrays; patch(b, side, xm, ym) -> patch name per boundary edge,
    side one of i0 i1 j0 j1. wedge: half angle in degrees, axis y = 0, or None for planar."""

    def __init__(self, blocks, patch, kinds, wedge=None, dz=0.1, tol=1e-9, case="."):
        self.blocks, self.case = blocks, Path(case).resolve()
        Ps, cells, bid, off, cid = [], [], [], 0, 0
        outer, self.cell0, self.shape = [], [], []
        edges, eown, tag = [], [], []
        for b, (X, Y) in enumerate(blocks):
            ni, nj = X.shape
            N = off + np.arange(ni * nj).reshape(ni, nj)
            Ps.append(np.c_[X.ravel(), Y.ravel()]); off += ni * nj
            q = np.stack([N[:-1, :-1], N[1:, :-1], N[1:, 1:], N[:-1, 1:]], -1)
            A = 0.5 * ((X[1:, 1:] - X[:-1, :-1]) * (Y[:-1, 1:] - Y[1:, :-1]) - (X[:-1, 1:] - X[1:, :-1]) * (Y[1:, 1:] - Y[:-1, :-1]))
            flip = A.sum() < 0
            C = cid + np.arange((ni - 1) * (nj - 1)).reshape(ni - 1, nj - 1)
            self.cell0.append(cid); self.shape.append((ni - 1, nj - 1)); cid += C.size
            outer += [N[0], N[-1], N[:, 0], N[:, -1]]
            for e, side, sel in (((0, 1), "j0", np.s_[:, 0]), ((1, 2), "i1", np.s_[-1, :]), ((2, 3), "j1", np.s_[:, -1]), ((3, 0), "i0", np.s_[0, :])):
                a, c = q[..., e[0]], q[..., e[1]]
                if flip:
                    a, c = c, a
                t = np.full(C.shape, -1); t[sel] = len(tag); tag.append((b, side))
                edges.append(np.c_[a.ravel(), c.ravel()]); eown.append(np.c_[C.ravel(), t.ravel()])
            cells.append((q[..., ::-1] if flip else q).reshape(-1, 4))
        P, inv = _merge(np.concatenate(Ps), np.concatenate(outer), tol)
        cells = inv[np.concatenate(cells)]
        E = inv[np.concatenate(edges)]; O = np.concatenate(eown)
        ok = E[:, 0] != E[:, 1]; E, O = E[ok], O[ok]
        key = E.min(1).astype(np.int64) * len(P) + E.max(1)
        o = np.lexsort((O[:, 0], key)); key, E, O = key[o], E[o], O[o]
        first = np.r_[True, key[1:] != key[:-1]]
        s = np.flatnonzero(first); cnt = np.diff(np.r_[s, len(key)])
        assert cnt.max() <= 2
        I, B = s[cnt == 2], s[cnt == 1]
        own, nei, Ei = O[I, 0], O[I + 1, 0], E[I]
        k = np.lexsort((nei, own)); own, nei, Ei = own[k], nei[k], Ei[k]
        axis = (np.abs(P[:, 1]) < 1e-12) if wedge else np.zeros(len(P), bool)
        Eb, Ob, Tb = E[B], O[B, 0], O[B, 1]
        ax = axis[Eb].all(1); Eb, Ob, Tb = Eb[~ax], Ob[~ax], Tb[~ax]
        mid = P[Eb].mean(1)
        names = np.empty(len(Eb), object)
        for t, (b, side) in enumerate(tag):
            m = Tb == t
            if m.any():
                names[m] = patch(b, side, mid[m, 0], mid[m, 1])
        # points: back layer (all), then front layer (all but the axis, which is shared)
        n = len(P)
        front = np.where(axis, np.arange(n), 0); front[~axis] = n + np.arange((~axis).sum())
        if wedge:
            a = np.radians(wedge)
            back3 = np.c_[P[:, 0], P[:, 1] * np.cos(a), -P[:, 1] * np.sin(a)]; fr3 = back3 * [1, 1, -1]
        else:
            back3 = np.c_[P, np.zeros(n)]; fr3 = np.c_[P, np.full(n, dz)]
        pts = np.r_[back3, fr3[~axis]]
        def face(e):
            a, c = e; l = [a, c, front[c], front[a]]
            return list(dict.fromkeys(int(v) for v in l))
        sides = []
        for c in cells:
            l = list(dict.fromkeys(int(v) for v in c)); sides.append(l)
        order = np.lexsort((Ob, names.astype(str)))
        faces = [face(e) for e in Ei] + [face(e) for e in Eb[order]]
        faces += [l[::-1] for l in sides] + [[int(front[v]) for v in l] for l in sides]
        nc = cid; ownall = np.r_[own, Ob[order], np.arange(nc), np.arange(nc)]
        d = self.case / "constant/polyMesh"; d.mkdir(parents=True, exist_ok=True)
        H = lambda cls, obj: "FoamFile { version 2.0; format ascii; class %s; location \"constant/polyMesh\"; object %s; }\n" % (cls, obj)
        (d / "points").write_text(H("vectorField", "points") + f"{len(pts)}\n(\n" + "\n".join("(%.15g %.15g %.15g)" % tuple(p) for p in pts) + "\n)\n")
        (d / "faces").write_text(H("faceList", "faces") + f"{len(faces)}\n(\n" + "\n".join(f"{len(f)}({' '.join(map(str, f))})" for f in faces) + "\n)\n")
        (d / "owner").write_text(H("labelList", "owner") + f"{len(ownall)}\n(\n" + "\n".join(map(str, ownall)) + "\n)\n")
        (d / "neighbour").write_text(H("labelList", "neighbour") + f"{len(nei)}\n(\n" + "\n".join(map(str, nei)) + "\n)\n")
        start, ent = len(Ei), []
        for nm in sorted(set(names)):
            m = int((names == nm).sum()); ent.append(f"{nm} {{ type {kinds.get(nm, 'patch')}; nFaces {m}; startFace {start}; }}"); start += m
        for nm in ("back", "front"):
            ent.append(f"{nm} {{ type {'wedge' if wedge else 'empty'}; nFaces {nc}; startFace {start}; }}"); start += nc
        (d / "boundary").write_text(H("polyBoundaryMesh", "boundary") + f"{len(ent)}\n(\n" + "\n".join(ent) + "\n)\n")
        self.ncells, self.patches = nc, sorted(set(names)) + ["back", "front"]
        self.side = '"(back|front)"'; self.sidebc = "type wedge;" if wedge else "type empty;"
        # cell centres: area-weighted, r-weighted for a wedge is not needed for reporting
        self.xc = [0.25 * (X[1:, 1:] + X[:-1, :-1] + X[1:, :-1] + X[:-1, 1:]) for X, _ in blocks]
        self.yc = [0.25 * (Y[1:, 1:] + Y[:-1, :-1] + Y[1:, :-1] + Y[:-1, 1:]) for _, Y in blocks]

    def split(self, a):
        """Cell array -> one structured array per block."""
        return [a[c:c + s[0] * s[1]].reshape(s + a.shape[1:]) for c, s in zip(self.cell0, self.shape)]

    def read(self, name, time=None):
        t = time if time is not None else latest(self.case)
        return self.split(read_field(self.case / str(t) / name, self.ncells))


def latest(case=".", back=0):
    ts = sorted((p.name for p in Path(case).iterdir() if re.fullmatch(r"[\d.]+(e[+-]?\d+)?", p.name) and p.name != "0"), key=float)
    return ts[-1 - back]


def read_field(path, n):
    raw = Path(path).read_bytes()
    k = raw.index(b"internalField"); head = raw[k:k + 200]
    m = re.match(rb"internalField\s+uniform\s+\(?([^;)]*)\)?;", head)
    if m:
        v = np.array(m.group(1).split(), float); return np.broadcast_to(v if len(v) > 1 else v[0], (n,) + ((len(v),) if len(v) > 1 else ())).copy()
    m = re.match(rb"internalField\s+nonuniform\s+List<(\w+)>\s*(\d+)\s*\(", head)
    nc = {b"scalar": 1, b"vector": 3, b"symmTensor": 6}[m.group(1)]; assert int(m.group(2)) == n
    s = k + m.end()
    if re.search(rb"format\s+binary", raw[:1500]):
        a = np.frombuffer(raw[s:s + 8 * n * nc], float)
    else:
        a = np.array(re.sub(rb"[()]", b" ", raw[s:raw.index(b";", s)]).split(), float)
    return a.reshape(n, nc) if nc > 1 else a


def internal(ux):
    body = " ".join("(%.9g 0 0)" % v for v in ux)
    return f"nonuniform List<vector> {len(ux)} ({body})"


SCHEMES = """ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; grad(k) cellLimited Gauss linear 1; grad(omega) cellLimited Gauss linear 1; grad(U) %s; }
divSchemes { default none; div(phi,U) bounded Gauss linearUpwind grad(U);
  div(phi,k) bounded Gauss %s; div(phi,omega) bounded Gauss %s; div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
wallDist { method meshWave; }
"""
SOLUTION = """solvers {
  p { solver GAMG; smoother DICGaussSeidel; tolerance 1e-12; relTol 0.05; maxIter 30; cacheAgglomeration true; }
  "(U|k|omega)" { solver PBiCGStab; preconditioner DILU; tolerance 1e-14; relTol 0.02; maxIter 30; }
}
SIMPLE { nNonOrthogonalCorrectors 0; consistent yes; pRefCell 0; pRefValue 0;
  residualControl { p %g; U %g; "(k|omega)" %g; } }
relaxationFactors { fields { p %g; } equations { U %g; "(k|omega)" %g; } }
"""


def sst(mesh, bc, nu, U=(1, 0, 0), tu=0.0008, ratio=0.009, iters=6000, tol=1e-7, rp=1, rU=0.97, rt=0.7, U0=None,
        gradU="cellLimited Gauss linear 1", divt="limitedLinear 1"):
    """Steady incompressible k-omega SST on `mesh`, in the current directory.

    bc: patch -> inlet | far | outlet | wall | slip, or {field: entry} for anything else.
    tu, ratio: inflow turbulence intensity and nut/nu (the values NASA's pages use). U0(mesh): starting Ux per cell, if not the
    uniform stream."""
    Um = float(np.linalg.norm(U)); k = 1.5 * (tu * Um) ** 2; om = k / (ratio * nu)
    u = "(%.12g %.12g %.12g)" % tuple(U); z = "type zeroGradient;"
    tabs = {
        "inlet": dict(U=f"type fixedValue; value uniform {u};", p=z, k=f"type fixedValue; value uniform {k:g};", omega=f"type fixedValue; value uniform {om:g};", nut="type calculated; value uniform 0;"),
        "far": dict(U=f"type freestreamVelocity; freestreamValue uniform {u}; value uniform {u};", p="type freestreamPressure; freestreamValue uniform 0; value uniform 0;",
                    k=f"type inletOutlet; inletValue uniform {k:g}; value uniform {k:g};", omega=f"type inletOutlet; inletValue uniform {om:g}; value uniform {om:g};", nut="type calculated; value uniform 0;"),
        "outlet": dict(U="type inletOutlet; inletValue uniform (0 0 0); value uniform (0 0 0);", p="type fixedValue; value uniform 0;", k=f"type inletOutlet; inletValue uniform {k:g}; value uniform {k:g};", omega=f"type inletOutlet; inletValue uniform {om:g}; value uniform {om:g};", nut="type calculated; value uniform 0;"),
        "wall": dict(U="type noSlip;", p=z, k="type fixedValue; value uniform 1e-14;", omega=f"type omegaWallFunction; value uniform {om:g};", nut="type nutLowReWallFunction; value uniform 0;"),
        "slip": {f: "type slip;" for f in ("U", "p", "k", "omega")} | {"nut": "type calculated; value uniform 0;"},
    }
    dims = dict(U="[0 1 -1 0 0 0 0]", p="[0 2 -2 0 0 0 0]", k="[0 2 -2 0 0 0 0]", omega="[0 0 -1 0 0 0 0]", nut="[0 2 -1 0 0 0 0]")
    init = dict(U=f"uniform {u}", p="uniform 0", k=f"uniform {k:g}", omega=f"uniform {om:g}", nut=f"uniform {ratio * nu:g}")
    for f in dims:
        pat = {n: (tabs[c][f] if isinstance(c, str) else c[f]) for n, c in bc.items()}
        pat[mesh.side] = mesh.sidebc
        fk.field(f"0/{f}", dims[f], internal(U0(mesh)) if f == "U" and U0 else init[f], pat, vector=f == "U")
    fk.transport(nu); fk.turbulence("kOmegaSST")
    fk.control("simpleFoam", iters, write_every=max(iters // 10, 1))
    fk.write("system/fvSchemes", SCHEMES % (gradU, divt, divt))
    fk.write("system/fvSolution", SOLUTION % (tol, tol, tol, rp, rU, rt))
    fk.sh("checkMesh -constant", "log.checkMesh", check=False)
    return fk.sh("simpleFoam", "log.simpleFoam")


def status():
    """Iterations and the last initial residual of each field."""
    t = Path("log.simpleFoam").read_text()
    n = re.findall(r"\nTime = (\d+)", t)
    c = re.findall(r"sum local = ([-\d.e+]+)", t)
    return dict(iterations=int(n[-1]), residuals=fk.final_residuals("log.simpleFoam"), mass_error=float(c[-1]), mesh_ok=fk.mesh_ok(),
                checkmesh_flags=[l.strip(" *")[:60] for l in Path("log.checkMesh").read_text().splitlines() if "***" in l])


def wall(mesh, b, side, nu, U, p):
    """Along a wall at block side j0/j1: node-mid x, y, unit tangent, p, tau (kinematic, signed
    along increasing i), y+ and face length, from the first cell (nut = 0 there)."""
    X, Y = mesh.blocks[b]; j = 0 if side == "j0" else -1
    x0, y0 = X[:, j], Y[:, j]; xm, ym = .5 * (x0[1:] + x0[:-1]), .5 * (y0[1:] + y0[:-1])
    dx, dy = np.diff(x0), np.diff(y0); L = np.hypot(dx, dy); tx, ty = dx / L, dy / L
    rx, ry = mesh.xc[b][:, j] - xm, mesh.yc[b][:, j] - ym
    h = np.abs(-rx * ty + ry * tx)
    ut = U[b][:, j, 0] * tx + U[b][:, j, 1] * ty
    tau = nu * ut / h
    return dict(x=xm, y=ym, tx=tx, ty=ty, L=L, p=p[b][:, j], tau=tau, yplus=h * np.sqrt(np.abs(tau)) / nu)


def column(mesh, b, x, A):
    """Arrays (y, A) at streamwise station x of block b whose i-lines run across the flow:
    each j row is interpolated in x at its own cell centres."""
    xc, yc = mesh.xc[b], mesh.yc[b]
    i = np.array([np.searchsorted(xc[:, j], x) for j in range(xc.shape[1])]).clip(1, xc.shape[0] - 1)
    j = np.arange(xc.shape[1]); w = (x - xc[i - 1, j]) / (xc[i, j] - xc[i - 1, j])
    f = lambda a: (1 - w).reshape((-1,) + (1,) * (a.ndim - 2)) * a[i - 1, j] + w.reshape((-1,) + (1,) * (a.ndim - 2)) * a[i, j]
    return f(yc), f(A)


def points(mesh, bs, xq, yq, A):
    """Cell values at arbitrary points: linear on the triangulated cell centres near them."""
    from scipy.interpolate import LinearNDInterpolator
    xs = np.concatenate([mesh.xc[b].ravel() for b in bs]); ys = np.concatenate([mesh.yc[b].ravel() for b in bs])
    a = np.concatenate([A[b].reshape(-1, *A[b].shape[2:]) for b in bs])
    m = (xs > np.min(xq) - .3) & (xs < np.max(xq) + .3) & (ys > np.min(yq) - .3) & (ys < np.max(yq) + .3)
    return LinearNDInterpolator(np.c_[xs[m], ys[m]], a[m])(np.c_[xq, yq])


def fan(jobs, script="build.py"):
    """Run `python3 script <args>` for every job at once, each in run/<name>; fail if one fails."""
    here = Path(".").resolve(); ps = []
    for name, args in jobs.items():
        d = here / "run" / name; d.mkdir(parents=True, exist_ok=True)
        ps.append((name, d, subprocess.Popen([sys.executable, str(here / script)] + [str(a) for a in args], cwd=d, stdout=open(d / "stdout", "w"), stderr=subprocess.STDOUT)))
    bad = []
    for name, d, p in ps:
        p.wait(); print("==", name, p.returncode, "\n" + (d / "stdout").read_text()[-3000:], flush=True)
        if p.returncode:
            bad.append(name)
    if bad:
        raise SystemExit(f"failed: {bad}")


def chain(root, levels, iters, mesh, look, bc, nu, **kw):
    """Coarse to fine: mesh(level) -> Mesh, look(m, nu, time) -> dict with 'row' (headline
    numbers) and optionally 'uref' (then nu keeps the Reynolds number on the measured speed:
    nu(uref)). Every level starts from the uniform state. Returns the finest."""
    import os
    root, uref, rows = Path(root), 1.0, []
    for lv, n in zip(levels, iters):
        d = root / f"run/s{lv}"; d.mkdir(parents=True, exist_ok=True); os.chdir(d)
        m, v = mesh(lv), nu(uref)
        sst(m, bc, v, iters=n, **kw)
        st, r, e = status(), look(m, v, None), look(m, v, latest(back=1))
        rows.append((m.ncells, *r["row"], *e["row"]))
        print(lv, ["%.5g" % a for a in rows[-1]], "uref", r.get("uref"), st, flush=True)
        used, uref = uref, r.get("uref", 1.0)
    os.chdir(root)
    return m, v, r, rows, st
