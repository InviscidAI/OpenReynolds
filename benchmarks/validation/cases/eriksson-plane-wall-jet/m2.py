"""Structured planar or wedge meshes from blockMesh, with exact node positions, and
reading a patch back so that a measured inlet profile can be put on it."""
import sys; sys.path[:0] = ["..", "../.."]
import re
from pathlib import Path
import numpy as np, foamkit as fk

def nodes(L, h0, h1, hmax, f=1.0, g=0.15):
    """Nodes 0..1 over a length L: cell size h0 and h1 at the ends, growing at rate g to at most
    hmax, all divided by f."""
    s = np.r_[0, np.geomspace(min(h0, h1) * 1e-2, L / 2, 4000)]
    x = np.unique(np.r_[s, L - s])
    h = np.minimum(np.minimum(h0 + g * x, h1 + g * (L - x)), hmax) / f
    c = np.r_[0, np.cumsum(np.diff(x) * 0.5 * (1 / h[1:] + 1 / h[:-1]))]
    n = max(2, int(round(c[-1])))
    out = np.interp(np.linspace(0, c[-1], n + 1), c, x) / L
    out[0], out[-1] = 0, 1
    return out

def mesh(xs, rs, blocks, vert, patch, axi=True, default=("walls", "wall"), cyclic=None, warp=None):
    """Blocks (i, j) of a tensor layout; vert(i, j) -> (x, r); patch(i, j, side) -> name or None for
    an outside edge (side W E S N), None going to `default`. A wedge when axi, else one cell thick."""
    a = np.radians(2.5); ids, pts = {}, []
    def vid(i, j, k):
        x, r = vert(i, j)
        if axi and r == 0:
            k = 0
        if (i, j, k) not in ids:
            z = (-1, 1)[k]
            pts.append((x, r, z * r * np.tan(a)) if axi else (x, r, z * 0.5))
            ids[i, j, k] = len(pts) - 1
        return ids[i, j, k]
    grad = lambda n: "(" + " ".join(f"({d:.10g} 1 1)" for d in np.diff(n)) + ")"
    B, faces, front, back = [], {}, [], []
    nb = {"W": (-1, 0), "E": (1, 0), "S": (0, -1), "N": (0, 1)}
    for i, j in sorted(blocks):
        c = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
        v = [vid(*p, 0) for p in c] + [vid(*p, 1) for p in c]
        B.append(f"hex ({' '.join(map(str, v))}) ({len(xs[i]) - 1} {len(rs[j]) - 1} 1) simpleGrading ({grad(xs[i])} {grad(rs[j])} 1)")
        back.append(v[:4]); front.append(v[4:])
        e = {"W": (0, 3, 7, 4), "E": (1, 2, 6, 5), "S": (0, 1, 5, 4), "N": (3, 2, 6, 7)}
        for s, q in e.items():
            if (i + nb[s][0], j + nb[s][1]) in blocks:
                continue
            q = [v[m] for m in q]
            if len(set(q)) < 3:
                continue
            nme = patch(i, j, s)
            if nme:
                faces.setdefault(nme, []).append(q)
    q = lambda fs: " ".join("(" + " ".join(map(str, f)) + ")" for f in fs)
    def entry(n, fs):
        if cyclic and n in cyclic:
            return f"{n} {{ type cyclic; neighbourPatch {cyclic[n]}; faces ({q(fs)}); }}"
        t = "wall" if n.startswith("wall") else "symmetryPlane" if n.startswith("sym") else "patch"
        return f"{n} {{ type {t}; faces ({q(fs)}); }}"
    fb = (f"back {{ type wedge; faces ({q(back)}); }} front {{ type wedge; faces ({q(front)}); }}" if axi
          else f"sides {{ type empty; faces ({q(back)} {q(front)}); }}")
    fk.control("simpleFoam", 1); s = Path("system/controlDict"); s.write_text(s.read_text().replace("binary", "ascii"))
    fk.steady()
    fk.write("system/blockMeshDict", "scale 1; vertices (" + "\n".join("(%.12g %.12g %.12g)" % p for p in pts) + ");\nblocks (" + "\n".join(B)
             + f");\nedges (); defaultPatch {{ name {default[0]}; type {default[1]}; }}\nboundary (" + "\n".join(entry(n, f) for n, f in faces.items()) + " " + fb + "); mergePatchPairs ();")
    fk.sh("rm -rf constant/polyMesh [1-9]* postProcessing; blockMesh", "log.blockMesh")
    if warp:
        p = Path("constant/polyMesh/points"); t = p.read_text()
        P = _points()
        head = t[:t.index("\n(\n")]
        p.write_text(head + "\n(\n" + "\n".join("(%.15g %.15g %.15g)" % tuple(r) for r in warp(P)) + "\n)\n")
    return fk.cells()

def _points():
    t = Path("constant/polyMesh/points").read_text(); t = t[t.index("\n(\n") + 3:]
    return np.array(re.findall(r"\(([-\d.e+]+) ([-\d.e+]+) ([-\d.e+]+)\)", t), float)

def centres(patch):
    """Face centres (mean of the vertices) of a patch, in face order."""
    P = _points()
    b = Path("constant/polyMesh/boundary").read_text()
    m = re.search(rf"\b{patch}\s*\{{(.*?)\}}", b, re.S).group(1)
    n, s = (int(re.search(rf"{k}\s+(\d+)", m).group(1)) for k in ("nFaces", "startFace"))
    t = Path("constant/polyMesh/faces").read_text(); t = t[t.index("\n(\n") + 3:]
    F = re.findall(r"\d+\(([\d ]+)\)", t)[s:s + n]
    return np.array([P[list(map(int, f.split()))].mean(0) for f in F])

def table(path):
    """A commented CSV as {column: array}."""
    l = [x for x in Path(path).read_text().splitlines() if x.strip() and x[0] != "#"]
    a = np.array([[float(v) for v in x.split(",")] for x in l[1:]])
    return {h: a[:, i] for i, h in enumerate(l[0].split(","))}

def uncell(a, wall=None):
    """Cell values sampled along a line (interp="cell": on a wedge, cellPoint loses the swirl at the
    points) as one point per cell, at the middle of its stretch; `wall` adds a zero at that coordinate."""
    cut = np.r_[0, np.where(np.any(np.diff(a[:, 1:], axis=0) != 0, axis=1))[0] + 1, len(a)]
    o = np.array([np.r_[a[i:j, 0].mean(), a[i, 1:]] for i, j in zip(cut[:-1], cut[1:])])
    if wall is not None:
        o = np.vstack([o, np.r_[wall, 0 * o[0, 1:]]]); o = o[np.argsort(o[:, 0])]
    return o

def steady(swirl=False, **k):
    """foamkit's steady setup with a pressure smoother that copes with long thin cells, at most 60
    sweeps, and (a wedge without swirl) no waiting for the round-off in the swirl component."""
    fk.steady(**k)
    p = Path("system/fvSolution"); t = p.read_text().replace("smoother GaussSeidel; tolerance", "smoother DICGaussSeidel; maxIter 60; tolerance")
    if not swirl:
        t = re.sub(r"(residualControl [^}]*?)\bU [-\d.e+]+;", r"\g<1>U 1;", t)
    p.write_text(t)

def scal(v):
    return "nonuniform List<scalar> %d(%s)" % (len(v), " ".join("%.8g" % x for x in v))

def vec(v):
    return "nonuniform List<vector> %d(%s)" % (len(v), " ".join("(%.8g %.8g %.8g)" % tuple(x) for x in v))

def fields(U0, k, om, inlet, walls="walls", extra=None, axi=True, uin=None, kin=None, oin=None, outlet="outlet", p_out=0.0):
    """0/ for a steady incompressible low-Reynolds-number k-omega run. `extra` maps a patch to the
    {field: entry} that replaces nothing else; uin, kin, oin are inlet entries when not uniform."""
    extra = extra or {}
    z = "type zeroGradient;"
    sides = {"front": "type wedge;", "back": "type wedge;"} if axi else {"sides": "type empty;"}
    W = {"U": "type noSlip;", "p": z, "k": "type fixedValue; value uniform 1e-14;",
         "omega": f"type omegaWallFunction; value uniform {om:g};", "nut": "type nutLowReWallFunction; value uniform 0;"}
    I = {"U": uin and f"type fixedValue; value {uin};" or f"type fixedValue; value uniform ({U0} 0 0);", "p": z,
         "k": f"type fixedValue; value {kin or 'uniform %g' % k};", "omega": f"type fixedValue; value {oin or 'uniform %g' % om};",
         "nut": "type calculated; value uniform 0;"}
    O = {"U": "type inletOutlet; inletValue uniform (0 0 0); value uniform (0 0 0);", "p": f"type fixedValue; value uniform {p_out};",
         "k": f"type inletOutlet; inletValue uniform {k:g}; value uniform {k:g};",
         "omega": f"type inletOutlet; inletValue uniform {om:g}; value uniform {om:g};", "nut": "type calculated; value uniform 0;"}
    iv = {"U": f"uniform ({U0} 0 0)", "p": "uniform 0", "k": f"uniform {k:g}", "omega": f"uniform {om:g}", "nut": "uniform 0"}
    dim = {"U": "[0 1 -1 0 0 0 0]", "p": "[0 2 -2 0 0 0 0]", "k": "[0 2 -2 0 0 0 0]", "omega": "[0 0 -1 0 0 0 0]", "nut": "[0 2 -1 0 0 0 0]"}
    for f in iv:
        bc = {}
        if walls: bc[f'"{walls}.*"'] = W[f]
        if inlet: bc[inlet] = I[f]
        if outlet: bc[outlet] = O[f]
        for p, e in extra.items():
            bc[p] = e[f] if f in e else e["*"]
        bc.update(sides)
        fk.field(f"0/{f}", dim[f], iv[f], bc, vector=f == "U")

def yplus(patch="wall"):
    out = fk.sh("simpleFoam -postProcess -func yPlus -latestTime", "log.yPlus", check=False)
    m = re.findall(rf"{patch}\S* y\+ : min = ([\d.e+-]+), max = ([\d.e+-]+), average = ([\d.e+-]+)", out)
    return max(float(x[1]) for x in m) if m else None

def mass_error():
    m = re.findall(r"sum local = ([\d.e+-]+), global = ([-\d.e+]+)", Path("log.simpleFoam").read_text())
    return abs(float(m[-1][1])) if m else None

def finish(cells, **kw):
    fk.meta(cells=int(cells), residuals=fk.final_residuals("log.simpleFoam"), mesh_ok=fk.mesh_ok(), continuity_global=mass_error(),
            yplus_max=yplus(), iterations=len(re.findall(r"^Time = ", Path("log.simpleFoam").read_text(), re.M)), solver_version="OpenFOAM v2512", **kw)
