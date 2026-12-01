"""Structured 2D/axisymmetric meshes and HiSA dictionaries (a copy sits in each compressible case).

HiSA 1.13 (gitlab.com/hisa/hisa, in the workspace image): implicit density-based RANS.
Scheme and solver entries are those of HiSA's own ONERA M6 example, except that the
turbulence convection is second-order (limitedLinear) instead of upwind.
"""
import os, re, sys, multiprocessing as mp
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import foamkit as fk

R, GAM, CP, CV = 287.05, 1.4, 1004.675, 717.625
mu_s = lambda T: 1.458e-6 * T**1.5 / (T + 110.4)

# ---- one-dimensional spacing -------------------------------------------------------
def ratio(n, first, length):
    lo, hi = 0.5, 3.0
    for _ in range(100):
        r = (lo + hi) / 2
        s = n if abs(r - 1) < 1e-9 else (r**n - 1) / (r - 1)
        lo, hi = (r, hi) if first * s < length else (lo, r)
    return r

def geo(n, first, length):
    """n cells on [0, length], the first of size `first`, geometric."""
    if first * n >= length:
        return np.linspace(0, length, n + 1)
    r = ratio(n, first, length)
    x = first * (r ** np.arange(n + 1) - 1) / (r - 1)
    return x * length / x[-1]

def both(n, a, b, length):
    """n cells on [0, length], size a at the start and b at the end (tanh, Vinokur)."""
    A, B = np.sqrt(b / a), 1 / (n * np.sqrt(a * b) / length)
    lo, hi = 1e-6, 60.0
    for _ in range(200):
        d = (lo + hi) / 2
        lo, hi = (d, hi) if np.sinh(d) / d < B else (lo, d)
    s = np.arange(n + 1) / n
    if B <= 1:
        return s * length
    u = 0.5 * (1 + np.tanh(d * (s - 0.5)) / np.tanh(d / 2))
    return length * u / (A + (1 - A) * u)

def spaced(n, x, dens):
    """n+1 points on [x[0], x[-1]] with local cell size proportional to 1/dens(x)."""
    c = np.r_[0, np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(x))]
    return np.interp(np.linspace(0, c[-1], n + 1), c, x)

# ---- mesh ---------------------------------------------------------------------------
def write_mesh(blocks, wedge=False, half=np.radians(1.0), dz=None):
    """blocks: list of (X, Y, tags); X, Y node arrays [i, j], i x j right-handed;
    tags = {'i0','i1','j0','j1': patch name}, missing = block interface.
    A name may be a function (xmid, ymid) -> name. A patch called *wall* is type wall.
    In a wedge a block edge on y = 0 collapses onto the axis."""
    from scipy.spatial import cKDTree
    P = np.vstack([np.c_[X.ravel(), Y.ravel()] for X, Y, _ in blocks])
    size = np.ptp(P, axis=0).max()
    t = cKDTree(P)
    parent = np.arange(len(P))
    for a, b in t.query_pairs(1e-9 * size, output_type="ndarray"):
        lo, hi = min(parent[a], parent[b]), max(parent[a], parent[b])
        parent[parent == hi] = lo if parent[a] != parent[b] else hi
    uniq, ids = np.unique(parent, return_inverse=True)
    P = P[uniq]
    n2 = len(P)
    quads, edges_tag, off = [], {}, 0
    for X, Y, tags in blocks:
        ni, nj = X.shape
        N = ids[off:off + ni * nj].reshape(ni, nj); off += ni * nj
        quads.append(np.stack([N[:-1, :-1], N[1:, :-1], N[1:, 1:], N[:-1, 1:]], -1).reshape(-1, 4))
        for k, e in (("i0", N[0]), ("i1", N[-1]), ("j0", N[:, 0]), ("j1", N[:, -1])):
            if tags.get(k):
                for a, b in zip(e[:-1], e[1:]):
                    nm = tags[k]
                    edges_tag[(min(a, b), max(a, b))] = nm if isinstance(nm, str) else nm(*(P[a] + P[b]) / 2)
    Q = np.vstack(quads)
    nc = len(Q)
    axis = np.abs(P[:, 1]) < 1e-10 * size if wedge else np.zeros(n2, bool)
    if wedge:
        pf = np.c_[P[:, 0], P[:, 1], P[:, 1] * np.tan(half)]  # the mid-plane y is the radius
        pb = pf * [1, 1, -1]
        pts = np.vstack([pb, pf])
    else:
        dz = dz or 0.01 * size
        pts = np.vstack([np.c_[P, np.zeros(n2) - dz / 2], np.c_[P, np.zeros(n2) + dz / 2]])
    up = np.arange(n2) + n2
    up[axis] = np.where(axis)[0]  # on the axis front and back are one point
    e2c = {}
    for c, q in enumerate(Q):
        for k in range(4):
            a, b = int(q[k]), int(q[(k + 1) % 4])
            if a != b and not (axis[a] and axis[b]):
                e2c.setdefault((min(a, b), max(a, b)), []).append((c, a, b))
    def side(a, b):  # outward normal for the cell that traverses a->b counterclockwise
        f = [a, b, up[b], up[a]]
        return list(dict.fromkeys(int(v) for v in f))
    internal, bound = [], {}
    for k, cs in e2c.items():
        if len(cs) == 2:
            (c0, a, b), (c1, _, _) = sorted(cs)
            internal.append((c0, c1, side(a, b)))
        else:
            c, a, b = cs[0]
            bound.setdefault(edges_tag.get(k, "untagged"), []).append((c, side(a, b)))
    if "untagged" in bound:
        bad = [tuple(P[[v for v in f if v < n2]].mean(0)) for _, f in bound["untagged"]]
        raise SystemExit(f"{len(bad)} boundary edges without a patch, near {bad[:3]}")
    internal.sort(key=lambda t: (t[0], t[1]))
    front, back = [], []
    for c, q in enumerate(Q):
        q = [int(v) for v in dict.fromkeys(q.tolist())]
        front.append((c, list(dict.fromkeys(int(up[v]) for v in q))))
        back.append((c, q[::-1]))
    names = sorted(bound)
    patches = [(n, "wall" if "wall" in n else "patch", bound[n]) for n in names]
    if wedge:
        patches += [("back", "wedge", back), ("front", "wedge", front)]
    else:
        patches += [("sides", "empty", back + front)]
    faces = [f for _, _, f in internal]; owner = [o for o, _, _ in internal]; neigh = [n for _, n, _ in internal]
    B = ""
    for n, ty, fl in patches:
        fl = sorted(fl, key=lambda t: t[0])
        B += f"{n} {{ type {ty}; nFaces {len(fl)}; startFace {len(faces)}; }}\n"
        faces += [f for _, f in fl]; owner += [c for c, _ in fl]
    used = np.unique(np.concatenate([np.asarray(f) for f in faces]))
    new = -np.ones(2 * n2, int); new[used] = np.arange(len(used))
    d = Path("constant/polyMesh"); d.mkdir(parents=True, exist_ok=True)
    def w(name, cls, body, note=""):
        (d / name).write_text(f"FoamFile {{ version 2.0; format ascii; class {cls}; {note}location \"constant/polyMesh\"; object {name}; }}\n{body}\n")
    w("points", "vectorField", f"{len(used)}\n(\n" + "\n".join("(%.15g %.15g %.15g)" % tuple(p) for p in pts[used]) + "\n)")
    w("faces", "faceList", f"{len(faces)}\n(\n" + "\n".join(f"{len(f)}({' '.join(str(new[v]) for v in f)})" for f in faces) + "\n)")
    nt = f"note \"nPoints:{len(used)} nCells:{nc} nFaces:{len(faces)} nInternalFaces:{len(internal)}\"; "
    w("owner", "labelList", f"{len(owner)}\n(\n" + "\n".join(map(str, owner)) + "\n)", nt)
    w("neighbour", "labelList", f"{len(neigh)}\n(\n" + "\n".join(map(str, neigh)) + "\n)", nt)
    w("boundary", "polyBoundaryMesh", f"{len(patches)}\n(\n{B})")
    fk.write("system/controlDict", "application hisa; startTime 0; endTime 1; deltaT 1; writeInterval 1;")
    fk.write("system/fvSchemes", "ddtSchemes { default steadyState; } gradSchemes { default Gauss linear; } divSchemes { default none; } laplacianSchemes { default Gauss linear corrected; } interpolationSchemes { default linear; } snGradSchemes { default corrected; }"); fk.write("system/fvSolution", "")
    out = fk.sh("checkMesh -constant", "log.checkMesh", check=False)
    for k in ("Max aspect ratio", "non-orthogonality Max", "Max skewness", "Mesh OK", "***"):
        print("\n".join(l for l in out.splitlines() if k in l)[:600], flush=True)
    return nc

# ---- HiSA case ----------------------------------------------------------------------
SCHEMES = """fluxScheme AUSMPlusUp; lowMachAusm {low};
ddtSchemes {{ default bounded dualTime rPseudoDeltaT steadyState; }}
gradSchemes {{ default faceLeastSquares linear; grad(k) cellLimited Gauss linear 0.1; grad(omega) cellLimited Gauss linear 0.1; grad(nuTilda) cellLimited Gauss linear 0.1; }}
divSchemes {{ default none; div(tauMC) Gauss linear;
  div(phi,k) bounded Gauss limitedLinear 1; div(phi,omega) bounded Gauss limitedLinear 1; div(phi,nuTilda) bounded Gauss limitedLinear 1;
  div(phi,R) bounded Gauss limitedLinear 1; }}
laplacianSchemes {{ default Gauss linear corrected; laplacian(muEff,U) Gauss linear compact; laplacian(alphaEff,e) Gauss linear compact; }}
interpolationSchemes {{ default linear; reconstruct(rho) {rec}; reconstruct(U) {rec}; reconstruct(T) {rec}; }}
snGradSchemes {{ default corrected; }}
wallDist {{ method meshWave; }}
"""
SOLUTION = """solvers {{ "(k|omega|nuTilda|rPseudoDeltaT)" {{ solver smoothSolver; smoother symGaussSeidel; tolerance 1e-14; relTol 0.1; minIter 1; }}
 "(k|omega|nuTilda|rPseudoDeltaT)Final" {{ solver smoothSolver; smoother symGaussSeidel; tolerance 1e-14; relTol 0.1; minIter 1; }} }}
relaxationFactors {{ equations {{ "(k|omega|nuTilda)" {rt}; }} }}
flowSolver {{ solver GMRES; GMRES {{ inviscidJacobian LaxFriedrichs; viscousJacobian laplacian; preconditioner LUSGS;
  maxIter 20; nKrylov 8; solverTolRel 1e-1 (1e-1 1e-1 1e-1) 1e-1; }} }}
pseudoTime {{ pseudoTol {tol:g} ({tol:g} {tol:g} {tol:g}) {tol:g}; pseudoCoNum {co0:g}; pseudoCoNumMax {co:g}; localTimestepping true; }}
"""

def hisa_case(end, co=50, co0=0.5, rec="wVanLeer", tol=1e-9, rt=0.7, low="false", turb="kOmegaSST", laminar=False, cp=CP, write_every=None, molw=None, prt=0.85, transport=None):
    fk.write("system/fvSchemes", SCHEMES.format(low=low, rec=rec))
    fk.write("system/fvSolution", SOLUTION.format(tol=tol, co=co, co0=co0, rt=rt))
    tr = transport or "transport { As 1.458e-6; Ts 110.4; }"
    kind = "const" if "mu " in tr else "sutherland"
    fk.write("constant/thermophysicalProperties", f"""thermoType {{ type hePsiThermo; mixture pureMixture; transport {kind}; thermo hConst; equationOfState perfectGas; specie specie; energy sensibleInternalEnergy; }}
mixture {{ specie {{ molWeight {molw or 8314.462618/R:.8g}; }} thermodynamics {{ Cp {cp}; Hf 0; }} {tr} }}
""")
    fk.turbulence("laminar" if laminar else turb)
    fk.control("hisa", end, 1, write_every or end, functions="" if laminar else """
 yp { type yPlus; libs (fieldFunctionObjects); writeControl writeTime; log true; }
 wss { type wallShearStress; libs (fieldFunctionObjects); writeControl writeTime; log false; }
 whf { type wallHeatFlux; libs (fieldFunctionObjects); writeControl writeTime; log false; qr none; }""")
    s = Path("system/controlDict").read_text().replace("writeFormat binary", "writeFormat ascii")
    Path("system/controlDict").write_text(s)

WEDGE = {"front": "type wedge;", "back": "type wedge;"}
PLANE = {"sides": "type empty;"}

def fields(U, p, T, k, om, bc, side, f0=None):
    """bc: patch -> dict with any of U p T k omega nut alphat (bodies); side = WEDGE or PLANE."""
    z = "type zeroGradient;"
    dim = {"U": "[0 1 -1 0 0 0 0]", "p": "[1 -1 -2 0 0 0 0]", "T": "[0 0 0 1 0 0 0]", "k": "[0 2 -2 0 0 0 0]",
           "omega": "[0 0 -1 0 0 0 0]", "nut": "[0 2 -1 0 0 0 0]", "alphat": "[1 -1 -1 0 0 0 0]"}
    init = {"U": f"uniform ({U[0]} {U[1]} 0)", "p": f"uniform {p:.10g}", "T": f"uniform {T:.10g}", "k": f"uniform {k:.6g}",
            "omega": f"uniform {om:.6g}", "nut": f"uniform {k/om:.6g}", "alphat": "uniform 0"}
    if f0: init.update(f0)
    for f in dim:
        b = {n: d.get(f, ("type calculated; value uniform 0;" if f in ("nut", "alphat") else z)) for n, d in bc.items()}
        fk.field(f"0/{f}", dim[f], init[f], {**b, **side}, vector=f == "U")

def far(U, p, T, k, om, kind="Farfield"):
    """characteristicFarfield*, or kind="PressureInletOutlet": total p, T in, static p out."""
    r = f"U ({U[0]} {U[1]} 0); p {p:.10g}; T {T:.10g};"
    d = {f: f"type characteristic{kind}{n}; {r} value uniform {v};" for f, n, v in
         (("U", "Velocity", f"({U[0]} {U[1]} 0)"), ("p", "Pressure", f"{p:.10g}"), ("T", "Temperature", f"{T:.10g}"))}
    d["k"] = f"type inletOutlet; inletValue uniform {k:.6g}; value uniform {k:.6g};"
    d["omega"] = f"type inletOutlet; inletValue uniform {om:.6g}; value uniform {om:.6g};"
    return d

def fixed(U, p, T, k, om):
    v = lambda s: f"type fixedValue; value uniform {s};"
    return {"U": v(f"({U[0]} {U[1]} 0)"), "p": v(f"{p:.10g}"), "T": v(f"{T:.10g}"), "k": v(f"{k:.6g}"), "omega": v(f"{om:.6g}")}

def wall(T=None, om=1e6):
    """No-slip, resolved to y+ < 1. T None = adiabatic."""
    return {"U": "type boundaryCorrectedFixedValue; value uniform (0 0 0);",
            "p": "type characteristicWallPressure; value uniform 1e5;",
            "T": f"type fixedValue; value uniform {T};" if T else "type characteristicWallTemperature; value uniform 300;",
            "k": "type fixedValue; value uniform 1e-12;", "omega": f"type omegaWallFunction; value uniform {om:g};",
            "nut": "type nutLowReWallFunction; value uniform 0;", "alphat": "type fixedValue; value uniform 0;"}

def slip():
    return {"U": "type slip;", "p": "type characteristicWallPressure; value uniform 1e5;", "T": "type characteristicWallTemperature; value uniform 300;"}

def turb_in(U, I, visc_ratio, nu):
    k = 1.5 * (I * U) ** 2
    return k, k / (visc_ratio * nu)

def latest():
    return sorted((p for p in Path(".").iterdir() if re.fullmatch(r"[\d.]+", p.name) and p.name != "0"), key=lambda p: float(p.name))[-1].name

def patch(name, names=("p", "T", "wallShearStress", "wallHeatFlux", "yPlus")):
    """{x, y, p, T, ...} at the face centres of a patch at the latest time, in x order."""
    fs = [n for n in names if Path(latest(), n).exists()]
    fk.write(f"system/surf_{name}", f"""type surfaces; libs (sampling); interpolationScheme cell; surfaceFormat raw;
writeControl writeTime; fields ({' '.join(fs)}); surfaces {{ {name} {{ type patch; patches ({name}); interpolate false; }} }}
""")
    fk.sh(f"postProcess -func surf_{name} -latestTime", f"log.surf_{name}")
    t = sorted(Path(f"postProcessing/surf_{name}").iterdir(), key=lambda p: float(p.name))[-1]
    d = {}
    for n in fs:
        f = [g for g in list(t.rglob("*.raw")) if re.search(rf"(^|_){n}(_|\.|$)", g.name)][0]
        a = np.loadtxt(f, comments="#", ndmin=2)
        o = np.argsort(a[:, 0], kind="stable")
        d["x"], d["y"] = a[o, 0], np.where(a[o, 1] < 0, -1, 1) * np.hypot(a[o, 1], a[o, 2])
        d[n] = a[o, 3] if a.shape[1] == 4 else a[o, 3:]
    return d

def monitor(pts, field="p", every=100):
    """Add a probe function to the case just written; history() reads it back."""
    d = Path("system/controlDict")
    d.write_text(d.read_text().replace("functions {", f"""functions {{ mon {{ type probes; libs (sampling); fields ({field}); writeControl timeStep; writeInterval {every};
 probeLocations ({' '.join('(%.9g %.9g %.9g)' % tuple(q) for q in pts)}); }} """, 1))

def history(field="p"):
    """Iteration, then one column per probe (x component for a vector)."""
    t = chr(10).join(f.read_text() for f in sorted(Path("postProcessing/mon").rglob(field), key=lambda f: float(f.parent.name))).replace("(", " ").replace(")", " ")
    a = np.array([[float(v) for v in l.split()] for l in t.splitlines() if l.strip() and not l.startswith("#")])
    return np.c_[a[:, :1], a[:, 1::3]] if field == "U" else a

def two_stage(n1, n2, floor):
    """n1 iterations with HiSA's own pseudo-Courant control, then n2 with the pseudo-Courant
    number held at or above `floor`: the control drifts down when the limiter chatters."""
    def end(n, start):
        d = Path("system/controlDict")
        d.write_text(re.sub(r"endTime [^;]*;", f"endTime {n};", re.sub(r"writeInterval \d+; purgeWrite", f"writeInterval {n - start}; purgeWrite", re.sub(r"startFrom \w+;", "startFrom latestTime;", d.read_text()), count=1), count=1))
    end(n1, 0); fk.solve("hisa", parallel=False)
    v = Path("system/fvSolution"); v.write_text(v.read_text().replace("pseudoTime {", f"pseudoTime {{ pseudoCoNumMin {floor:g};"))
    end(n1 + n2, n1); t = Path("log.hisa").read_text(errors="replace")
    fk.solve("hisa", parallel=False, log="log.hisa2")
    Path("log.hisa").write_text(t + Path("log.hisa2").read_text(errors="replace"))

def lines(name, d, names, n=600, axis="xyz"):
    """fk.sample_lines with plain floats. {line: rows} of position then components."""
    d = {k: (tuple(float(v) for v in a), tuple(float(v) for v in b)) for k, (a, b) in d.items()}
    fk.sh(f"rm -rf postProcessing/{name}")
    out = fk.sample_lines(name, d, names, n=n, axis=axis)
    # the raw file orders its columns as its own name says (scalars first); put them in the asked order
    t = sorted(Path(f"postProcessing/{name}").iterdir(), key=lambda p: float(p.name))[-1]
    for k in d:
        fs = sorted(t.glob(f"{k}_*.xy"))
        order = [m for f in fs for m in f.stem[len(k) + 1:].split("_")]
        np0 = out[k].shape[1] - sum(3 if m == "U" else 1 for m in order)
        col, c = {}, np0
        for m in order:
            w = 3 if m == "U" else 1
            col[m] = out[k][:, c:c + w]; c += w
        out[k] = np.hstack([out[k][:, :np0]] + [col[m] for m in names])
    return out

def mesh_note():
    """What checkMesh complained about, if anything."""
    t = Path("log.checkMesh").read_text()
    return "Mesh OK" if "Mesh OK" in t else "; ".join(l.strip() for l in t.splitlines() if "***" in l)

def residuals(log="log.hisa"):
    """First, largest and last outer residual (all equations together), and the iteration count."""
    r = [float(v) for v in re.findall(r"GMRES iteration: 0   Residual: ([\d.eE+-]+)", Path(log).read_text(errors="replace"))]
    return dict(first=r[0], peak=max(r), last=r[-1], iterations=len(r))

# ---- several grids side by side ------------------------------------------------------
def _go(a):
    fn, f, name = a
    d = Path("runs") / name
    d.mkdir(parents=True, exist_ok=True)
    os.chdir(d)
    sys.stdout = open("log.build", "w", buffering=1)
    try:
        return fn(f)
    except BaseException as e:
        import traceback
        traceback.print_exc(file=sys.stdout); print("FAILED", repr(e), flush=True)
        return None

def side_by_side(fn, args, names=None):
    """Run fn(arg) for every arg in its own directory and process. Fails if any failed."""
    names = names or [str(a) for a in args]
    with mp.get_context("fork").Pool(len(args)) as p:
        out = p.map(_go, [(fn, a, n) for a, n in zip(args, names)], chunksize=1)
    Path("out").mkdir(exist_ok=True)
    for n in names:
        print("=====", n); print(Path("runs", n, "log.build").read_text(errors="replace")[-3000:])
        lg = Path("runs", n, "log.hisa")
        if lg.exists():
            print(lg.read_text(errors="replace")[-1500:])
    if any(o is None for o in out):
        raise SystemExit("a run failed")
    return out

def jet_blocks(inner, outer, xin, rfar, xend, f, hw=6e-5, nA=80, nE=16, nB=70, nx=170, nxin=90, grow=0.02, hx=0.03, blend=40.0):
    """Nozzle interior, exterior above it, and one downstream block, in exit radii.
    The exit plane is x = 0, the lip is r = 1 to outer(0)."""
    from scipy.interpolate import PchipInterpolator
    n = lambda v: int(round(v * f))
    ri, ro = PchipInterpolator(inner[:, 0], inner[:, 1]), PchipInterpolator(outer[:, 0], outer[:, 1])
    h = hw / f
    rl = float(ro(0.0))
    xA = np.unique(np.r_[inner[0, 0], -geo(n(nxin), hx / f, -inner[0, 0])[::-1][1:], 0.0])
    sA = 1 - geo(n(nA), h, 1.0)[::-1]
    A = (np.repeat(xA[:, None], len(sA), 1), ri(xA)[:, None] * sA[None, :])
    xB = -geo(n(nxin), hx / f, -xin)[::-1]
    rB = ro(np.maximum(xB, outer[0, 0]))
    sB = geo(n(nB), h, rfar - rl)
    B = (np.repeat(xB[:, None], len(sB), 1), rB[:, None] + (rfar - rB)[:, None] * (sB / sB[-1])[None, :])
    r1 = A[1][-1][-1]
    sE = both(n(nE), h, h, rl - r1)
    y0 = np.r_[A[1][-1], r1 + sE[1:-1], B[1][-1]]
    N = len(y0) - 1
    xF = geo(n(nx), hx / f, xend)
    lo, hi = 1e-3, 30.0
    for _ in range(100):
        b = (lo + hi) / 2
        lo, hi = (b, hi) if rfar * np.sinh(b / N) / np.sinh(b) > grow / f else (lo, b)
    yd = rfar * np.sinh(b * np.arange(N + 1) / N) / np.sinh(b)
    wt = 1 - np.exp(-(xF / blend) ** 1.5)
    F = (np.repeat(xF[:, None], N + 1, 1), y0[None, :] * (1 - wt)[:, None] + yd[None, :] * wt[:, None])
    return [(*A, {"i0": "inlet", "j0": "axis", "j1": "wall_nozzle"}), (*B, {"i0": "far", "j0": "wall_outer", "j1": "far"}),
            (*F, {"i0": "wall_base", "i1": "outlet", "j0": "axis", "j1": "far"})]

def nonuniform(a):
    a = np.asarray(a)
    if a.ndim == 1:
        return f"nonuniform List<scalar>\n{len(a)}\n(\n" + "\n".join("%.9g" % v for v in a) + "\n)"
    return f"nonuniform List<vector>\n{len(a)}\n(\n" + "\n".join("(%.9g %.9g %.9g)" % tuple(v) for v in a) + "\n)"

def centres(blocks):
    """Cell centres in the order write_mesh numbers cells, one array per block."""
    q = lambda Z: ((Z[1:, 1:] + Z[:-1, 1:] + Z[1:, :-1] + Z[:-1, :-1]) / 4).ravel()
    return [(q(X), q(Y)) for X, Y, _ in blocks]

def nozzle_1d(x, area, xt, pt, Tt):
    """One-dimensional isentropic start for a choked nozzle with its throat at xt: U, p, T at x."""
    at = area.min()
    m = np.linspace(0.005, 6, 6000)
    ar = (1 / m) * ((1 + 0.2 * m * m) / 1.2) ** 3
    sub, sup = m <= 1, m >= 1
    M = np.where(x < xt, np.interp(area / at, ar[sub][::-1], m[sub][::-1]), np.interp(area / at, ar[sup], m[sup]))
    T = Tt / (1 + 0.2 * M * M)
    return M * np.sqrt(GAM * R * T), pt * (T / Tt) ** 3.5, T

# ---- grids one after another, each started from the one before --------------------------
def read_internal(name, t):
    """internalField of an ascii field, as an array of cells."""
    s = Path(t, name).read_text()
    m = re.search(r"internalField\s+nonuniform List<(scalar|vector)>\s*(\d+)\s*\(", s)
    n = int(m.group(2))
    a = np.array(s[m.end():].replace("(", " ").replace(")", " ").split()[: n * (3 if m.group(1) == "vector" else 1)], float)
    return a.reshape(n, 3) if m.group(1) == "vector" else a

def prolong(prev, blocks, names=("U", "p", "T", "k", "omega")):
    """Start fields for `blocks` from a finished run on a coarser grid of the same topology:
    bilinear in each block's own index space. prev = (directory, [(ni, nj) cells of its blocks])."""
    from scipy.interpolate import RegularGridInterpolator
    d, shp = prev
    t = sorted((p for p in Path(d).iterdir() if re.fullmatch(r"\d+", p.name) and p.name != "0"), key=lambda p: int(p.name))[-1]
    out = {}
    for nm in names:
        a, o, parts = read_internal(nm, t), 0, []
        for (ni, nj), (X, Y, _) in zip(shp, blocks):
            b = a[o:o + ni * nj].reshape(ni, nj, -1); o += ni * nj
            mi, mj = X.shape[0] - 1, X.shape[1] - 1
            c = lambda n: (np.arange(n) + 0.5) / n
            f = RegularGridInterpolator((c(ni), c(nj)), b, bounds_error=False, fill_value=None)
            I, J = np.meshgrid(np.clip(c(mi), c(ni)[0], c(ni)[-1]), np.clip(c(mj), c(nj)[0], c(nj)[-1]), indexing="ij")
            parts.append(f(np.c_[I.ravel(), J.ravel()]).reshape(mi * mj, -1))
        v = np.vstack(parts)
        out[nm] = nonuniform(v if v.shape[1] == 3 else v[:, 0])
    return out

def shapes(blocks):
    return [(X.shape[0] - 1, X.shape[1] - 1) for X, _, _ in blocks]

def in_turn(fn, fs):
    """fn(f, prev) for every grid in turn, each in runs/<f>; its result carries 'shapes'."""
    prev, out = None, []
    for f in fs:
        with mp.get_context("fork").Pool(1) as p:
            r = p.apply(_go, ((fn, (f, prev), str(f)),))
        print("=====", f); print(Path("runs", str(f), "log.build").read_text(errors="replace")[-3000:])
        lg = Path("runs", str(f), "log.hisa")
        if lg.exists():
            print(lg.read_text(errors="replace")[-1200:], flush=True)
        if r is None:
            raise SystemExit(f"grid {f} failed")
        out.append(r); prev = (str(Path("runs", str(f)).resolve()), r["shapes"])
    Path("out").mkdir(exist_ok=True)
    return out
