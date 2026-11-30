"""Two-phase (water/air) case writer shared, by copy, between the free-surface cases.

interIsoFoam (geometric VOF, plicRDF) with p_rgh, incompressible. Ordinary dictionaries.
"""
import sys; sys.path.insert(0, "..")
import os, re, subprocess
from pathlib import Path
import numpy as np, foamkit as fk

G = 9.81
WATER = (998.2, 1.004e-6)
AIR = (1.204, 1.516e-5)
SIGMA = 0.0728

def props(water=WATER, air=AIR, sigma=SIGMA, g=(0, 0, -G), model="laminar"):
    fk.write("constant/transportProperties", f"""phases (water air);
water {{ transportModel Newtonian; nu {water[1]:.8g}; rho {water[0]:.8g}; }}
air {{ transportModel Newtonian; nu {air[1]:.8g}; rho {air[0]:.8g}; }}
sigma {sigma:g};
""")
    fk.write("constant/g", f"dimensions [0 1 -2 0 0 0 0]; value ({g[0]:g} {g[1]:g} {g[2]:g});\n", "uniformDimensionedVectorField")
    fk.turbulence(model)

def numerics(maxCo=0.3, nonorth=0, solver="interIsoFoam", extra_controls=""):
    fk.write("system/fvSchemes", """ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes { default none;
  div(rhoPhi,U) Gauss limitedLinearV 1; div(phi,alpha) Gauss vanLeer; div(phirb,alpha) Gauss linear;
  div(phi,k) Gauss limitedLinear 1; div(phi,omega) Gauss limitedLinear 1;
  div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
wallDist { method meshWave; }
""")
    fk.write("system/fvSolution", f"""solvers {{
  "alpha.water.*" {{ nAlphaBounds 3; snapTol 1e-12; clip true; surfCellTol 1e-6; isoFaceTol 1e-6;
    reconstructionScheme plicRDF; nAlphaCorr 2; nAlphaSubCycles 1; cAlpha 1; MULESCorr yes; nLimiterIter 5;
    solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0; }}
  "pcorr.*" {{ solver PCG; preconditioner DIC; tolerance 1e-5; relTol 0; }}
  p_rgh {{ solver PCG; preconditioner {{ preconditioner GAMG; smoother DICGaussSeidel; nVcycles 1; tolerance 1e-9; relTol 0; }} tolerance 1e-6; relTol 0.01; }}
  p_rghFinal {{ $p_rgh; tolerance 1e-7; relTol 0; }}
  "(U|k|omega).*" {{ solver smoothSolver; smoother symGaussSeidel; tolerance 1e-7; relTol 0; }}
}}
PIMPLE {{ momentumPredictor no; nOuterCorrectors 1; nCorrectors 3; nNonOrthogonalCorrectors {nonorth}; {extra_controls} }}
relaxationFactors {{ equations {{ ".*" 1; }} }}
""")

def control(end, dt0, write, functions="", maxCo=0.3, app="interIsoFoam", libs="", max_dt=1.0, maxAlphaCo=None):
    fk.control(app, end, dt=dt0, write_every=write, functions=functions, write_control="adjustableRunTime",
               extra=f"adjustTimeStep yes; maxCo {maxCo}; maxAlphaCo {maxAlphaCo or maxCo}; maxDeltaT {max_dt:g}; {libs}")

def gauges(name, locs, dt):
    """Water column height above the lowest boundary under each location (interfaceHeight)."""
    pts = " ".join(f"({x:.6g} {y:.6g} {z:.6g})" for x, y, z in locs)
    return (f"{name} {{ type interfaceHeight; libs (fieldFunctionObjects); alpha alpha.water; locations ({pts}); "
            f"interpolationScheme cellPoint; liquid true; executeControl runTime; executeInterval {dt:g}; writeControl runTime; writeInterval {dt:g}; }}\n")

def wall_probes(name, patch, pts, dt, field="p"):
    p = " ".join(f"({x:.6g} {y:.6g} {z:.6g})" for x, y, z in pts)
    return (f"{name} {{ type patchProbes; libs (sampling); patches ({patch}); fields ({field}); interpolationScheme cell; "
            f"probeLocations ({p}); executeControl runTime; executeInterval {dt:g}; writeControl runTime; writeInterval {dt:g}; }}\n")

def read_gauges(name):
    """t, and the liquid height above the bottom at each location."""
    rows = []
    for d in sorted(Path(f"postProcessing/{name}").iterdir(), key=lambda p: float(p.name)):
        f = d / "height.dat"
        for l in f.read_text().splitlines():
            if l and not l.startswith("#"):
                rows.append([float(v) for v in l.split()])
    a = np.array(rows)
    return a[:, 0], a[:, 1::2]

def read_probes(name, field="p"):
    rows = []
    for d in sorted(Path(f"postProcessing/{name}").iterdir(), key=lambda p: float(p.name)):
        for l in (d / field).read_text().splitlines():
            if l.strip() and not l.startswith("#"):
                rows.append([float(v) for v in re.sub(r"[()]", " ", l).split()])
    a = np.array(rows)
    return a[:, 0], a[:, 1:]

def centres():
    """Cell centres and volumes, read back from what OpenFOAM computes for this mesh."""
    fk.sh("postProcess -func writeCellCentres -time 0 && postProcess -func writeCellVolumes -time 0", "log.centres")
    def rd(n, nc):
        t = Path(f"0/{n}").read_bytes()
        m = re.search(rb"internalField\s+nonuniform List<\w+>\s*(\d+)\s*\(", t)
        k = int(m.group(1))
        if b"format      binary" in t[:700] or b"binary" in t[:700]:
            return np.frombuffer(t, "<f8", k * nc, m.end()).reshape(k, nc)
        body = t[m.end():t.index(b"\n)", m.end())].replace(b"(", b" ").replace(b")", b" ")
        return np.array(body.split(), float).reshape(k, nc)
    return rd("C", 3), rd("V", 1)[:, 0]

def nonuniform(a):
    a = np.asarray(a)
    if a.ndim == 1:
        return f"nonuniform List<scalar> {len(a)}(\n" + "\n".join("%.8g" % v for v in a) + "\n)"
    return f"nonuniform List<vector> {len(a)}(\n" + "\n".join("(%.8g %.8g %.8g)" % tuple(v) for v in a) + "\n)"

def fields(patches, alpha="uniform 0", U="uniform (0 0 0)", ras=None):
    """patches: name -> 'wall' | 'slip' | 'atm' | 'empty' | 'wedge' | 'sym' or a dict(U=, p=, a=)."""
    wallU = "type noSlip;"
    kinds = {
        "wall": dict(U=wallU, p="type fixedFluxPressure; value uniform 0;", a="type zeroGradient;", k="type kqRWallFunction; value uniform 1e-6;", o="type omegaWallFunction; value uniform 10;", n="type nutkWallFunction; value uniform 0;"),
        "slip": dict(U="type slip;", p="type fixedFluxPressure; value uniform 0;", a="type zeroGradient;", k="type zeroGradient;", o="type zeroGradient;", n="type calculated; value uniform 0;"),
        "atm": dict(U="type pressureInletOutletVelocity; value uniform (0 0 0);", p="type totalPressure; p0 uniform 0; value uniform 0;", a="type inletOutlet; inletValue uniform 0; value uniform 0;",
                    k="type inletOutlet; inletValue uniform 1e-6; value uniform 1e-6;", o="type inletOutlet; inletValue uniform 10; value uniform 10;", n="type calculated; value uniform 0;"),
        **{t: {f: f"type {n};" for f in "Upakon"} for t, n in (("empty", "empty"), ("wedge", "wedge"), ("sym", "symmetryPlane"), ("cyc", "cyclic"))},
    }
    sel = {n: (kinds[v] if isinstance(v, str) else v) for n, v in patches.items()}
    col = lambda f: {n: d[f] for n, d in sel.items()}
    fk.field("0/alpha.water", "[0 0 0 0 0 0 0]", alpha, col("a"))
    fk.field("0/p_rgh", "[1 -1 -2 0 0 0 0]", "uniform 0", col("p"))
    fk.field("0/U", "[0 1 -1 0 0 0 0]", U, col("U"), vector=True)
    if ras:
        fk.field("0/k", "[0 2 -2 0 0 0 0]", f"uniform {ras[0]:g}", col("k"))
        fk.field("0/omega", "[0 0 -1 0 0 0 0]", f"uniform {ras[1]:g}", col("o"))
        fk.field("0/nut", "[0 2 -1 0 0 0 0]", "uniform 0", col("n"))

def run(n=1, app="interIsoFoam"):
    """Solve on n ranks. No reconstruction: the cases read function-object output."""
    log = f"log.{app}"
    if n == 1:
        out = fk.sh(app, log)
    else:
        fk.write("system/decomposeParDict", f"numberOfSubdomains {n};\nmethod scotch;\n")
        fk.sh("rm -rf processor*; decomposePar -force", "log.decomposePar")
        out = fk.sh(f"mpirun --allow-run-as-root --oversubscribe --bind-to none -np {n} {app} -parallel", log)
    t = re.findall(r"ExecutionTime = ([\d.]+) s", out)
    cont = re.findall(r"cumulative = ([-\d.eE+]+)", out)
    vol = re.findall(r"Phase-1 volume fraction = ([\d.eE+-]+)", out)
    return dict(cpu_s=float(t[-1]), steps=len(t), continuity_cumulative=float(cont[-1]),
                water_fraction_first=float(vol[0]) if vol else None, water_fraction_last=float(vol[-1]) if vol else None)

def column_mesh(xs, ys, zfun, patches):
    """Hexahedra in vertical columns: node (i, j, k) at (xs[i], ys[j], zfun(x, y)[k]).

    zfun takes flat x, y arrays and returns (len(x), nz + 1). patches: names for xmin xmax ymin ymax bottom top, as
    "name:type"; faces with the same name are merged.
    """
    nx, ny = len(xs) - 1, len(ys) - 1
    nz = zfun(np.array(xs[:1]), np.array(ys[:1])).shape[1] - 1
    f = dict(xmin="(0 4 7 3)", xmax="(1 2 6 5)", ymin="(0 1 5 4)", ymax="(3 7 6 2)", bottom="(0 3 2 1)", top="(4 5 6 7)")
    groups = {}
    for side, spec in zip(f, patches):
        groups.setdefault(spec, []).append(f[side])
    b = " ".join(f"{s.split(':')[0]} {{ type {s.split(':')[1]}; faces ({' '.join(v)}); }}" for s, v in groups.items())
    fk.write("system/blockMeshDict", f"""scale 1; vertices ((0 0 0) ({nx} 0 0) ({nx} {ny} 0) (0 {ny} 0) (0 0 {nz}) ({nx} 0 {nz}) ({nx} {ny} {nz}) (0 {ny} {nz}));
blocks (hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1)); edges (); boundary ({b}); mergePatchPairs ();""")
    fk.sh("blockMesh", "log.blockMesh")
    p = Path("constant/polyMesh/points")
    raw = p.read_bytes()
    m = re.search(rb"\n(\d+)\s*\(", raw)
    n = int(m.group(1))
    if b"binary" in raw[:m.start()]:
        pts = np.frombuffer(raw, "<f8", n * 3, m.end()).reshape(n, 3)
    else:
        pts = np.array(raw[m.end():].split(b"//")[0].replace(b"(", b" ").replace(b")", b" ").split()[:3 * n], float).reshape(n, 3)
    I = np.rint(pts).astype(int)
    x, y = np.asarray(xs)[I[:, 0]], np.asarray(ys)[I[:, 1]]
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    Z = zfun(X.ravel(), Y.ravel()).reshape(nx + 1, ny + 1, nz + 1)
    z = Z[I[:, 0], I[:, 1], I[:, 2]]
    body = "\n".join("(%.12g %.12g %.12g)" % t for t in zip(x, y, z))
    fk.write("constant/polyMesh/points", f"{n}\n(\n{body}\n)\n", "vectorField")

def graded(T, n, d):
    """n cell edges from 0 to T (array) whose LAST cell is about d: uniform where T <= n d, else geometric."""
    T = np.atleast_1d(np.asarray(T, float))
    lo, hi = np.ones_like(T), np.full_like(T, 3.0)
    for _ in range(60):
        r = 0.5 * (lo + hi)
        s = d * np.where(np.abs(r - 1) < 1e-9, n, (r ** n - 1) / np.where(np.abs(r - 1) < 1e-9, 1, r - 1))
        lo, hi = np.where(s < T, r, lo), np.where(s < T, hi, r)
    r = 0.5 * (lo + hi)
    w = r[:, None] ** np.arange(n - 1, -1, -1)
    e = np.c_[np.zeros_like(T), np.cumsum(w, axis=1)]
    return e / e[:, -1:] * T[:, None]

def solitary(C, dz, H, d, xs, bed, sign=1):
    """alpha, U and eta of a first-order solitary wave over depth d, crest at x = xs, moving in sign*x.

    Depth-averaged velocity c eta/(d + eta), which is exact for any wave of permanent form; w from continuity.
    """
    g_ = np.sqrt(0.75 * H / d) / d
    eta = H / np.cosh(np.clip(g_ * (C[:, 0] - xs), -300, 300)) ** 2
    eta = np.where(bed < 0, eta, 0.0)
    a = np.clip((eta - (C[:, 2] - dz / 2)) / dz, 0, 1)
    c = sign * np.sqrt(G * (d + H))
    ub = c * eta / (d + eta)
    dub = c * d / (d + eta) ** 2 * (-2 * g_ * np.tanh(g_ * (C[:, 0] - xs)) * eta)
    w = -(C[:, 2] - bed) * dub
    on = (a > 0.01) & (eta > 1e-4 * H)
    return a, np.c_[ub * on, 0 * ub, w * on]

def columns(name, cols, dt, up="z"):
    """Water gauges as probes at the cell centres of vertical columns: cols is a list of (x, y, z edges), y and z swapped when up is y.

    interfaceHeight does the same integral but costs seconds per sample here."""
    pts = " ".join(("(%.8g %.8g %.8g)" % ((x, y, z) if up == "z" else (x, z, y))) for x, y, e in cols for z in 0.5 * (np.asarray(e)[1:] + np.asarray(e)[:-1]))
    return (f"{name} {{ type probes; libs (sampling); fields (alpha.water); interpolationScheme cell; probeLocations ({pts}); "
            f"executeControl runTime; executeInterval {dt:g}; writeControl runTime; writeInterval {dt:g}; }}\n")

def read_columns(name, cols):
    """t, and the height of water in each column above its lowest edge."""
    t, a = read_probes(name, "alpha.water")
    out, i = [], 0
    for _, _, e in cols:
        d = np.diff(e); out.append(a[:, i:i + len(d)] @ d); i += len(d)
    return t, np.array(out).T

def level_mesh(xs, bed, zs, W, names):
    """Two-dimensional mesh of horizontal layers cut by a sloping bed, so that still water lies along cell faces.

    xs: column edges, which must include every x where the bed crosses a level of zs. bed: elevation at xs.
    Cells are quadrilaterals with a level top; where the bed meets a level they become triangles. Extruded by W and
    converted with gmshToFoam. names: patches for left, right, bed, top, sides.
    """
    eps = 1e-9
    zs = np.asarray(zs)
    ids, pts = {}, []
    def node(i, z):
        k = (i, round(z, 9))
        if k not in ids:
            ids[k] = len(pts); pts.append((xs[i], z))
        return ids[k]
    cells, faces = [], {n: [] for n in names}
    left, right, bd, top, sides = names
    for i in range(len(xs) - 1):
        a, b = bed[i], bed[i + 1]
        for j in range(len(zs) - 1):
            z0, z1 = zs[j], zs[j + 1]
            if a > z1 - eps and b > z1 - eps:
                continue
            assert a < z1 + eps and b < z1 + eps, "bed crosses a level inside a column"
            q = [node(i, max(z0, a)), node(i + 1, max(z0, b)), node(i + 1, z1), node(i, z1)]
            c = [n for k, n in enumerate(q) if n != q[k - 1]]
            cells.append(c)
            if a > z0 - eps and b > z0 - eps:
                faces[bd].append((q[0], q[1]))
            if j == len(zs) - 2:
                faces[top].append((q[2], q[3]))
            if i == 0 and q[0] != q[3]:
                faces[left].append((q[3], q[0]))
            if i == len(xs) - 2 and q[1] != q[2]:
                faces[right].append((q[1], q[2]))
    N = len(pts)
    el = []
    for g, n in enumerate((left, right, bd, top), 1):
        for p, q in faces[n]:
            el.append(f"3 2 {g} {g} {p+1} {q+1} {q+1+N} {p+1+N}")
    for c in cells:
        t = 3 if len(c) == 4 else 2
        el.append(f"{t} 2 5 5 " + " ".join(str(n + 1) for n in c))
        el.append(f"{t} 2 5 5 " + " ".join(str(n + 1 + N) for n in c))
    for c in cells:
        el.append(f"{5 if len(c) == 4 else 6} 2 6 6 " + " ".join(str(n + 1) for n in c) + " " + " ".join(str(n + 1 + N) for n in c))
    phys = "\n".join(f'2 {g} "{n}"' for g, n in enumerate(names, 1)) + '\n3 6 "internal"'
    # the 2D plane is x-z: with z up and y the extrusion, node order is kept right-handed by extruding towards -y
    nd = [f"{k+1} {x:.12g} 0 {z:.12g}" for k, (x, z) in enumerate(pts)] + [f"{k+1+N} {x:.12g} {-W:.12g} {z:.12g}" for k, (x, z) in enumerate(pts)]
    Path("mesh.msh").write_text("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n6\n" + phys + f"\n$EndPhysicalNames\n$Nodes\n{2*N}\n" + "\n".join(nd) + f"\n$EndNodes\n$Elements\n{len(el)}\n" + "\n".join(f"{k+1} {e}" for k, e in enumerate(el)) + "\n$EndElements\n")
    fk.sh("gmshToFoam mesh.msh", "log.gmshToFoam")
    bf = Path("constant/polyMesh/boundary")
    s = bf.read_text()
    for n in names:
        kind = "empty" if n == sides else "patch" if n == top else "wall"
        s = re.sub(r"(\b" + n + r"\s*\{[^}]*?type\s+)\w+", lambda m, k=kind: m.group(1) + k, s, count=1)
    bf.write_text(s)
