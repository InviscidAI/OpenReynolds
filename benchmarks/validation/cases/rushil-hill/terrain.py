"""Two-dimensional hill or valley in the EPA wind tunnel's neutral boundary layer (m, m/s)."""
import sys; sys.path.insert(0, "..")
import os, shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, foamkit as fk
H, TOP, NU, XIN, XOUT = 0.117, 2.1, 1.5e-5, -2.5, 6.0

def shape(n, sign, m=400):
    a = n * H; mm = 1 / n + np.sqrt(1 / n**2 + 1)
    xi = a * np.sin(np.linspace(-np.pi / 2, np.pi / 2, m))
    q = a * a / (xi**2 + mm**2 * (a * a - xi**2))
    return .5 * xi * (1 + q), sign * .5 * mm * np.sqrt(np.clip(a * a - xi**2, 0, None)) * (1 - q), a

def inflow(csv, uref=4.0):
    """z, U, k, omega: measured mean velocity and shear stress, the shear stress carried by k = -uw/0.3
    and an eddy viscosity -uw/(dU/dz), so omega = (dU/dz)/0.3. Above 0.8 m the log slope continues to Uref
    and the stress falls linearly to zero at 1.1 m over a floor of 1 percent turbulence."""
    d = np.loadtxt(csv, delimiter=",", comments="#", skiprows=2)
    z, U, uw = d[:, 0], d[:, 1], d[:, 2]
    s = (U[-1] - np.interp(.4, z, U)) / np.log(z[-1] / .4)
    z2 = np.linspace(.82, TOP + .05, 60); U2 = np.minimum(uref, U[-1] + s * np.log(z2 / z[-1]))
    uw2 = np.clip(uw[-1] * (1.1 - z2) / .3, 0, None)
    z, U, uw = np.r_[z, z2], np.r_[U, U2], np.r_[uw, uw2]
    k = np.maximum(uw / .3, 1.5 * (.01 * uref) ** 2)
    g = np.gradient(U, z); g = np.maximum(g, .1)
    return z, U, k, g / .3

def dist(n, first, length):
    lo, hi = 1.00001, 3.0
    for _ in range(80):
        r = (lo + hi) / 2
        lo, hi = (r, hi) if first * (r**n - 1) / (r - 1) < length else (lo, r)
    return r ** (n - 1)

def build(n, sign, f, first):
    x, y, a = shape(n, sign)
    nh, nz = 2 * int(round(60 * f)), int(round(64 * f))
    dx = 2 * a / nh
    def along(L):
        m = int(round(60 * f)); return m, dist(m, dx, L)
    (n0, g0), (n2, g2) = along(-a - XIN), along(XOUT - a)
    gz = dist(nz, first, TOP)
    P = [(XIN, 0), (-a, 0), (a, 0), (XOUT, 0), (XIN, TOP), (-a, TOP), (a, TOP), (XOUT, TOP)]
    v = "\n".join(f"({p} {q} {z})" for z in (0, .1) for p, q in P)
    hx = lambda i, nx, gx: f" hex ({i} {i+1} {i+5} {i+4} {i+8} {i+9} {i+13} {i+12}) ({nx} {nz} 1) simpleGrading ({gx:.6g} {gz:.6g} 1)"
    q = lambda i, j: f"({i} {j} {j+8} {i+8})"
    e = "".join(f" polyLine {1+o} {2+o} ({' '.join(f'({p:.7g} {r:.7g} {z})' for p, r in zip(x[1:-1], y[1:-1]))})" for o, z in ((0, 0), (8, .1)))
    fk.write("system/blockMeshDict", f"""scale 1; vertices ({v}); blocks ({hx(0, n0, 1/g0)} {hx(1, nh, 1)} {hx(2, n2, g2)}); edges ({e});
boundary ( inlet {{ type patch; faces ({q(0,4)}); }} outlet {{ type patch; faces ({q(3,7)}); }} ground {{ type wall; faces ({q(0,1)} {q(1,2)} {q(2,3)}); }}
 top {{ type symmetryPlane; faces ({q(4,5)} {q(5,6)} {q(6,7)}); }}
 sides {{ type empty; faces ({' '.join(f'({i+o} {i+1+o} {i+5+o} {i+4+o})' for i in (0,1,2) for o in (0,8))}); }} ); mergePatchPairs ();""")
    fk.sh("blockMesh", "log.blockMesh")

def setup(csv, z0, iters):
    z, U, k, om = inflow(csv)
    tab = lambda vals: "(" + " ".join(f"({a:.6g} {b})" for a, b in zip(z, vals)) + ")"
    fp = lambda t, d: f"type fixedProfile; profile table {t}; direction (0 1 0); origin 0; value uniform {d};"
    zg = "type zeroGradient;"; c = {"top": "type symmetryPlane;", "sides": "type empty;"}
    out = lambda d: f"type inletOutlet; inletValue uniform {d}; value uniform {d};"
    W = "ground"
    fk.field("0/U", "[0 1 -1 0 0 0 0]", "uniform (3 0 0)", {"inlet": fp(tab([f"({u:.6g} 0 0)" for u in U]), "(3 0 0)"), "outlet": out("(0 0 0)"), W: "type noSlip;", **c}, vector=True)
    fk.field("0/p", "[0 2 -2 0 0 0 0]", "uniform 0", {"inlet": zg, "outlet": "type fixedValue; value uniform 0;", W: zg, **c})
    fk.field("0/k", "[0 2 -2 0 0 0 0]", "uniform 0.1", {"inlet": fp(tab([f"{v:.6g}" for v in k]), "0.1"), "outlet": out("0.1"), W: "type kqRWallFunction; value uniform 0.1;", **c})
    fk.field("0/omega", "[0 0 -1 0 0 0 0]", "uniform 10", {"inlet": fp(tab([f"{v:.6g}" for v in om]), "10"), "outlet": out("10"), W: f"type atmOmegaWallFunction; kappa 0.4; E 9.8; Cmu 0.09; z0 uniform {z0}; value uniform 10;", **c})
    fk.field("0/nut", "[0 2 -1 0 0 0 0]", "uniform 0.01", {"inlet": "type calculated; value uniform 0;", "outlet": "type calculated; value uniform 0;", W: f"type atmNutkWallFunction; kappa 0.4; E 9.8; Cmu 0.09; z0 uniform {z0}; value uniform 0;", **c})
    fk.transport(NU); fk.turbulence("kOmegaSST"); fk.steady(tol=2e-7, nonorth=1, rp=.4, rU=.8, rt=.6)
    fk.control("simpleFoam", iters, extra="libs (atmosphericModels);")

def one(job):
    tag, n, sign, f, csv, z0, stations, iters = job
    root = Path(f"run_{tag}"); shutil.rmtree(root, ignore_errors=True); root.mkdir(); os.chdir(root)
    try:
        setup(str(Path("..") / csv), z0, iters); build(n, sign, f, .003 / f); nc = fk.cells(); ok = fk.mesh_ok()
        fk.solve("simpleFoam", parallel=False)
        x, y, a = shape(n, sign)
        L = fk.sample_lines("prof", {f"s{i}": ((s, float(np.interp(s, x, y, left=0, right=0)) + 1e-4, .05), (s, float(np.interp(s, x, y, left=0, right=0)) + 1.0, .05)) for i, s in enumerate(stations)}, ["U", "k"], n=1000)
        w = fk.wall_shear("ground", "simpleFoam")
        it = int([l for l in Path("log.simpleFoam").read_text().splitlines() if l.startswith("Time =")][-1].split()[-1])
        return dict(tag=tag, n=n, f=f, cells=nc, ok=ok, L=[L[f"s{i}"] for i in range(len(stations))], wall=w, it=it, res=fk.final_residuals("log.simpleFoam"))
    finally:
        os.chdir("..")

def main(sign, csv, z0, prefix):
    """Every station measured beside every hill: (aspect, x) pairs from the reference file names."""
    st = {n: [float(s) for s in Path("stations.csv").read_text().splitlines()[i].split(",")[1:]] for i, n in enumerate((3, 5, 8))}
    grids = (0.7, 1.0, 1.5)
    jobs = [(f"{prefix}{n}_{f}", n, sign, f, csv, z0, st[n], 8000) for f in grids[::-1] for n in (3, 5, 8)]
    rows = []
    with ProcessPoolExecutor(fk.CORES) as ex:
        for r in ex.map(one, jobs):
            print(r["tag"], r["cells"], r["ok"], r["it"], r["res"], flush=True); rows.append(r)
            g = "" if r["f"] == grids[-1] else f"g{grids.index(r['f'])}_"
            for i, a in enumerate(r["L"]):
                a = np.vstack([a[:60:2], a[60::10]])
                fk.csv(f"out/{g}{prefix}{r['n']}_{i:02d}.csv", "z,ux,uz,k", [a[:, 0], a[:, 2], a[:, 3], a[:, 1]])  # the sampler writes scalars before vectors
            w = r["wall"]; fk.csv(f"out/{g}{prefix}{r['n']}_wall.csv", "x,tau", [w[:, 0], -w[:, 3]])
    rows.sort(key=lambda r: (r["n"], r["cells"]))
    fk.csv("out/grid.csv", "aspect,cells,iterations", [[r["n"] for r in rows], [r["cells"] for r in rows], [r["it"] for r in rows]])
    fk.meta(cells=max(r["cells"] for r in rows), mesh_ok=all(r["ok"] for r in rows), residuals={r["tag"]: r["res"] for r in rows if r["f"] == grids[-1]}, solver_version="OpenFOAM v2512")
