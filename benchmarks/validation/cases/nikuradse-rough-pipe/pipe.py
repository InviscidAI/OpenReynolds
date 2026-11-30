"""Fully developed turbulent pipe flow: a 2 degree wedge, one cell long, cyclic, held at unit bulk
velocity by a uniform pressure gradient. Diameter 1. k-omega SST, steady."""
import sys, os, math, re
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, foamkit as fk

def grading(n, first, length):
    lo, hi = 1.0000001, 3.0
    for _ in range(100):
        r = (lo + hi) / 2
        lo, hi = (r, hi) if first * (r**n - 1) / (r - 1) < length else (lo, r)
    return r ** (n - 1)

def prandtl(Re):
    lam = .02
    for _ in range(50): lam = (2 * math.log10(Re * math.sqrt(lam)) - .8) ** -2
    return lam

def mesh(radial):
    """`radial`: [(thickness, cells, last/first)] from the axis to the wall."""
    al = math.radians(1); ca, sa = math.cos(al), math.sin(al)
    rs = [0] + list(np.cumsum([t for t, _, _ in radial])); rs[-1] = .5
    V = []; add = lambda p: (V.append(p), len(V) - 1)[1]
    ax = [add((0, 0, 0)), add((.1, 0, 0))]
    R = [[ax[0], ax[1], ax[1], ax[0]]] + [[add((0, r * ca, -r * sa)), add((.1, r * ca, -r * sa)), add((.1, r * ca, r * sa)), add((0, r * ca, r * sa))] for r in rs[1:]]
    # corner order of each ring: (x0 back) (x1 back) (x1 front) (x0 front)
    blocks, back, front, inl, out = [], [], [], [], []
    for j, (t, n, g) in enumerate(radial):
        p, q = R[j], R[j + 1]
        blocks.append(f"hex ({p[0]} {p[1]} {q[1]} {q[0]} {p[3]} {p[2]} {q[2]} {q[3]}) (1 {n} 1) simpleGrading (1 {g:.8g} 1)")
        back.append(f"({p[0]} {p[1]} {q[1]} {q[0]})"); front.append(f"({p[3]} {p[2]} {q[2]} {q[3]})")
        inl.append(f"({p[0]} {q[0]} {q[3]} {p[3]})"); out.append(f"({p[1]} {q[1]} {q[2]} {p[2]})")
    w = R[-1]
    fk.control("simpleFoam", 1); fk.steady()
    fk.write("system/blockMeshDict", "scale 1; vertices (%s); blocks (%s); edges (); boundary (wall { type wall; faces ((%d %d %d %d)); } in { type cyclic; neighbourPatch out; faces (%s); } out { type cyclic; neighbourPatch in; faces (%s); } back { type wedge; faces (%s); } front { type wedge; faces (%s); }); mergePatchPairs ();" % (
        " ".join("(%.14g %.14g %.14g)" % v for v in V), " ".join(blocks), *w, " ".join(inl), " ".join(out), " ".join(back), " ".join(front)))
    fk.sh("blockMesh", "log.blockMesh")

def solve(Re, wall, n=30000):
    """`wall`: boundary entries of k, omega, nut at the wall. Returns lambda and its late drift in %."""
    nu = 1 / Re; us = math.sqrt(prandtl(Re) / 8)
    side = {"in": "type cyclic;", "out": "type cyclic;", "back": "type wedge;", "front": "type wedge;"}
    k, om = 2 * us**2, us / (.09**.25 * .41 * .05)
    fk.field("0/U", "[0 1 -1 0 0 0 0]", "uniform (1 0 0)", {"wall": "type noSlip;", **side}, vector=True)
    fk.field("0/p", "[0 2 -2 0 0 0 0]", "uniform 0", {"wall": "type zeroGradient;", **side})
    fk.field("0/k", "[0 2 -2 0 0 0 0]", f"uniform {k:.6g}", {"wall": wall["k"], **side})
    fk.field("0/omega", "[0 0 -1 0 0 0 0]", f"uniform {om:.6g}", {"wall": wall["omega"] % om, **side})
    fk.field("0/nut", "[0 2 -1 0 0 0 0]", f"uniform {k/om:.6g}", {"wall": wall["nut"], **side})
    fk.transport(nu); fk.turbulence("kOmegaSST"); fk.steady(tol=1e-14, rU=.9, rt=.8)
    fk.write("constant/fvOptions", "drive { type meanVelocityForce; active yes; selectionMode all; fields (U); Ubar (1 0 0); }")
    fk.control("simpleFoam", n)
    log = fk.solve("simpleFoam", parallel=False)
    g = [float(v) for v in re.findall(r"pressure gradient = (\S+)", log)]
    return 2 * g[-1], 100 * (g[-1] / g[int(.9 * len(g))] - 1)

def profile(us, nu):
    """y+, u+ at the cell centres."""
    c = math.cos(math.radians(1))      # the wedge's mid-plane meets the wall at r = 0.5 c
    fk.write("system/prof", "type sets; libs (sampling); interpolationScheme cell; setFormat raw; writeControl writeTime; fields (U); sets { p { type midPoint; axis y; start (.05 1e-9 0); end (.05 %.14g 0); } }" % (.5 * c - 1e-13))
    fk.sh("postProcess -func prof -latestTime", "log.prof")
    f = next(p for p in fk.Path("postProcessing/prof").rglob("p_U*"))
    a = np.loadtxt(f, ndmin=2); a = a[np.argsort(-a[:, 0])]
    return (.5 - a[:, 0] / c) * us / nu, a[:, 1] / us
