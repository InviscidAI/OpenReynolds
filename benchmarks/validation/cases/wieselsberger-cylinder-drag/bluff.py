"""O-grid round a circular cylinder (full or upper half) or a sphere (axisymmetric wedge),
diameter 1, stream in +x, U = 1. Runs in the current directory."""
import math, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, foamkit as fk

def grading(n, first, length):
    """last/first for n cells filling `length` from a first cell `first`."""
    lo, hi = 1.00001, 2.0
    for _ in range(80):
        r = (lo + hi) / 2
        lo, hi = (r, hi) if first * (r**n - 1) / (r - 1) < length else (lo, r)
    return r ** (n - 1)

def ogrid(kind, nt, nr, rout, first):
    """nt cells round the part of the circle meshed (2 pi for 'cyl', pi otherwise)."""
    fk.control("simpleFoam", 1); fk.steady()    # checkMesh and blockMesh want the dictionaries
    g = grading(nr, first, rout - .5)
    deg = [0, 90, 180] if kind != "cyl" else [0, 90, 180, 270]
    nb = len(deg) if kind == "cyl" else 2
    c = math.radians(2.5)
    def pt(r, a, side):
        x, y = r * math.cos(math.radians(a)), r * math.sin(math.radians(a))
        if abs(y) < 1e-12: y = 0.0
        if kind == "sphere":
            return (x, y * math.cos(c), (1 if side else -1) * y * math.sin(c))
        return (x, y, 0.1 * side)
    V, idx = [], {}
    def vid(r, a, side):
        p = tuple(round(v, 12) for v in pt(r, a, side))
        if p not in idx:
            idx[p] = len(V); V.append(p)
        return idx[p]
    blocks, arcs, body, far, front, back, sym = [], [], [], [], [], [], []
    for k in range(nb):
        a, b = deg[k], (deg[(k + 1) % 4] if kind == "cyl" else deg[k + 1])
        bb = b if b > a else b + 360
        q = [vid(.5, a, 0), vid(rout, a, 0), vid(rout, bb, 0), vid(.5, bb, 0)]
        t = [vid(.5, a, 1), vid(rout, a, 1), vid(rout, bb, 1), vid(.5, bb, 1)]
        blocks.append(f"hex ({' '.join(map(str, q + t))}) ({nr} {nt // nb} 1) simpleGrading ({g:.8g} 1 1)")
        for r in (.5, rout):
            for s in (0, 1):
                m = pt(r, (a + bb) / 2, s)
                arcs.append(f"arc {vid(r, a, s)} {vid(r, bb, s)} ({m[0]:.12g} {m[1]:.12g} {m[2]:.12g})")
        f = lambda *v: "(" + " ".join(map(str, v)) + ")"
        body.append(f(q[0], q[3], t[3], t[0])); far.append(f(q[1], q[2], t[2], t[1]))
        back.append(f(*q)); front.append(f(*t))
        if kind == "half":
            if a == 0: sym.append(f(q[0], q[1], t[1], t[0]))
            if bb == 180: sym.append(f(q[3], q[2], t[2], t[3]))
    sides = ("front { type wedge; faces (%s); } back { type wedge; faces (%s); }" % (" ".join(front), " ".join(back))
             if kind == "sphere" else "sides { type empty; faces (%s); }" % " ".join(front + back))
    if kind == "half":
        sides += " sym { type symmetryPlane; faces (%s); }" % " ".join(sym)
    fk.write("system/blockMeshDict", "scale 1; vertices (%s);\nblocks (%s);\nedges (%s);\nboundary (body { type wall; faces (%s); } far { type patch; faces (%s); } %s); mergePatchPairs ();"
             % ("\n".join("(%.12g %.12g %.12g)" % p for p in V), "\n".join(blocks), "\n".join(arcs), " ".join(body), " ".join(far), sides))
    fk.sh("blockMesh", "log.blockMesh")
    fk.cells()

def fields(kind, re, uinit="uniform (1 0 0)"):
    side = {"sphere": {"front": "type wedge;", "back": "type wedge;"}, "cyl": {"sides": "type empty;"},
            "half": {"sides": "type empty;", "sym": "type symmetryPlane;"}}[kind]
    fk.field("0/U", "[0 1 -1 0 0 0 0]", uinit, {"body": "type noSlip;", "far": "type freestreamVelocity; freestreamValue uniform (1 0 0); value uniform (1 0 0);", **side}, vector=True)
    fk.field("0/p", "[0 2 -2 0 0 0 0]", "uniform 0", {"body": "type zeroGradient;", "far": "type freestreamPressure; freestreamValue uniform 0; value uniform 0;", **side})
    fk.transport(1 / re); fk.turbulence("laminar")

def forces(aref):
    return f"""fc {{ type forceCoeffs; libs (forces); patches (body); rho rhoInf; rhoInf 1; CofR (0 0 0);
      liftDir (0 1 0); dragDir (1 0 0); pitchAxis (0 0 1); magUInf 1; lRef 1; Aref {aref:.8g}; writeControl timeStep; writeInterval 1; log false; }}"""

def coeffs():
    """t, Cd, Cl from the forceCoeffs history."""
    p = fk.Path("postProcessing/fc/0/coefficient.dat")
    head = [l for l in p.read_text().splitlines() if l.startswith("#") and "Cd" in l][-1].lstrip("# ").split()
    a = np.loadtxt(p)
    return a[:, 0], a[:, head.index("Cd")], a[:, head.index("Cl")]

def bubble(x, u):
    """Downstream end of the reversed flow on the rear axis, from the body surface at x = 0.5."""
    neg = np.nonzero(u < 0)[0]
    neg = neg[x[neg] > .5]
    if len(neg) == 0: return 0.0
    i = neg[-1]
    return x[i] - u[i] * (x[i + 1] - x[i]) / (u[i + 1] - u[i]) - .5

def steady(kind, re, aref, n=6000, tol=1e-7):
    fields(kind, re); fk.steady(tol=tol); fk.control("simpleFoam", n, functions=forces(aref), write_every=n)
    fk.solve("simpleFoam", parallel=False)
    return fk.final_residuals("log.simpleFoam")

def axis(kind, x1, y=1e-4, n=4000):
    L = fk.sample_lines("ax", {"a": ((.5 + 1e-4, y, .05 if kind != "sphere" else 0.0), (x1, y, .05 if kind != "sphere" else 0.0))}, ["U"], n=n, axis="x")["a"]
    return L[:, 0], L[:, 1]
