"""Ducts swept along a path of straights and arcs, half of them (z >= 0), hydraulic diameter 1,
bulk velocity 1, laminar and steady. Runs in the current directory."""
import sys, os, math, re
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, foamkit as fk
RT2 = 1 / math.sqrt(2)

def straight(L, p, ang):
    """p: centreline start, ang: direction. Returns end, and frames at fraction t."""
    d = np.array([math.cos(ang), math.sin(ang)])
    return lambda t: (p + L * t * d, ang)

def arc(R, turn, p, ang):
    """turn > 0: to the left of the direction of travel (rad)."""
    sg = 1 if turn > 0 else -1
    n = np.array([-math.sin(ang), math.cos(ang)]) * sg
    c = p + R * n
    def f(t):
        a = ang + turn * t
        return c - R * np.array([-math.sin(a), math.cos(a)]) * sg, a
    return f

def section(kind, n):
    """Points (e, z) with e to the LEFT of the flow; blocks, wall and symmetry edges, curved edges."""
    if kind == "square":
        P = [(-.5, 0), (.5, 0), (.5, .5), (-.5, .5)]
        B = [((0, 1, 2, 3), 2 * n, n, "((.5 .5 4) (.5 .5 .25))", "((1 1 .25))")]
        return P, B, [(1, 2), (2, 3), (3, 0)], [(0, 1)], []
    c, o = .17, .5 * RT2
    P = [(-c, 0), (c, 0), (c, c), (-c, c), (.5, 0), (o, o), (-o, o), (-.5, 0)]
    B = [((0, 1, 2, 3), 2 * n, n, "1", "1"), ((1, 4, 5, 2), int(1.5 * n), n, ".25", "1"),
         ((3, 2, 5, 6), 2 * n, int(1.5 * n), "1", ".25"), ((7, 0, 3, 6), int(1.5 * n), n, "4", "1")]
    q = math.pi / 8
    return P, B, [(4, 5), (5, 6), (6, 7)], [(0, 1), (1, 4), (7, 0)], [(4, 5, (.5 * math.cos(q), .5 * math.sin(q))), (5, 6, (0, .5)), (6, 7, (-.5 * math.cos(q), .5 * math.sin(q)))]

def mesh(kind, n, segs):
    """segs: [(frame function, curved?, cells along)]"""
    P, B, W, S, A = section(kind, n)
    m = len(P)
    frames = [segs[0][0](0)] + [s[0](1) for s in segs]
    def pos(fr, e, z):
        (p, a) = fr
        return (p[0] - e * math.sin(a), p[1] + e * math.cos(a), z)
    V = [pos(fr, e, z) for fr in frames for e, z in P]
    blocks, edges, wall, sym = [], [], [], []
    fm = lambda v: "(%.12g %.12g %.12g)" % v
    for j, fr in enumerate(frames):
        for a, b, q in A: edges.append(f"arc {j*m+a} {j*m+b} {fm(pos(fr, *q))}")
    for j, (f, curved, na) in enumerate(segs):
        for (a, b, c, d), n1, n2, g1, g2 in B:
            lo = [j * m + k for k in (a, b, c, d)]; hi = [k + m for k in lo]
            blocks.append(f"hex ({' '.join(map(str, lo + hi))}) ({n1} {n2} {na}) simpleGrading ({g1} {g2} 1)")
        if curved:
            for k, (e, z) in enumerate(P): edges.append(f"arc {j*m+k} {(j+1)*m+k} {fm(pos(f(.5), e, z))}")
        fc = lambda a, b: f"({j*m+a} {j*m+b} {(j+1)*m+b} {(j+1)*m+a})"
        wall += [fc(*w) for w in W]; sym += [fc(*s) for s in S]
    cap = lambda j: " ".join("(%s)" % " ".join(str(j * m + k) for k in b[0]) for b in B)
    fk.control("simpleFoam", 1); fk.steady()
    fk.write("system/blockMeshDict", "scale 1; vertices (%s); blocks (%s); edges (%s); boundary (wall { type wall; faces (%s); } sym { type symmetryPlane; faces (%s); } inlet { type patch; faces (%s); } outlet { type patch; faces (%s); }); mergePatchPairs ();" % (
        "\n".join(map(fm, V)), "\n".join(blocks), "\n".join(edges), " ".join(wall), " ".join(sym), cap(0), cap(len(segs))))
    fk.sh("blockMesh", "log.blockMesh")

def solve(Re, u_in, n=2500, tol=1e-7, nonorth=0):
    fk.field("0/U", "[0 1 -1 0 0 0 0]", "uniform (%g %g 0)" % u_in, {"inlet": "type fixedValue; value uniform (%.12g %.12g 0);" % u_in, "outlet": "type inletOutlet; inletValue uniform (0 0 0); value uniform (0 0 0);", "wall": "type noSlip;", "sym": "type symmetryPlane;"}, vector=True)
    fk.field("0/p", "[0 2 -2 0 0 0 0]", "uniform 0", {"inlet": "type zeroGradient;", "outlet": "type fixedValue; value uniform 0;", "wall": "type zeroGradient;", "sym": "type symmetryPlane;"})
    fk.transport(1 / Re); fk.turbulence("laminar"); fk.steady(tol=tol, nonorth=nonorth, rU=.9)
    flux = lambda p: f"{p} {{ type surfaceFieldValue; libs (fieldFunctionObjects); fields (phi); operation sum; regionType patch; name {p}; writeFields false; writeControl timeStep; writeInterval 50; log false; }}"
    fk.control("simpleFoam", n, functions=flux("inlet") + flux("outlet"))
    fk.solve("simpleFoam", parallel=False)
    last = lambda p: float(open(f"postProcessing/{p}/0/surfaceFieldValue.dat").read().split()[-1])
    return {"mass": abs(last("inlet") + last("outlet")) / abs(last("inlet")), "iters": len(re.findall("^Time = ", open("log.simpleFoam").read(), re.M)), "res": fk.final_residuals("log.simpleFoam")}

def entry(kind, Re, n, L=30.0):
    """Centreline velocity along a straight duct from uniform inflow, in a directory of its own."""
    here = os.getcwd(); os.makedirs("entry", exist_ok=True); os.chdir("entry")
    mesh(kind, n, [(straight(4, np.zeros(2), 0.0), False, int(60 * n / 12)), (straight(L - 4, np.array([4., 0]), 0.0), False, int(130 * n / 12))])
    solve(Re, (1, 0), 1500)
    q = fk.sample_lines("cl", {"c": ((.01, 0, 1e-5), (L - .01, 0, 1e-5))}, ["U"], n=3000, axis="x")["c"]
    os.chdir(here)
    return q[:, 0], q[:, 1]
