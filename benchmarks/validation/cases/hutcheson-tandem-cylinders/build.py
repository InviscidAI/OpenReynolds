"""Flow past two cylinders in line, 2D URANS. Lengths in diameters, speeds in the free stream."""
import sys; sys.path[:0] = ["..", "../../.."]
import json, math, os
import numpy as np, foamkit as fk
RE = 1.66e5                                  # D = 2.2 in at M = 0.128
LD = (1.435, 2.0, 2.5, 3.0, 3.4, 3.7)
JOBS = [f"{l}_1.0" for l in LD] + ["3.7_1.4", "3.7_2.0"]
TEND, TREC, RB = 120.0, 45.0, .65            # times in D/U; radius of the structured ring
FAR = 20.0

def mesh(l, f):
    import gmsh
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
    g = gmsh.model.geo
    nth = 4 * round(44 / f); nr = round(38 / f); y1 = 1.2e-4 * f
    lo, hi = 1.0001, 2.0
    for _ in range(80):
        r = (lo + hi) / 2
        lo, hi = (r, hi) if y1 * (r**nr - 1) / (r - 1) < RB - .5 else (lo, r)
    rings, loops, arcs = [], [], []
    for xc in (0.0, l):
        c = g.addPoint(xc, 0, 0)
        p = {R: [g.addPoint(xc + R * math.cos(a), R * math.sin(a), 0) for a in np.arange(4) * math.pi / 2 + math.pi / 4] for R in (.5, RB)}
        A = {R: [g.addCircleArc(p[R][i], c, p[R][(i + 1) % 4]) for i in range(4)] for R in p}
        s = [g.addLine(p[.5][i], p[RB][i]) for i in range(4)]
        for i in range(4):
            j = (i + 1) % 4
            sf = g.addPlaneSurface([g.addCurveLoop([s[i], A[RB][i], -s[j], -A[.5][i]])]); rings.append(sf)
            g.mesh.setTransfiniteSurface(sf, "Left", [p[.5][i], p[RB][i], p[RB][j], p[.5][j]])
            g.mesh.setRecombine(2, sf)
            for a in (A[.5][i], A[RB][i]): g.mesh.setTransfiniteCurve(a, nth // 4 + 1)
            g.mesh.setTransfiniteCurve(s[i], nr + 1, "Progression", r)
        loops.append(g.addCurveLoop(A[RB])); arcs.append(A[.5])
    P = [g.addPoint(x, y, 0) for x, y in ((-FAR, -FAR), (l + 30, -FAR), (l + 30, FAR), (-FAR, FAR))]
    B = [g.addLine(P[i], P[(i + 1) % 4]) for i in range(4)]
    out = g.addPlaneSurface([g.addCurveLoop(B), *[-x for x in loops]])
    g.mesh.setRecombine(2, out); g.synchronize()
    h = 2 * math.pi * RB / nth
    F = gmsh.model.mesh.field
    def box(x0, x1, y, s, t):
        b = F.add("Box"); F.setNumber(b, "VIn", s); F.setNumber(b, "VOut", 2.0)
        for k, v in (("XMin", x0), ("XMax", x1), ("YMin", -y), ("YMax", y), ("Thickness", t)): F.setNumber(b, k, v)
        return b
    m = F.add("Min"); F.setNumbers(m, "FieldsList", [box(-.8, l + 1.5, .95, 1.15 * h, 14), box(0, l + 6, 1.6, 2.2 * h, 14), box(0, l + 15, 2.6, 5 * h, 14)])
    F.setAsBackgroundMesh(m)
    for k in ("ExtendFromBoundary", "FromPoints", "FromCurvature"): gmsh.option.setNumber("Mesh.MeshSize" + k, 0)
    gmsh.option.setNumber("Mesh.Algorithm", 8); gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)
    sides, vols, cyl, bnd = rings + [out], [], [[], []], {"inlet": [], "outlet": [], "far": []}
    fb = []
    for k, sf in enumerate(sides):
        e = g.extrude([(2, sf)], 0, 0, .1, [1], [], True)
        fb += [sf, e[0][1]]; vols.append(e[1][1])
        if k < 8: cyl[k // 4].append(e[5][1])            # the side from -A[.5]
        else:
            s4 = [x[1] for x in e[2:6]]
            for n, t in zip(("far", "outlet", "far", "inlet"), s4): bnd[n].append(t)
    g.synchronize()
    for n, t in (("up", cyl[0]), ("down", cyl[1]), ("sides", fb), *bnd.items()):
        gmsh.model.addPhysicalGroup(2, t, name=n)
    gmsh.model.addPhysicalGroup(3, vols, name="fluid")
    gmsh.model.mesh.generate(3)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2); gmsh.write("m.msh"); gmsh.finalize()
    fk.sh("gmshToFoam m.msh", "log.gmsh")
    fk.sh("foamDictionary constant/polyMesh/boundary -entry entry0/sides/type -set empty; foamDictionary constant/polyMesh/boundary -entry entry0/up/type -set wall; foamDictionary constant/polyMesh/boundary -entry entry0/down/type -set wall", "log.fd")
    fk.sh("renumberMesh -overwrite -constant", "log.renum", check=False)

def setup(f):
    nu = 1 / RE; k = 1.5 * .001**2; om = k / (1.0 * nu)
    z, em, W = "type zeroGradient;", "type empty;", '"(up|down)"'
    io = lambda v: f"type inletOutlet; inletValue uniform {v}; value uniform {v};"
    fv = lambda v: f"type fixedValue; value uniform {v};"
    fk.field("0/U", "[0 1 -1 0 0 0 0]", "uniform (1 0 0)", {"inlet": fv("(1 0 0)"), "outlet": io("(0 0 0)"), "far": "type slip;", W: "type noSlip;", "sides": em}, vector=True)
    fk.field("0/p", "[0 2 -2 0 0 0 0]", "uniform 0", {"inlet": z, "outlet": fv("0"), "far": z, W: z, "sides": em})
    fk.field("0/k", "[0 2 -2 0 0 0 0]", f"uniform {k:g}", {"inlet": fv(k), "outlet": io(k), "far": z, W: fv("1e-12"), "sides": em})
    fk.field("0/omega", "[0 0 -1 0 0 0 0]", f"uniform {om:g}", {"inlet": fv(om), "outlet": io(om), "far": z, W: f"type omegaWallFunction; value uniform {om:g};", "sides": em})
    c = "type calculated; value uniform 0;"
    fk.field("0/nut", "[0 2 -1 0 0 0 0]", "uniform 0", {"inlet": c, "outlet": c, "far": c, W: "type nutLowReWallFunction; value uniform 0;", "sides": em})
    fk.transport(nu); fk.turbulence("kOmegaSST")
    fk.write("system/fvSchemes", """ddtSchemes { default backward; } gradSchemes { default Gauss linear; limited cellLimited Gauss linear 1; grad(U) $limited; }
divSchemes { default none; div(phi,U) Gauss linearUpwind grad(U); div(phi,k) Gauss limitedLinear 1; div(phi,omega) Gauss limitedLinear 1; div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear limited 0.5; } interpolationSchemes { default linear; } snGradSchemes { default limited 0.5; } wallDist { method meshWave; }""")
    fk.write("system/fvSolution", """solvers { p { solver GAMG; smoother DICGaussSeidel; tolerance 1e-6; relTol 0.02; } pFinal { $p; relTol 0.005; }
 "(U|k|omega)(Final)?" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-9; relTol 1e-2; } }
PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 1; pRefCell 0; pRefValue 0; }""")
    fo = "\n".join(f"{n} {{ type forceCoeffs; libs (forces); patches ({n}); rho rhoInf; rhoInf 1; magUInf 1; lRef 1; Aref 0.1; liftDir (0 1 0); dragDir (1 0 0); CofR (0 0 0); pitchAxis (0 0 1); writeControl timeStep; writeInterval 4; }}" for n in ("up", "down"))
    fo += "\nyp { type yPlus; libs (fieldFunctionObjects); writeControl writeTime; }"
    fk.control("pimpleFoam", TEND, .008 * f, write_every=TEND, functions=fo, write_control="runTime")

def coef(n):
    f = f"postProcessing/{n}/0/coefficient.dat"
    h = [l for l in open(f) if l.startswith("# Time")][0].replace("#", "").split()
    a = np.loadtxt(f, comments="#"); return a[:, 0], a[:, h.index("Cd")], a[:, h.index("Cl")]

def peak(t, y):
    dt = np.median(np.diff(t)); y = (y - y.mean()) * np.hanning(len(y)); n = 2 ** int(np.ceil(np.log2(len(y) * 16)))
    P = np.abs(np.fft.rfft(y, n)); f = np.fft.rfftfreq(n, dt); i = 40 + P[40:].argmax()
    return float(f[i]), P, f

def run(job):
    l, f = (float(v) for v in job.split("_"))
    setup(f); mesh(l, f); n, ok = fk.cells(), fk.mesh_ok()
    fk.solve("pimpleFoam", parallel=False)
    (t, cd1, cl1), (_, cd2, cl2) = coef("up"), coef("down")
    m = t > TREC; t, cl, cd1, cd2, cl1, cl2 = t[m], (cl1 + cl2)[m], cd1[m], cd2[m], cl1[m], cl2[m]
    h = len(t) // 2
    yp = [l.split() for l in open("postProcessing/yp/0/yPlus.dat") if l[0] != "#"]
    json.dump(dict(l=l, f=f, cells=n, ok=ok, St=peak(t, cl)[0], St1=peak(t[:h], cl[:h])[0], St2=peak(t[h:], cl[h:])[0], St_up=peak(t, cl1)[0], cd1=float(cd1.mean()), cd2=float(cd2.mean()),
                   cl1=float(cl1.std()), cl2=float(cl2.std()), yplus=max(float(r[3]) for r in yp)), open("r.json", "w"))
    np.savetxt("trace.csv", np.column_stack([t, cl1, cl2]), delimiter=",")

if __name__ == "__main__":
    a = sys.argv[1]
    if a == "list":
        print("\n".join(JOBS))
    elif a == "collect":
        R = [json.load(open(f"w/{j}/r.json")) for j in JOBS if os.path.exists(f"w/{j}/r.json")]
        c = ("l", "f", "cells", "St", "St1", "St2", "St_up", "cd1", "cd2", "cl1", "cl2", "yplus")
        fk.csv("out/strouhal.csv", "L_over_D,coarsening,cells,St,St_first_half,St_second_half,St_upstream_lift,Cd_up,Cd_down,Cl_rms_up,Cl_rms_down,yplus_max", [[r[k] for r in R] for k in c])
        for l in (1.435, 3.7):
            t = np.loadtxt(f"w/{l}_1.0/trace.csv", delimiter=","); k = t[:, 0] > TEND - 40
            fk.csv(f"out/lift_{l}.csv", "t,Cl_up,Cl_down", t[k][::4].T)
        fk.meta(cells=int(max(r["cells"] for r in R)), mesh_ok=all(r["ok"] for r in R), runs=len(R), jobs=len(JOBS), solver_version="OpenFOAM v2512")
    else:
        run(a)
