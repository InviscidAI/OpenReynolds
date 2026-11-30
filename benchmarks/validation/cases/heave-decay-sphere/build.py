import sys, json, re
import vof
from vof import fk, np
R, DEPTH, TOPZ, RMAX, BOX, M, RHO = 0.150, 0.900, 0.75, 4.5, 0.45, 7.056, 998.2
G_ = 9.82                                         # Table 1 of the paper
AL = np.radians(2.5)
DI, DO = 0.02, 0.60                               # mesh morph: rigid within DI of the sphere, still beyond DO

def main(H0, f, tend):
    vof.G = G_
    nr, ns, nq = int(round(46 * f)), int(round(110 * f)), int(round(26 * f))
    nout, nbot, ntop = int(round(95 * f)), int(round(22 * f)), int(round(16 * f))
    c45 = R * np.sqrt(0.5)
    mer = [(0, -R), (c45, -c45), (c45, c45), (0, R), (0, -BOX), (BOX, -BOX), (BOX, BOX), (0, BOX),        # 0..7
           (0, -DEPTH), (BOX, -DEPTH), (RMAX, -DEPTH), (RMAX, -BOX), (RMAX, BOX), (RMAX, TOPZ), (BOX, TOPZ), (0, TOPZ)]   # 8..15
    V, fr, bk = [], {}, {}
    for i, (r, z) in enumerate(mer):
        fr[i] = len(V); V.append((r * np.cos(AL), -r * np.sin(AL), z))
        if r == 0:
            bk[i] = fr[i]
        else:
            bk[i] = len(V); V.append((r * np.cos(AL), r * np.sin(AL), z))
    def hexa(a, b, c, d):                          # meridional quad, counter-clockwise seen from -y (r right, z up)
        return f"hex ({bk[a]} {bk[b]} {bk[c]} {bk[d]} {fr[a]} {fr[b]} {fr[c]} {fr[d]})"
    gr = 4.0
    mid = "((0.5 0.5 0.2)(0.5 0.5 5))"
    gout = 12.0
    B = [
     f"{hexa(4, 5, 1, 0)} ({nq} {nr} 1) simpleGrading (1 {1/gr} 1)",
     f"{hexa(1, 5, 6, 2)} ({nr} {ns} 1) simpleGrading ({gr} {mid} 1)",
     f"{hexa(3, 2, 6, 7)} ({nq} {nr} 1) simpleGrading (1 {gr} 1)",
     f"{hexa(8, 9, 5, 4)} ({nq} {nbot} 1) simpleGrading (1 0.4 1)",
     f"{hexa(9, 10, 11, 5)} ({nout} {nbot} 1) simpleGrading ({gout} 0.4 1)",
     f"{hexa(5, 11, 12, 6)} ({nout} {ns} 1) simpleGrading ({gout} {mid} 1)",
     f"{hexa(6, 12, 13, 14)} ({nout} {ntop} 1) simpleGrading ({gout} 2.5 1)",
     f"{hexa(7, 6, 14, 15)} ({nq} {ntop} 1) simpleGrading (1 2.5 1)"]
    q = lambda a, b: f"({fr[a]} {fr[b]} {bk[b]} {bk[a]})"
    arcs = []
    for a, b, th in ((0, 1, -67.5), (1, 2, 0.0), (2, 3, 67.5)):
        t = np.radians(th)
        for s, vv in ((-1, fr), (1, bk)):
            arcs.append(f"arc {vv[a]} {vv[b]} ({R*np.cos(t)*np.cos(AL):.12g} {s*R*np.cos(t)*np.sin(AL):.12g} {R*np.sin(t):.12g})")
    quads = [(4, 5, 1, 0), (1, 5, 6, 2), (3, 2, 6, 7), (8, 9, 5, 4), (9, 10, 11, 5), (5, 11, 12, 6), (6, 12, 13, 14), (7, 6, 14, 15)]
    front = " ".join(f"({fr[a]} {fr[b]} {fr[c]} {fr[d]})" for a, b, c, d in quads)
    back = " ".join(f"({bk[a]} {bk[b]} {bk[c]} {bk[d]})" for a, b, c, d in quads)
    fk.write("system/blockMeshDict", "scale 1; vertices (" + "\n".join("(%.12g %.12g %.12g)" % v for v in V) + ");\nblocks (" + "\n".join(B) + ");\nedges (" + "\n".join(arcs) + f""");
boundary ( sphere {{ type wall; faces ({q(0,1)} {q(1,2)} {q(2,3)}); }} bottom {{ type wall; faces ({q(8,9)} {q(9,10)}); }} far {{ type wall; faces ({q(10,11)} {q(11,12)} {q(12,13)}); }}
 atm {{ type patch; faces ({q(13,14)} {q(14,15)}); }} front {{ type wedge; faces ({front}); }} back {{ type wedge; faces ({back}); }} ); mergePatchPairs ();""")
    vof.props(water=(RHO, 1.004e-6), g=(0, 0, -G_)); vof.numerics(nonorth=1, extra_controls="correctPhi yes; moveMeshOuterCorrectors yes;")
    s = fk.Path("system/fvSolution").read_text().replace("nOuterCorrectors 1", "nOuterCorrectors 3").replace("nCorrectors 3", "nCorrectors 2")
    fk.Path("system/fvSolution").write_text(s)
    frac = np.sin(2 * AL) / (2 * np.pi)            # the flat-sided wedge's share of the full revolution
    fk.write("constant/dynamicMeshDict", f"""dynamicFvMesh dynamicMotionSolverFvMesh; motionSolverLibs (sixDoFRigidBodyMotion); solver sixDoFRigidBodyMotion;
sixDoFRigidBodyMotionCoeffs {{ patches (sphere); innerDistance {DI}; outerDistance {DO}; mass {M*frac:.10g}; momentOfInertia (1 1 1);
 initialCentreOfMass (0 0 0); centreOfMass (0 0 {H0}); orientation (1 0 0 0 1 0 0 0 1); velocity (0 0 0); angularMomentum (0 0 0); g (0 0 -{G_});
 accelerationRelaxation 0.9; accelerationDamping 1; report on; reportFreq 1; solver {{ type Newmark; }}
 constraints {{ up {{ sixDoFRigidBodyMotionConstraint line; centreOfRotation (0 0 0); direction (0 0 1); }} noRot {{ sixDoFRigidBodyMotionConstraint orientation; }} }} }}""")
    vof.control(tend, 1e-4, tend, "", maxCo=1.5, maxAlphaCo=0.5, max_dt=0.004)
    fk.sh("blockMesh", "log.blockMesh")
    # start from the same morph the motion solver will apply, with the sphere lifted by H0
    p = fk.Path("constant/polyMesh/points"); raw = p.read_bytes(); m = re.search(rb"\n(\d+)\s*\(", raw); n = int(m.group(1))
    P = np.frombuffer(raw, "<f8", n * 3, m.end()).reshape(n, 3).copy() if b"binary" in raw[:m.start()] else np.array(raw[m.end():].split(b"//")[0].replace(b"(", b" ").replace(b")", b" ").split()[:3*n], float).reshape(n, 3)
    d = np.maximum(np.linalg.norm(P, axis=1) - R, 0)
    w = 0.5 - 0.5 * np.cos(np.pi * np.clip((DO - d) / (DO - DI), 0, 1))
    P[:, 2] += w * H0
    fk.write("0/polyMesh/points", f"{n}\n(\n" + "\n".join("(%.12g %.12g %.12g)" % tuple(t) for t in P) + "\n)\n", "vectorField")
    fk.sh("checkMesh -time 0", "log.checkMesh", check=False)
    log = fk.Path("log.checkMesh").read_text()
    ncell = int(re.search(r"cells:\s+(\d+)", log).group(1))
    W = {"sphere": dict(U="type movingWallVelocity; value uniform (0 0 0);", p="type fixedFluxPressure; value uniform 0;", a="type zeroGradient;"), "bottom": "wall", "far": "slip", "atm": "atm", "front": "wedge", "back": "wedge"}
    vof.fields(W)
    # still water: exact for flat-topped cells, cell-centre height elsewhere
    fk.write("system/setAlphaFieldDict", "field alpha.water; type plane; normal (0 0 -1); origin (0 0 0);")
    fk.sh("setAlphaField", "log.setAlpha")
    fk.write("0/pointDisplacement", """dimensions [0 1 0 0 0 0 0]; internalField uniform (0 0 0);
boundaryField { sphere { type calculated; value uniform (0 0 0); } "(front|back)" { type wedge; } "(bottom|far|atm)" { type fixedValue; value uniform (0 0 0); } }
""", "pointVectorField")
    r = vof.run(1)
    out = fk.Path("log.interIsoFoam").read_text()
    T, Z, t = [], [], 0.0
    for l in out.splitlines():
        if l.startswith("Time = "):
            t = float(l.split()[2])
        elif "Centre of mass:" in l:
            z = float(l.replace(")", "").split()[-1])
            if T and T[-1] == t: Z[-1] = z
            else: T.append(t); Z.append(z)
    T, Z = np.array(T), np.array(Z)
    tt = np.arange(0, T[-1], 0.005)
    fk.csv("out/heave.csv", "t_s,z_m", [tt, np.interp(tt, np.r_[0, T], np.r_[H0, Z])])
    json.dump(dict(H0=H0, factor=f, cells=ncell, mesh_ok="Mesh OK" in log, wedge_fraction=float(frac), **r), open("out/info.json", "w"))

main(*map(float, sys.argv[1:]))
