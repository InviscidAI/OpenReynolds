from hk import fk, np, pool, ratio, resid, mesh_note, wall
from pathlib import Path
# Cylinder of unit diameter in a unit stream, 2D, polar grid to 25 D. Wall at 1, stream at 0.
PR, RO, TU, MUT = 0.71, 25.0, 0.005, 1.0      # the report gives no turbulence level; 0.5 percent and nut/nu = 1 taken before the run
END, AVG = 160.0, 60.0

def run(f, re, end=END, avg=AVG):
    nu = 1 / re
    n = lambda v: int(round(v * f))
    nr, na = n(110), n(60)
    y1 = 1.2e-3 * np.sqrt(8290 / re) / f * 1.0
    gr = ratio(nr, y1, RO - .5)
    s = np.sqrt(.5)
    P = [(r * c, r * d) for r in (.5, RO) for c, d in ((1, 0), (0, 1), (-1, 0), (0, -1))]
    arc = lambda a, b, r, k: f"arc {a+k*8} {b+k*8} ({r*(P[a][0]+P[b][0])/np.hypot(P[a][0]+P[b][0],P[a][1]+P[b][1]):.10g} {r*(P[a][1]+P[b][1])/np.hypot(P[a][0]+P[b][0],P[a][1]+P[b][1]):.10g} {k*.1})"
    ar = " ".join(arc(i, (i + 1) % 4, .5, k) + " " + arc(4 + i, 4 + (i + 1) % 4, RO, k) for i in range(4) for k in (0, 1))
    B = lambda i: f"hex ({i} {4+i} {4+(i+1)%4} {(i+1)%4} {8+i} {12+i} {12+(i+1)%4} {8+(i+1)%4}) ({nr} {na} 1) simpleGrading ({gr:.6g} 1 1)"
    q = lambda a, b: f"({a} {b} {b+8} {a+8})"
    fk.write("system/blockMeshDict", f"""scale 1; vertices ({' '.join(f'({x} {y} {z})' for z in (0, .1) for x, y in P)});
blocks ( {' '.join(B(i) for i in range(4))} ); edges ( {ar} ); boundary (
 cyl {{ type wall; faces ({' '.join(q(i,(i+1)%4) for i in range(4))}); }}
 far {{ type patch; faces ({' '.join(q(4+i,4+(i+1)%4) for i in range(4))}); }}
 sides {{ type empty; faces ({' '.join(f'({i} {4+i} {4+(i+1)%4} {(i+1)%4}) ({8+i} {12+i} {12+(i+1)%4} {8+(i+1)%4})' for i in range(4))}); }} ); mergePatchPairs ();""")
    k = 1.5 * TU ** 2; om = k / (MUT * nu)
    e = {"sides": "type empty;"}
    io = lambda a: f"type inletOutlet; inletValue uniform {a:g}; value uniform {a:g};"
    fk.field("0/U", "[0 1 -1 0 0 0 0]", "uniform (1 0.02 0)", {"cyl": "type noSlip;", "far": "type freestreamVelocity; freestreamValue uniform (1 0 0); value uniform (1 0 0);", **e}, vector=True)
    fk.field("0/p", "[0 2 -2 0 0 0 0]", "uniform 0", {"cyl": "type zeroGradient;", "far": "type freestreamPressure; freestreamValue uniform 0; value uniform 0;", **e})
    fk.field("0/k", "[0 2 -2 0 0 0 0]", f"uniform {k:g}", {"cyl": "type fixedValue; value uniform 1e-12;", "far": io(k), **e})
    fk.field("0/omega", "[0 0 -1 0 0 0 0]", f"uniform {om:g}", {"cyl": f"type omegaWallFunction; value uniform {om:g};", "far": io(om), **e})
    fk.field("0/nut", "[0 2 -1 0 0 0 0]", f"uniform 0", {"cyl": "type nutLowReWallFunction; value uniform 0;", "far": "type calculated; value uniform 0;", **e})
    fk.field("0/T", "[0 0 0 0 0 0 0]", "uniform 0", {"cyl": "type fixedValue; value uniform 1;", "far": io(0), **e})
    fk.transport(nu); fk.turbulence("kOmegaSST")
    fk.write("system/fvSchemes", """ddtSchemes { default backward; } gradSchemes { default Gauss linear; grad(U) cellLimited Gauss linear 1; }
divSchemes { default none; div(phi,U) Gauss linearUpwind grad(U); div(phi,k) Gauss limitedLinear 1; div(phi,omega) Gauss limitedLinear 1; div(phi,T) Gauss limitedLinear 1; div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; } interpolationSchemes { default linear; } snGradSchemes { default corrected; } wallDist { method meshWave; }
""")
    fk.write("system/fvSolution", """solvers { p { solver GAMG; smoother DICGaussSeidel; tolerance 1e-6; relTol 0.01; } pFinal { $p; relTol 0; }
 "(U|k|omega|T).*" { solver PBiCGStab; preconditioner DILU; tolerance 1e-9; relTol 0; } }
PIMPLE { nOuterCorrectors 1; nCorrectors 3; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; }
relaxationFactors { equations { ".*" 1; } }
""")
    from hk import scalar_fo
    fa = (f"fa {{ type fieldAverage; libs (fieldFunctionObjects); timeStart {avg}; writeControl writeTime; fields ( p {{ mean on; prime2Mean off; base time; }} T {{ mean on; prime2Mean off; base time; }} U {{ mean on; prime2Mean off; base time; }} ); }} "
          f"fc {{ type forceCoeffs; libs (forces); patches (cyl); rho rhoInf; rhoInf 1; liftDir (0 1 0); dragDir (1 0 0); CofR (0 0 0); pitchAxis (0 0 1); magUInf 1; lRef 1; Aref 0.1; writeControl timeStep; writeInterval 5; }}")
    fk.control("pimpleFoam", end, 2e-4, write_every=end, write_control="adjustableRunTime", functions=scalar_fo(PR) + " " + fa, extra="adjustTimeStep yes; maxCo 2; maxDeltaT 0.02;")
    fk.sh("blockMesh", "log.blockMesh")
    nc, ok = fk.cells(), fk.mesh_ok() or mesh_note()
    fk.sh("pimpleFoam", "log.pimpleFoam")
    x, g = wall("cyl", "TMean")
    r = np.hypot(x[:, 0], x[:, 1]); Nu = -(g[:, 0] * x[:, 0] + g[:, 1] * x[:, 1]) / r
    th = np.degrees(np.arctan2(np.abs(x[:, 1]), -x[:, 0]))      # from the front; both halves folded
    o = np.argsort(th)
    fk.write("system/cp", "type surfaces; libs (sampling); interpolationScheme cell; surfaceFormat raw; writeControl writeTime; fields (pMean); surfaces { w { type patch; patches (cyl); interpolate false; } }\n")
    fk.sh("postProcess -latestTime -func cp", "log.cp")
    a = np.loadtxt(next(Path("postProcessing/cp").rglob("pMean*")), comments="#")
    tp = np.degrees(np.arctan2(np.abs(a[:, 1]), -a[:, 0])); op = np.argsort(tp)
    two = lambda t, v: np.c_[.5 * (t[0::2] + t[1::2]), .5 * (v[0::2] + v[1::2])]        # folded pairs
    F = np.loadtxt(next(Path("postProcessing/fc").rglob("coefficient*.dat")), comments="#")
    F = F[F[:, 0] > avg]
    half = F[:, 0] > avg + (end - avg) / 2
    cl = F[:, 4]; up = np.where((cl[:-1] < cl.mean()) & (cl[1:] >= cl.mean()))[0]
    st = (len(up) - 1) / (F[up[-1], 0] - F[up[0], 0]) if len(up) > 2 else 0.0
    return nc, ok, resid("log.pimpleFoam"), two(th[o], Nu[o]), two(tp[op], 2 * a[op, 3]), float(F[:, 1].mean()), float(F[half, 1].mean() / F[~half, 1].mean() - 1), float(st), float(cl.std())

if __name__ == "__main__":
    J = {"8290": (1.0, 8290), "39800_g1": (.6, 39800), "39800_g2": (.85, 39800), "39800_g3": (1.2, 39800), "101300": (1.0, 101300)}
    O = pool(run, J)
    for k, r in O.items():
        fk.csv(f"out/nu_{k}.csv", "angle_deg,Nu", r[3].T); fk.csv(f"out/cp_{k}.csv", "angle_deg,Cp", r[4].T)
    G = [O[f"39800_g{i}"] for i in (1, 2, 3)]
    fk.csv("out/grid.csv", "cells,Nu,Nu_front,Cd", list(zip(*[(r[0], r[3][:, 1].mean(), r[3][r[3][:, 0] < 90, 1].mean(), r[5]) for r in G])))
    r = G[2]
    fk.meta(cells=int(r[0]), check_mesh=r[1], residuals=r[2], Cd={k: o[5] for k, o in O.items()}, Cd_drift_between_window_halves={k: o[6] for k, o in O.items()}, Strouhal={k: o[7] for k, o in O.items()}, Cl_rms={k: o[8] for k, o in O.items()}, solver_version="OpenFOAM v2512")
