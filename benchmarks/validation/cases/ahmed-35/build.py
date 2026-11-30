"""Ahmed body, 35 degree slant, half model, wall functions. X from the tail, y from the symmetry plane, z from the floor; m, m/s."""
import sys; sys.path.insert(0, "..")
import os
from pathlib import Path
import numpy as np, foamkit as fk
U0, NU, L, SL, ANG = 40.0, 15e-6, 1.044, 0.222, np.radians(35.0)
ITERS = int(os.environ.get("ITERS", "2800"))
GRIDS = ((0.125, 5), (0.095, 5))   # background cell, surface level

def stl():
    q = np.loadtxt("front.csv", delimiter=",", skiprows=1).reshape(-1, 200, 3)[:, ::4] / 1000   # Ahmed's front, quarter, y >= 0, z from mid-height
    last = np.loadtxt("front.csv", delimiter=",", skiprows=1).reshape(-1, 200, 3)[:, -1:] / 1000
    q = np.concatenate([q, last], 1)
    W, HH = q[-1, 0, 1], 0.144
    q[-1, :, 2] = np.where(q[-1, :, 2] > .1435, HH, q[-1, :, 2])
    e0 = q[:, :1].copy(); e0[..., 2] = 0; e1 = q[:, -1:].copy(); e1[..., 1] = 0
    g = np.concatenate([e0, q, e1], 1)
    T = []
    def quad(a, b, c, d):
        T.append((a, b, c)); T.append((a, c, d))
    for i in range(g.shape[0] - 1):
        for j in range(g.shape[1] - 1):
            quad(g[i, j], g[i, j + 1], g[i + 1, j + 1], g[i + 1, j])
    for j in range(1, g.shape[1]):
        T.append((np.zeros(3), g[0, j - 1], g[0, j]))
    T = np.array(T)
    T = np.concatenate([T, T * [1, 1, -1]])
    # shift to tail origin and floor; then the straight part and the slanted rear as quads from the last outline
    out = T + [-L, 0, .05 + HH]
    ring = np.concatenate([g[-1], (g[-1] * [1, 1, -1])[::-1]]) + [-L, 0, .05 + HH]     # y >= 0 outline, bottom to top order not needed
    top, bot = .05 + 2 * HH, .05
    xs = -SL * np.cos(ANG); zs = top - SL * np.sin(ANG)
    R = []
    def rect(a, b, c, d):
        a, b, c, d = map(np.array, (a, b, c, d)); R.append((a, b, c)); R.append((a, c, d))
    x0 = -L + .1
    rect((x0, W, bot), (0, W, bot), (0, W, zs), (xs, W, top)); R.append((np.array((x0, W, bot)), np.array((xs, W, top)), np.array((x0, W, top))))
    rect((x0, 0, bot), (0, 0, bot), (0, W, bot), (x0, W, bot))
    rect((x0, 0, top), (xs, 0, top), (xs, W, top), (x0, W, top))
    rect((xs, 0, top), (0, 0, zs), (0, W, zs), (xs, W, top))
    rect((0, 0, bot), (0, W, bot), (0, W, zs), (0, 0, zs))
    allT = np.concatenate([out, np.array(R)])
    allT = np.concatenate([allT, allT * [1, -1, 1]])
    area = np.linalg.norm(np.cross(allT[:, 1] - allT[:, 0], allT[:, 2] - allT[:, 0]), axis=1)
    allT = allT[area > 1e-12]
    os.makedirs("constant/triSurface", exist_ok=True)
    with open("constant/triSurface/body.stl", "w") as f:
        f.write("solid body\n")
        for t in allT:
            f.write("facet normal 0 0 0\nouter loop\n" + "".join("vertex %.7g %.7g %.7g\n" % tuple(p) for p in t) + "endloop\nendfacet\n")
        f.write("endsolid body\n")

def mesh(dx, lev):
    fk.control("simpleFoam", 1); fk.steady()
    n = lambda a: int(round(a / dx))
    X0, X1, XF, Y, Z = -4.044, 5.0, -2.544, 2.0, 2.4
    xs = [X0, XF, X1]; pts = [(x, y, z) for z in (0, Z) for y in (0, Y) for x in xs]
    v = "\n".join("(%g %g %g)" % p for p in pts)
    hx = lambda i, a: f" hex ({i} {i+1} {i+4} {i+3} {i+6} {i+7} {i+10} {i+9}) ({n(a)} {n(Y)} {n(Z)}) simpleGrading (1 1 1)"
    fk.write("system/blockMeshDict", f"""scale 1; vertices ({v}); blocks ({hx(0, XF-X0)} {hx(1, X1-XF)}); edges ();
boundary ( inlet {{ type patch; faces ((0 3 9 6)); }} outlet {{ type patch; faces ((2 8 11 5)); }} sym {{ type symmetryPlane; faces ((0 6 7 1) (1 7 8 2)); }}
 slip {{ type patch; faces ((3 4 10 9) (4 5 11 10) (6 9 10 7) (7 10 11 8) (0 1 4 3)); }} floor {{ type wall; faces ((1 2 5 4)); }} ); mergePatchPairs ();""")
    h = dx / 2**lev
    fk.write("system/surfaceFeatureExtractDict", "body.stl { extractionMethod extractFromSurface; extractFromSurfaceCoeffs { includedAngle 150; } writeObj no; }\n")
    st = "\n".join(f"stilt{i} {{ type searchableCylinder; point1 ({x-L} 0.1635 -0.02); point2 ({x-L} 0.1635 0.06); radius 0.015; }}" for i, x in enumerate((.202, .672)))
    box = lambda nm, a, b: f"{nm} {{ type searchableBox; min ({a[0]} {a[1]} {a[2]}); max ({b[0]} {b[1]} {b[2]}); }}"
    fk.write("system/snappyHexMeshDict", f"""castellatedMesh true; snap true; addLayers true;
geometry {{ body.stl {{ type triSurfaceMesh; name body; }} {st}
 {box('b1', (-1.6, -1, -1), (1.6, .6, .7))} {box('b2', (-1.15, -1, -1), (.8, .34, .5))} {box('b3', (-.35, -1, -1), (.45, .25, .42))} }}
castellatedMeshControls {{ maxLocalCells 4000000; maxGlobalCells 9000000; minRefinementCells 10; maxLoadUnbalance 0.1; nCellsBetweenLevels 3; resolveFeatureAngle 30;
 features ( {{ file "body.eMesh"; level {lev}; }} );
 refinementSurfaces {{ body {{ level ({lev} {lev}); patchInfo {{ type wall; }} }} stilt0 {{ level ({lev} {lev}); patchInfo {{ type wall; }} }} stilt1 {{ level ({lev} {lev}); patchInfo {{ type wall; }} }} }}
 refinementRegions {{ b1 {{ mode inside; levels ((1 {lev-3})); }} b2 {{ mode inside; levels ((1 {lev-2})); }} b3 {{ mode inside; levels ((1 {lev-1})); }} }}
 locationInMesh (-3.0123 1.0123 1.0123); allowFreeStandingZoneFaces true; }}
snapControls {{ nSmoothPatch 3; tolerance 2.0; nSolveIter 60; nRelaxIter 5; nFeatureSnapIter 12; implicitFeatureSnap false; explicitFeatureSnap true; multiRegionFeatureSnap false; }}
addLayersControls {{ relativeSizes false; layers {{ body {{ nSurfaceLayers 4; }} floor {{ nSurfaceLayers 4; }} }} expansionRatio 1.25; firstLayerThickness 8e-4; minThickness 3e-4; nGrow 0; featureAngle 130; slipFeatureAngle 30; nRelaxIter 5; nSmoothSurfaceNormals 2; nSmoothNormals 3; nSmoothThickness 10; maxFaceThicknessRatio 0.6; maxThicknessToMedialRatio 0.4; minMedialAxisAngle 90; nBufferCellsNoExtrude 0; nLayerIter 40; }}
meshQualityControls {{ maxNonOrtho 65; maxBoundarySkewness 20; maxInternalSkewness 4; maxConcave 80; minVol 1e-15; minTetQuality 1e-15; minArea -1; minTwist 0.02; minDeterminant 0.001; minFaceWeight 0.03; minVolRatio 0.01; minTriangleTwist -1; nSmoothScale 4; errorReduction 0.75; relaxed {{ maxNonOrtho 70; }} }}
mergeTolerance 1e-6;
""")
    fk.sh("rm -rf constant/polyMesh processor* 0 [1-9]* postProcessing; surfaceFeatureExtract && blockMesh", "log.blockMesh")
    fk.write("system/decomposeParDict", f"numberOfSubdomains {fk.CORES};\nmethod scotch;\n")
    fk.sh(f"decomposePar -force && mpirun --allow-run-as-root --oversubscribe --bind-to none -np {fk.CORES} snappyHexMesh -overwrite -parallel && reconstructParMesh -constant -mergeTol 1e-6 && rm -rf processor*", "log.snappy")

def setup():
    k = 1.5 * (.0025 * U0) ** 2; om = k / (10 * NU)
    W = '"(body|floor|stilt.*)"'; z = "type zeroGradient;"; s = {"sym": "type symmetryPlane;", "slip": "type slip;"}
    out = lambda v: f"type inletOutlet; inletValue uniform {v}; value uniform {v};"
    fk.field("0/U", "[0 1 -1 0 0 0 0]", f"uniform ({U0} 0 0)", {"inlet": f"type fixedValue; value uniform ({U0} 0 0);", "outlet": out("(0 0 0)"), W: "type noSlip;", **s}, vector=True)
    fk.field("0/p", "[0 2 -2 0 0 0 0]", "uniform 0", {"inlet": z, "outlet": "type fixedValue; value uniform 0;", W: z, **s})
    fk.field("0/k", "[0 2 -2 0 0 0 0]", f"uniform {k:g}", {"inlet": f"type fixedValue; value uniform {k:g};", "outlet": out(f"{k:g}"), W: f"type kqRWallFunction; value uniform {k:g};", **s})
    fk.field("0/omega", "[0 0 -1 0 0 0 0]", f"uniform {om:g}", {"inlet": f"type fixedValue; value uniform {om:g};", "outlet": out(f"{om:g}"), W: f"type omegaWallFunction; blended true; value uniform {om:g};", **s})
    fk.field("0/nut", "[0 2 -1 0 0 0 0]", "uniform 0", {"inlet": "type calculated; value uniform 0;", "outlet": "type calculated; value uniform 0;", W: "type nutUSpaldingWallFunction; value uniform 0;", **s})
    fk.transport(NU); fk.turbulence("kOmegaSST"); fk.steady(tol=1e-7, nonorth=1, rp=.5, rU=.8, rt=.6)
    av = "".join(f"{n} {{ mean on; prime2Mean off; base time; }} " for n in ("U", "p"))
    fk.control("simpleFoam", ITERS, write_every=ITERS, functions=f"""fc {{ type forceCoeffs; libs (forces); patches (body); rho rhoInf; rhoInf 1; log false; liftDir (0 0 1); dragDir (1 0 0); pitchAxis (0 1 0); CofR (0 0 0); magUInf {U0}; lRef {L}; Aref 0.056016; }}
 avg {{ type fieldAverage; libs (fieldFunctionObjects); timeStart {ITERS * .7:g}; writeControl writeTime; fields ({av}); }}""")

def cloud(name, pts, field):
    fk.write(f"system/{name}", f"type sets; libs (sampling); interpolationScheme cellPoint; setFormat raw; writeControl writeTime; fields ({field}); sets {{ c {{ type cloud; axis xyz; points ({' '.join('(%g %g %g)' % tuple(p) for p in pts)}); }} }}\n")
    fk.sh(f"postProcess -func {name} -latestTime", f"log.{name}")
    t = sorted(Path(f"postProcessing/{name}").iterdir(), key=lambda p: float(p.name))[-1]
    return np.loadtxt(next(t.glob("c_*")), comments="#")

ref = np.loadtxt("reference/u_sym.csv", delimiter=",", comments="#", skiprows=2)
prs = np.loadtxt("reference/cp_rear.csv", delimiter=",", comments="#", skiprows=2)
stl(); rows = []
for i, (dx, lev) in enumerate(GRIDS):
    mesh(dx, lev); setup(); n = fk.cells(); ok = fk.mesh_ok()
    fk.sh("cp log.checkMesh out/checkMesh.log; tail -60 log.snappy > out/snappy.tail; renumberMesh -overwrite", "log.renumber")
    print(i, n, ok, flush=True)
    fk.solve("simpleFoam")
    tag = "" if i == len(GRIDS) - 1 else f"g{i}_"
    p = ref[:, :3] / 1000; p[:, 1] = 1e-4
    a = cloud("cu", p, "UMean"); fk.csv(f"out/{tag}u_sym.csv", "x,y,z,ux,uy,uz", list(a.T))
    q = prs[:, :3] / 1000; q[:, 1] = np.abs(q[:, 1]) + 1e-4
    slant = (q[:, 0] < -1e-6)                      # 3 mm off the surface along its normal
    q[slant] += 3e-3 * np.array([np.sin(ANG), 0, np.cos(ANG)]); q[~slant, 0] += 3e-3
    fl = slant & (prs[:, 0] < -181.8); q[fl] = prs[fl, :3] / 1000; q[fl, 1] = np.abs(q[fl, 1]) + 1e-4; q[fl, 2] += 3e-3
    b = cloud("cp", q, "pMean"); r = cloud("cr", [(-4.0, 1.0, 1.2)], "pMean").ravel()[-1]
    fk.csv(f"out/{tag}cp_rear.csv", "x,y,z,cp", [b[:, 0], b[:, 1], b[:, 2], (b[:, 3] - r) / (.5 * U0**2)])
    fc = np.loadtxt(sorted(Path("postProcessing/fc").glob("*/coefficient*.dat"))[-1], comments="#")
    t = fc[int(.7 * len(fc)):]
    s = fk.wall_shear("body", "simpleFoam")
    rows.append((n, t[:, 1].mean(), np.ptp(t[:, 1]), t[:, 4].mean(), float(r), fc[-1, 0])); res = fk.final_residuals("log.simpleFoam")
    print(rows[-1], res, flush=True)
fk.csv("out/grid.csv", "cells,c1_half,c1_range,c4_half,p_ref,iterations", list(zip(*rows)))
fk.meta(cells=n, mesh_ok=ok, residuals=res, solver_version="OpenFOAM v2512")
