import sys, json
import vof
from vof import fk, np
HB, W = 0.13535, 3.402
Z = np.loadtxt("bathy.csv", delimiter=",")          # 393 x 244 nodes, 14 mm, elevation relative to still water
XN, YN = np.arange(393) * 0.014, np.arange(244) * 0.014
GA = [(4.521, 1.196), (4.521, 1.696), (4.521, 2.196)]
RUN = [(5.1575, 1.8800), (5.0300, 2.2062), (4.9975, 2.3200)]   # nominal runup stations, OBS_RUNUP.txt

def bed(x, y):
    x, y = np.clip(np.asarray(x, float), 0, XN[-1]), np.clip(np.asarray(y, float), 0, YN[-1])
    i, j = np.minimum((x / .014).astype(int), 391), np.minimum((y / .014).astype(int), 242)
    u, v = x / .014 - i, y / .014 - j
    return (1-u)*(1-v)*Z[i, j] + u*(1-v)*Z[i+1, j] + (1-u)*v*Z[i, j+1] + u*v*Z[i+1, j+1]

def grow(a, b, d0, d1):
    """Nodes from a to b, spacing d0 at a growing (or not) to d1 at b."""
    n = int(round(2 * (b - a) / (d0 + d1)))
    w = np.linspace(d0, d1, n)
    return list(a + np.cumsum(w) * (b - a) / w.sum())

SNAPPY = """castellatedMesh true; snap true; addLayers false; mergeTolerance 1e-7;
geometry { terrain.stl { type triSurfaceMesh; name bed; } }
castellatedMeshControls { maxLocalCells 5000000; maxGlobalCells 5000000; minRefinementCells 0; nCellsBetweenLevels 1; features ();
 refinementSurfaces { bed { level (0 0); patchInfo { type wall; } } } resolveFeatureAngle 60; refinementRegions {}
 locationInMesh (0.1013 0.1017 0.0511); allowFreeStandingZoneFaces false; }
snapControls { nSmoothPatch 5; tolerance 2.0; nSolveIter 100; nRelaxIter 8; nFeatureSnapIter 0; }
addLayersControls { relativeSizes true; layers {} expansionRatio 1; finalLayerThickness 0.3; minThickness 0.1; nGrow 0; featureAngle 60; nRelaxIter 3; nSmoothSurfaceNormals 1; nSmoothNormals 1; nSmoothThickness 1; maxFaceThicknessRatio 0.5; maxThicknessToMedialRatio 0.3; minMedianAxisAngle 90; nBufferCellsNoExtrude 0; nLayerIter 10; }
meshQualityControls { maxNonOrtho 70; maxBoundarySkewness 20; maxInternalSkewness 4; maxConcave 80; minVol 1e-14; minTetQuality 1e-30; minArea -1; minTwist 0.01; minDeterminant 1e-4; minFaceWeight 0.02; minVolRatio 0.01; minTriangleTwist -1; nSmoothScale 4; errorReduction 0.75; relaxed { maxNonOrtho 78; } }
"""

def terrain_stl():
    """The 14 mm terrain as triangles, carried 0.1 m past the basin on every side."""
    x = np.r_[-0.1, XN, XN[-1] + 0.1]; y = np.r_[-0.1, YN, YN[-1] + 0.1]
    z = np.pad(Z, 1, mode="edge")
    P = np.stack([*np.meshgrid(x, y, indexing="ij"), z], axis=-1)
    a, b, c, d = P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]
    T = np.concatenate([np.stack([a, b, c], axis=2).reshape(-1, 3, 3), np.stack([a, c, d], axis=2).reshape(-1, 3, 3)]).astype("<f4")
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    rec = np.zeros(len(T), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, T
    fk.Path("constant/triSurface").mkdir(parents=True, exist_ok=True)
    fk.Path("constant/triSurface/terrain.stl").write_bytes(b"terrain".ljust(80) + np.uint32(len(T)).tobytes() + rec.tobytes())

def main(f, ranks):
    df = 0.0165 / f
    xs = [0.0] + grow(0, 3.6, 0.055 / f, 0.04 / f) + grow(3.6, 4.6, 0.04 / f, df) + grow(4.6, XN[-1], df, df)
    ys = [0.0] + grow(0, 1.5, 0.05 / f, df) + grow(1.5, 2.45, df, df) + grow(2.45, W, df, 0.05 / f)
    dzu = 0.0036 / f
    k0, k1 = int(round(0.020 / dzu)), int(round(0.030 / dzu))
    lev = [-dzu * k for k in range(k0, 0, -1)] + [dzu * k for k in range(k1 + 1)]
    d = dzu
    while lev[-1] < 0.155:
        d = min(1.12 * d, 0.009 / f); lev.append(lev[-1] + d)
    d = dzu
    while lev[0] > -0.150:
        d *= 1.25; lev.insert(0, lev[0] - d)
    lev = np.array(lev)
    vof.props(sigma=0)                                     # the wall contact angle is unknown; at 90 degrees it would hold the shoreline back 3 mm
    vof.numerics(nonorth=1)
    # fixed grid of wetness probes on the bed over the pocket beach and valley
    px, py = np.arange(4.75, 5.40, 0.0125), np.arange(1.5, 2.5, 0.0125)
    PX, PY = [v.ravel() for v in np.meshgrid(px, py, indexing="ij")]
    pts = " ".join("(%.6g %.6g %.6g)" % p for p in zip(PX, PY, bed(PX, PY) + 0.002))
    cols = [(x, y, np.r_[float(bed(x, y)), lev[lev > bed(x, y) + 1e-5]]) for x, y in GA + [(0.03, 1.7)]]
    fo = vof.columns("lev", cols, 0.05)
    fo += f"wet {{ type probes; libs (sampling); fields (alpha.water); interpolationScheme cell; probeLocations ({pts}); executeControl runTime; executeInterval 0.05; writeControl runTime; writeInterval 0.05; timeStart 13; }}\n"
    tend = 22.5
    vof.control(tend, 1e-3, tend, fo, maxCo=1.0, maxAlphaCo=0.6, max_dt=0.02)
    vof.column_mesh(xs, ys, lambda x, y: np.tile(lev, (len(x), 1)), ["xmin:patch", "xmax:wall", "ymin:wall", "ymax:wall", "floor:wall", "atm:patch"])
    terrain_stl()
    fk.write("system/snappyHexMeshDict", SNAPPY)
    fk.sh("snappyHexMesh -overwrite && rm -rf constant/triSurface 0/cellLevel 0/pointLevel", "log.snappy")
    # The record at x = 0 enters as a volume flux through the lower part of that face, under the surface.
    zin = -dzu * k0 + 1e-6
    fk.write("system/topoSetDict", f"""actions ( {{ name inl; type faceSet; action new; source patchToFace; patch xmin; }}
 {{ name inl; type faceSet; action subset; source boxToFace; box (-1 -1 -1) (1 10 {zin}); }} );""")
    fk.write("system/createPatchDict", "pointSync false; patches ( { name inlet; patchInfo { type patch; } constructFrom set; set inl; } );")
    fk.sh("topoSet && createPatch -overwrite", "log.createPatch")
    n = fk.cells()
    t, e = np.loadtxt("input.csv", delimiter=",", skiprows=1).T
    q = 2 * (np.sqrt(vof.G * (HB + e)) - np.sqrt(vof.G * HB)) * (HB + e) * W     # progressive long wave: u = 2(c - c0)
    tab = " ".join("(%.4g %.8g)" % p for p in zip(t, q))
    P = {"inlet": dict(U=f"type flowRateInletVelocity; volumetricFlowRate table ({tab}); value uniform (0 0 0);", p="type fixedFluxPressure; value uniform 0;", a="type fixedValue; value uniform 1;"),
         "xmin": "slip", "xmax": "slip", "ymin": "slip", "ymax": "slip", "bed": "wall", "floor": "wall", "atm": "atm"}
    vof.fields(P)
    C, V = vof.centres()
    a = (C[:, 2] < 0) * 1.0                                # still water: z = 0 is a layer boundary
    vof.fields(P, alpha=vof.nonuniform(a))
    r = vof.run(int(ranks))
    t, h = vof.read_columns("lev", cols)
    still = -np.array([float(bed(x, y)) for x, y in GA] + [float(bed(.03, 1.7))])
    fk.csv("out/gauges.csv", "t_s,g5,g7,g9,inlet", [t, *(h - still).T * 100])
    t, w = vof.read_probes("wet", "alpha.water")
    wet = w.max(0) > 0.5
    zb = bed(PX, PY)
    rows = []
    for x, y in RUN:
        # highest wetted bed point within 0.10 m of the station in x and 0.03 m across
        k = wet & (abs(PY - y) < 0.03) & (abs(PX - x) < 0.10)
        m = np.argmax(np.where(k, zb, -1))
        rows.append((x, y, PX[m], PY[m], zb[m]))
    fk.csv("out/runup.csv", "x_station,y_station,x_wet,y_wet,R_m", list(zip(*rows)))
    fk.csv("out/wetline.csv", "y,x_max_wet,z", [py, [PX[(PY == v) & wet].max() if ((PY == v) & wet).any() else np.nan for v in py], [zb[(PY == v) & wet].max() if ((PY == v) & wet).any() else np.nan for v in py]])
    json.dump(dict(factor=f, df=df, dz=dzu, cells=n, mesh_ok=fk.mesh_ok(), **r), open("out/info.json", "w"))

main(*map(float, sys.argv[1:]))
