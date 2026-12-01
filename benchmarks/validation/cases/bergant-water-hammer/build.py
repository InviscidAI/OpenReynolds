"""Water hammer in a 37.2 m copper pipe: axisymmetric laminar compressible-liquid solve."""
import sys; sys.path[:0] = ["..", "../../.."]
import json, math
import numpy as np, foamkit as fk
L, R, V0, A, RHO = 37.2, 0.01105, 0.10, 1319.0, 999.0
NU = V0 * 2 * R / 1870                                   # the paper's Reynolds number, 1870
TC, G, H0, TEND = 0.009, 9.81, 32.0, 1.01
MU, PSI = RHO * NU, 1 / A**2                             # psi carries the measured wave speed, pipe elasticity included

def build(nx, nr):
    half = math.radians(2.5)
    y, z = R * math.cos(half), R * math.sin(half)
    # radial cells shrink toward the wall
    r = 1 / (1 + .06 * 48 / nr); g = r ** (nr - 1)
    fk.write("system/blockMeshDict", f"""scale 1; vertices ((0 0 0) ({L} 0 0) ({L} {y} {-z}) (0 {y} {-z}) ({L} {y} {z}) (0 {y} {z}));
blocks ( hex (0 1 2 3 0 1 4 5) ({nx} {nr} 1) simpleGrading (1 {g:.8g} 1) ); edges ();
boundary ( tank {{ type patch; faces ((0 5 3 0)); }} valve {{ type patch; faces ((1 2 4 1)); }} wall {{ type wall; faces ((3 5 4 2)); }}
 front {{ type wedge; faces ((0 1 2 3)); }} back {{ type wedge; faces ((0 5 4 1)); }} axis {{ type empty; faces ((0 1 1 0)); }} ); mergePatchPairs ();""")
    dt = L / nx / A / 4
    app = "sonicLiquidFoam"
    pr = f"""Hv {{ type surfaceFieldValue; libs (fieldFunctionObjects); writeFields no; regionType patch; name valve; operation areaAverage; fields (p U); writeControl timeStep; writeInterval 4; log no; surfaceFormat none; }}
 mid {{ type probes; libs (sampling); fields (p); probeLocations (({L / 2} {R / 2} 0)); writeControl timeStep; writeInterval 4; }}"""
    fk.control(app, TEND, dt, write_every=TEND, functions=pr, write_control="runTime")
    prof = f"{2 * V0}*(1-(pow(pos().y(),2)+pow(pos().z(),2))/{R * R})"
    grad = 8 * MU * V0 / R**2                            # steady Poiseuille pressure fall, Pa/m
    W = '"(front|back)"'
    fk.field("0/U", "[0 1 -1 0 0 0 0]", "uniform (0 0 0)", {"tank": "type pressureInletOutletVelocity; value uniform (0 0 0);",
        "valve": f'type exprFixedValue; value uniform (0 0 0); valueExpr "vector({prof}*max(0, 1-time()/{TC}), 0, 0)";', "wall": "type noSlip;", W: "type wedge;", "axis": "type empty;"}, vector=True)
    fk.field("0/p", "[1 -1 -2 0 0 0 0]", "uniform 0", {"tank": "type fixedValue; value uniform 0;", "valve": "type zeroGradient;", "wall": "type zeroGradient;", W: "type wedge;", "axis": "type empty;"})
    fk.write("constant/thermodynamicProperties", f"rho0 {RHO}; p0 0; psi {PSI:.10g};")
    fk.write("constant/transportProperties", f"mu {MU:.8g};")
    fk.write("system/fvSchemes", """ddtSchemes { default backward; } gradSchemes { default Gauss linear; } divSchemes { default Gauss linear; }
laplacianSchemes { default Gauss linear corrected; } interpolationSchemes { default linear; } snGradSchemes { default corrected; }""")
    fk.write("system/fvSolution", """solvers { p { solver PBiCGStab; preconditioner DILU; tolerance 1e-9; relTol 1e-3; } pFinal { $p; relTol 1e-5; }
 "(U|rho).*" { solver PBiCGStab; preconditioner DILU; tolerance 1e-12; relTol 1e-6; } } PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 0; } PISO { nCorrectors 2; nNonOrthogonalCorrectors 0; }""")
    fk.sh("blockMesh", "log.blockMesh")
    n, ok = fk.cells(), fk.mesh_ok()
    fk.write("system/setExprFieldsDict", f"""expressions (
 U {{ field U; dimensions [0 1 -1 0 0 0 0]; expression #{{ vector({prof}, 0, 0) #}}; }}
 p {{ field p; dimensions [1 -1 -2 0 0 0 0]; expression #{{ -{grad:.8g}*pos().x() #}}; }} );""")
    fk.sh("setExprFields", "log.setExpr")
    fk.solve(app, parallel=False)
    rows = [l.replace("(", " ").replace(")", " ").split() for l in open("postProcessing/Hv/0/surfaceFieldValue.dat") if l[0] != "#"]
    v = np.array([[float(x) for x in r] for r in rows])
    m = np.array([[float(x) for x in l.split()] for l in open("postProcessing/mid/0/p") if l[0] != "#"])
    k = min(len(v), len(m)); v, m = v[:k], m[:k]
    # density is proportional to pressure, so heads use the reference density, as the paper's do
    np.savetxt("trace.csv", np.column_stack([v[:, 0], H0 + v[:, 1] / RHO / G, H0 + m[:, 1] / RHO / G]), delimiter=",")
    json.dump(dict(nx=nx, nr=nr, cells=n, ok=ok, dt=dt, rise=float(v[:, 1].max() / RHO / G)), open("r.json", "w"))

if sys.argv[1] != "collect":
    build(int(sys.argv[1]), int(sys.argv[2])); sys.exit()
R_ = [json.load(open(f"w/{n}/r.json")) for n in (100, 200, 400)]
t = np.arange(0, 1.0, .0005)
out = [t]
for n in (100, 200, 400):
    a = np.loadtxt(f"w/{n}/trace.csv", delimiter=",")
    out.append(np.interp(t, a[:, 0], a[:, 1]))
out.append(np.interp(t, a[:, 0], a[:, 2]))
fk.csv("out/head.csv", "t_s,valve_100,valve_200,valve_400,mid_400", out)
fk.csv("out/grid.csv", "axial_cells,radial_cells,cells,dt_s", [[r[k] for r in R_] for k in ("nx", "nr", "cells", "dt")])
fk.meta(cells=R_[-1]["cells"], mesh_ok=all(r["ok"] for r in R_), joukowsky_rise_m=A * V0 / G, nu=NU, solver_version="OpenFOAM v2512")
