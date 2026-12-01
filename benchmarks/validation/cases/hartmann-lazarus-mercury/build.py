"""Pipe cross-section, uniform transverse field, insulating wall, mhdFoam. Lengths in radii, nu = rho = 1.
Fully developed flow depends on the Hartmann number alone, so the magnetic Prandtl number is set to one,
and the pressure gradient is small enough for inertia and the induced field's own pressure to vanish."""
import sys; sys.path.insert(0, "..")
import numpy as np, foamkit as fk
n, H = int(sys.argv[1]), float(sys.argv[2])
HA = 0.0250 * 0.0345 * H * 1000          # the paper's z0 = 0.0250 r H for mercury at 20 C (r in cm, H in gauss)
G, L = 8e-4, 0.2
c, s = 0.5, np.sqrt(0.5)
pts = [(-c * s, -c * s), (c * s, -c * s), (c * s, c * s), (-c * s, c * s), (-s, -s), (s, -s), (s, s), (-s, s)]
V = " ".join(f"({x:.12g} {y:.12g} {z})" for z in (0, L) for x, y in pts)
hx = lambda a, b, d, e: f"hex ({a} {b} {d} {e} {a+8} {b+8} {d+8} {e+8})"
B = [f"{hx(0,1,2,3)} ({n} {n} 2) simpleGrading (1 1 1)"]
for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
    B.append(f"{hx(a+4, b+4, b, a)} ({n} {n} 2) simpleGrading (1 4 1)")
E = []
for z in (0, 8):
    zz = 0 if z == 0 else L
    for (a, b), (px, py) in (((4, 5), (0, -1)), ((5, 6), (1, 0)), ((6, 7), (0, 1)), ((7, 4), (-1, 0))):
        E.append(f"arc {a+z} {b+z} ({px} {py} {zz})")
        E.append(f"arc {a-4+z} {b-4+z} ({px*0.42} {py*0.42} {zz})")
w = " ".join(f"({a} {b} {b+8} {a+8})" for a, b in ((4, 5), (5, 6), (6, 7), (7, 4)))
end = lambda z: " ".join(f"({a+z} {b+z} {d+z} {e+z})" for a, b, d, e in ((0, 1, 2, 3), (4, 5, 1, 0), (5, 6, 2, 1), (6, 7, 3, 2), (7, 4, 0, 3)))
fk.write("system/blockMeshDict", f"scale 1; vertices ({V}); blocks ({' '.join(B)}); edges ({' '.join(E)});\nboundary ( wall {{ type wall; faces ({w}); }} inlet {{ type patch; faces ({end(0)}); }} outlet {{ type patch; faces ({end(8)}); }} ); mergePatchPairs ();")
z = "type zeroGradient;"; fx = lambda v: f"type fixedValue; value uniform {v};"
b0 = f"(0 {HA:.10g} 0)"
fk.field("0/U", "[0 1 -1 0 0 0 0]", "uniform (0 0 0)", {"wall": "type noSlip;", "inlet": z, "outlet": z}, vector=True)
fk.field("0/p", "[0 2 -2 0 0 0 0]", "uniform 0", {"wall": z, "inlet": fx(G * L), "outlet": fx(0)})
fk.field("0/B", "[1 0 -2 0 0 -1 0]", f"uniform {b0}", {"wall": fx(b0), "inlet": z, "outlet": z}, vector=True)
fk.field("0/pB", "[1 1 -3 0 0 -1 0]", "uniform 0", {"wall": z, "inlet": fx(0), "outlet": fx(0)})
fk.write("constant/transportProperties", "rho 1; nu 1; mu 1; sigma 1;")
fk.write("system/fvSchemes", "ddtSchemes { default Euler; } gradSchemes { default Gauss linear; } divSchemes { default none; div(phi,U) Gauss linear; div(phiB,U) Gauss linear; div(phi,B) Gauss linear; div(phiB,((2*DBU)*B)) Gauss linear; } laplacianSchemes { default Gauss linear corrected; } interpolationSchemes { default linear; } snGradSchemes { default corrected; }")
fk.write("system/fvSolution", 'solvers { "(p|pB).*" { solver PCG; preconditioner DIC; tolerance 1e-14; relTol 1e-3; } "(U|B).*" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-15; relTol 1e-4; } } PISO { nCorrectors 2; nNonOrthogonalCorrectors 1; pRefCell 0; pRefValue 0; } BPISO { nCorrectors 2; }')
dt = 0.012 / n
end = 2.4
fk.control("mhdFoam", end, dt, write_every=end, write_control="runTime",
           functions="um { type volFieldValue; libs (fieldFunctionObjects); fields (U); operation volAverage; regionType all; writeFields false; writeControl timeStep; writeInterval 20; }")
fk.sh("blockMesh", "log.blockMesh"); nc = fk.cells()
fk.solve("mhdFoam", parallel=False)
from pathlib import Path
import re
rows = [[float(v) for v in re.findall(r"[-+\d.eE]+", l)] for l in next(Path("postProcessing/um").rglob("volFieldValue*.dat")).read_text().splitlines() if not l.startswith("#")]
a = np.array(rows); um = a[-1, 3]
Path("out").mkdir(exist_ok=True)
Path("out/row.csv").write_text(f"{2*n},{nc//2},{H:g},{HA:.6g},{G / 8 / um:.7g},{abs(um / a[-40, 3] - 1):.2e}\n")
fk.meta(cells=int(nc // 2), mesh_ok=fk.mesh_ok(), residuals=fk.final_residuals("log.mhdFoam"), solver_version="OpenFOAM v2512")
