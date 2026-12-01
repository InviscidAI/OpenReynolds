"""Steckler's fire room, half of it (symmetric about the door's middle): unsteady buoyantPimpleFoam (URANS) from rest, 150 s, averaged over the last 60 s, with a volumetric
heat source over the burner up to the flame height, adiabatic walls."""
import sys; sys.path.insert(0, "..")
from pathlib import Path
import numpy as np, foamkit as fk
dx, CF = float(sys.argv[1]), float(sys.argv[2]); TEND = float(sys.argv[3]) if len(sys.argv) > 3 else 150.0
TA, Q = 301.55, 62.9e3                                  # outdoors 27.2 to 29.6 C; methane 62.9 kW
HF = 0.235 * 62.9 ** 0.4 - 1.02 * 0.30                  # Heskestad flame height, 0.30 m burner
X, Y, Z = [0, 1.0, 1.8, 2.8, 2.9, 5.2], [0, .37, 1.4, 2.4], [0, 1.83, 2.18, 3.4]
v = lambda i, j, k: i + 6 * (j + 4 * k)
N = lambda L, m: max(m, int(round(L / dx)))
# half the cell size across the fire and its plume
nx, ny, nz = [N(1.0, 4), 2 * N(0.8, 4), N(1.0, 4), N(.1, 2), N(2.3 / 1.4, 8)], [2 * N(.37, 2), N(1.03, 6), N(1.0 / 1.6, 4)], [N(1.83, 10), N(.35, 3), N(1.22 / 1.6, 5)]
gx, gy, gz = [1, 1, 1, 1, 2.2], [1, 1, 2.5], [1, 1, 2.5]
inside = lambda i, j, k: (i < 3 and j < 2 and k < 2) or (i == 3 and j == 0 and k == 0) or i == 4
B, F = [], {"walls": [], "ground": [], "open": [], "sym": []}
for i in range(5):
    for j in range(3):
        for k in range(3):
            if not inside(i, j, k):
                continue
            a = [v(i, j, k), v(i+1, j, k), v(i+1, j+1, k), v(i, j+1, k), v(i, j, k+1), v(i+1, j, k+1), v(i+1, j+1, k+1), v(i, j+1, k+1)]
            B.append(f"hex ({' '.join(map(str, a))}) ({nx[i]} {ny[j]} {nz[k]}) simpleGrading ({gx[i]} {gy[j]} {gz[k]})")
            for (di, dj, dk), q in {(-1, 0, 0): (0, 4, 7, 3), (1, 0, 0): (1, 2, 6, 5), (0, -1, 0): (0, 1, 5, 4), (0, 1, 0): (3, 7, 6, 2), (0, 0, -1): (0, 3, 2, 1), (0, 0, 1): (4, 5, 6, 7)}.items():
                n = (i + di, j + dj, k + dk)
                if 0 <= n[0] < 5 and 0 <= n[1] < 3 and 0 <= n[2] < 3 and inside(*n):
                    continue
                f = "(" + " ".join(str(a[t]) for t in q) + ")"
                if n[1] < 0: F["sym"].append(f)
                elif n[2] < 0: F["ground"].append(f)
                elif i == 4 and (n[0] > 4 or n[1] > 2 or n[2] > 2): F["open"].append(f)
                else: F["walls"].append(f)
kind = {"walls": "wall", "ground": "wall", "open": "patch", "sym": "symmetryPlane"}
fk.write("system/blockMeshDict", "scale 1; vertices (" + " ".join(f"({x} {y} {z})" for z in Z for y in Y for x in X) + f"); blocks ({chr(10).join(B)}); edges (); boundary (" +
         " ".join(f"{k} {{ type {kind[k]}; faces ({' '.join(q)}); }}" for k, q in F.items()) + "); mergePatchPairs ();")
fk.control("buoyantPimpleFoam", TEND, 0.002, write_every=TEND, extra="adjustTimeStep yes; maxCo 1.5; maxDeltaT 0.05;", functions=f"""av {{ type fieldAverage; libs (fieldFunctionObjects); writeControl writeTime; timeStart {TEND * 0.6}; fields (U {{ mean on; prime2Mean off; base time; }} T {{ mean on; prime2Mean off; base time; }}); }}
 pr {{ type probes; libs (sampling); fields (T U); writeControl adjustableRunTime; writeInterval 0.5; probeLocations ((2.85 0.02 1.767) (2.85 0.02 0.5) (2.495 1.095 1.767)); }}""")
fk.write("system/fvSchemes", """ddtSchemes { default Euler; } gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) Gauss linearUpwindV grad(U); div(phi,h) Gauss limitedLinear 1; div(phi,K) Gauss linear; div(phi,k) Gauss limitedLinear 1; div(phi,epsilon) Gauss limitedLinear 1; div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; } interpolationSchemes { default linear; } snGradSchemes { default corrected; } wallDist { method meshWave; }""")
fk.write("system/fvSolution", """solvers { "rho.*" { solver diagonal; } "p_rgh.*" { solver GAMG; smoother GaussSeidel; tolerance 1e-7; relTol 0.01; } "(U|h|k|epsilon).*" { solver PBiCGStab; preconditioner DILU; tolerance 1e-9; relTol 0.01; } }
PIMPLE { momentumPredictor yes; nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 0; }
relaxationFactors { equations { ".*" 1; } }""")
fk.sh("blockMesh", "log.blockMesh"); nc = fk.cells()
fk.write("system/topoSetDict", f"""actions ( {{ name fire; type cellSet; action new; source cylinderToCell; p1 (1.4 0 0); p2 (1.4 0 {HF}); radius 0.15; }} {{ name fire; type cellZoneSet; action new; source setToCellZone; set fire; }} );""")
fk.sh("topoSet", "log.topoSet")
fk.write("constant/fvOptions", f"""fire {{ type scalarSemiImplicitSource; active yes; selectionMode cellZone; cellZone fire; volumeMode absolute; sources {{ h ({CF * Q / 2} 0); }} }}
lim {{ type limitTemperature; active yes; selectionMode all; min 295; max 2500; }}""")
z = "type zeroGradient;"; S = {"sym": "type symmetryPlane;"}
io = lambda q: f"type inletOutlet; inletValue uniform {q}; value uniform {q};"
WL = '"(walls|ground)"'
fk.field("0/U", "[0 1 -1 0 0 0 0]", "uniform (0 0 0)", {WL: "type noSlip;", "open": "type pressureInletOutletVelocity; value uniform (0 0 0);", **S}, vector=True)
fk.field("0/p_rgh", "[1 -1 -2 0 0 0 0]", "uniform 101325", {WL: "type fixedFluxPressure; gradient uniform 0; value uniform 101325;", "open": "type totalPressure; p0 uniform 101325; rho rho; value uniform 101325;", **S})
fk.field("0/p", "[1 -1 -2 0 0 0 0]", "uniform 101325", {WL: "type calculated; value uniform 101325;", "open": "type calculated; value uniform 101325;", **S})
fk.field("0/T", "[0 0 0 1 0 0 0]", f"uniform {TA}", {WL: z, "open": io(TA), **S})
fk.field("0/k", "[0 2 -2 0 0 0 0]", "uniform 0.01", {WL: "type kqRWallFunction; value uniform 0.01;", "open": io(1e-4), **S})
fk.field("0/epsilon", "[0 2 -3 0 0 0 0]", "uniform 0.005", {WL: "type epsilonWallFunction; value uniform 0.005;", "open": io(1e-5), **S})
fk.field("0/nut", "[0 2 -1 0 0 0 0]", "uniform 0", {WL: "type nutkWallFunction; value uniform 0;", "open": "type calculated; value uniform 0;", **S})
fk.field("0/alphat", "[1 -1 -1 0 0 0 0]", "uniform 0", {WL: "type compressible::alphatWallFunction; value uniform 0;", "open": "type calculated; value uniform 0;", **S})
fk.write("constant/g", "dimensions [0 1 -2 0 0 0 0]; value (0 0 -9.81);", "uniformDimensionedVectorField")
fk.write("constant/thermophysicalProperties", """thermoType { type heRhoThermo; mixture pureMixture; transport sutherland; thermo hConst; equationOfState perfectGas; specie specie; energy sensibleEnthalpy; }
mixture { specie { molWeight 28.96; } thermodynamics { Cp 1010; Hf 0; } transport { As 1.4584e-6; Ts 110.4; } }""")
fk.write("constant/turbulenceProperties", "simulationType RAS; RAS { RASModel buoyantKEpsilon; turbulence on; printCoeffs on; buoyantKEpsilonCoeffs { Prt 0.85; } }\n")
fk.solve("buoyantPimpleFoam")
fk.sh("rm -rf processor*")
ys = (np.arange(8) + 0.5) * 0.37 / 8
L = fk.sample_lines("prof", {"door": ((2.85, 1e-3, 1e-3), (2.85, 1e-3, 1.829)), "room": ((2.495, 1.095, 1e-3), (2.495, 1.095, 2.179))}, ["TMean", "UMean"], n=400, axis="z")
# cell values, not interpolated towards the walls, so that the integrals are the finite-volume ones
L.update(fk.sample_lines("flux", {f"d{i}": ((2.8501, y, 1e-4), (2.8501, y, 1.8299)) for i, y in enumerate(ys)}, ["TMean", "UMean"], n=1000, axis="z", interp="cell"))
a = L["door"]; fk.csv("out/door.csv", "z_m,T_C,v_ms", [a[:, 0], a[:, 1] - 273.15, a[:, 2]])
b = L["room"]; fk.csv("out/room.csv", "z_m,T_C", [b[:, 0], b[:, 1] - 273.15])
T = np.array([L[f"d{i}"][:, 1] for i in range(8)]); U = np.array([L[f"d{i}"][:, 2] for i in range(8)]); zz = L["d0"][:, 0]
m = 352.8 / T * U
tz = lambda f: float(np.sum(.5 * (f[1:] + f[:-1]) * np.diff(zz)))
out, inn = 0.74 * tz(np.maximum(m, 0).mean(0)), -0.74 * tz(np.minimum(m, 0).mean(0))
um = U.mean(0); j = np.where((um[:-1] < 0) & (um[1:] >= 0))[0][-1]; zn = zz[j] - um[j] * (zz[j+1] - zz[j]) / (um[j+1] - um[j])
heat = 0.74 * tz((m * 1010 * (T - TA)).mean(0)) / 1e3
Path("out").mkdir(exist_ok=True)
Path("out/row.csv").write_text(f"{dx},{CF},{nc},{out:.5g},{inn:.5g},{zn:.5g},{np.interp(1.767, a[:, 0], a[:, 1]) - 273.15:.5g},{heat:.5g}\n")
print(dx, CF, nc, out, inn, zn, heat)
p = np.array([[float(q) for q in l.split()] for l in next(Path("postProcessing/pr").rglob("T")).read_text().splitlines() if not l.startswith("#")])
fk.meta(cells=int(nc), mesh_ok=fk.mesh_ok(), residuals=fk.final_residuals("log.buoyantPimpleFoam"), probe_T_mean_last_30s=p[4*len(p)//5:, 1:].mean(0).tolist(), probe_T_mean_90_to_120s=p[3*len(p)//5:4*len(p)//5, 1:].mean(0).tolist(), probe_T_std=p[2*len(p)//3:, 1:].std(0).tolist(), solver_version="OpenFOAM v2512")
