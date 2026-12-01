from hk import fk, np, pool, ratio, resid, mesh_note, wall
from pathlib import Path
# Tsuji and Nagano's plate, 4 m high, in still air: ambient 16.5 C (the four profile runs: 16.4 to 16.9), plate 60.1 C and, for
# the second heat-transfer series, 100 C over 20 C (80 C difference). Solved turbulent from the leading edge.
XO, YT, L, K = 1.0, 4.0, 4.0, 273.15      # the section starts at the leading edge over a slip floor and ends with the plate
SET = {"60": (16.5, 60.1), "100": (20.0, 100.0)}
ST = (1.438, 1.918, 2.535, 3.244)

def mu(T): return 1.4584e-6 * T ** 1.5 / (T + 110.4)

def run(key, f, end=40.0, kamb=1e-5):
    ta, tw = (K + a for a in SET[key])
    n = lambda v: int(round(v * f))
    nx, n1 = n(110), 2 * n(90)
    gx, ga = ratio(nx, 2e-4 / f, XO), ratio(n1, 4e-3 / f, L)
    v = [(x, y) for y in (0, L) for x in (0, XO)]
    q = lambda a, b: f"({a} {b} {b+4} {a+4})"
    fk.write("system/blockMeshDict", f"""scale 1; vertices ({' '.join(f'({x} {y} {z})' for z in (0, .01) for x, y in v)});
blocks ( hex (0 1 3 2 4 5 7 6) ({nx} {n1} 1) simpleGrading ({gx:.6g} {ga:.6g} 1) ); edges (); boundary (
 plate {{ type wall; faces ({q(0,2)}); }} floor {{ type symmetryPlane; faces ({q(0,1)}); }}
 side {{ type patch; faces ({q(1,3)}); }} top {{ type patch; faces ({q(2,3)}); }}
 sides {{ type empty; faces ((0 1 3 2) (4 5 7 6)); }} ); mergePatchPairs ();""")
    c = {"floor": "type symmetryPlane;", "sides": "type empty;"}
    io = lambda a: f"type inletOutlet; inletValue uniform {a:.6g}; value uniform {a:.6g};"
    tf = (ta + tw) / 2; nu = mu(tf) / (101325 / 287.1 / tf)      # film viscosity, as the data are reduced
    beta = 1 / ta
    fk.field("0/U", "[0 1 -1 0 0 0 0]", "uniform (0 0 0)", {"plate": "type noSlip;", "side": "type pressureInletOutletVelocity; value uniform (0 0 0);", "top": "type inletOutlet; inletValue uniform (0 0 0); value uniform (0 0 0);", **c}, vector=True)
    fk.field("0/p_rgh", "[0 2 -2 0 0 0 0]", "uniform 0", {"plate": "type fixedFluxPressure; rho rhok; value uniform 0;", "side": "type totalPressure; rho none; psi none; gamma 1; p0 uniform 0; value uniform 0;", "top": "type fixedValue; value uniform 0;", **c})
    fk.field("0/T", "[0 0 0 1 0 0 0]", f"uniform {ta:.6g}", {"plate": f"type fixedValue; value uniform {tw:.6g};", '"(side|top)"': io(ta), **c})
    fk.field("0/k", "[0 2 -2 0 0 0 0]", "uniform 1e-2", {"plate": "type fixedValue; value uniform 1e-12;", '"(side|top)"': io(kamb), **c})
    fk.field("0/omega", "[0 0 -1 0 0 0 0]", "uniform 2", {"plate": "type omegaWallFunction; value uniform 100;", '"(side|top)"': io(kamb / nu), **c})
    fk.field("0/nut", "[0 2 -1 0 0 0 0]", "uniform 0", {"plate": "type nutLowReWallFunction; value uniform 0;", '"(side|top)"': "type calculated; value uniform 0;", **c})
    fk.field("0/alphat", "[0 2 -1 0 0 0 0]", "uniform 0", {'"(plate|side|top)"': "type calculated; value uniform 0;", **c})
    fk.write("constant/transportProperties", f"transportModel Newtonian; nu {nu:.6g}; beta {beta:.6g}; TRef {ta:.6g}; Pr 0.71; Prt 0.85;" + chr(10))
    fk.write("constant/g", "dimensions [0 1 -2 0 0 0 0]; value (0 -9.81 0);" + chr(10), "uniformDimensionedVectorField")
    fk.write("constant/hRef", f"dimensions [0 1 0 0 0 0 0]; value {YT};" + chr(10), "uniformDimensionedScalarField")
    fk.turbulence("kOmegaSST")
    fk.write("system/fvSchemes", """ddtSchemes { default Euler; } gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) Gauss limitedLinearV 1; div(phi,T) Gauss limitedLinear 1; div(phi,k) Gauss limitedLinear 1; div(phi,omega) Gauss limitedLinear 1; div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; } interpolationSchemes { default linear; } snGradSchemes { default corrected; } wallDist { method meshWave; }
""")
    fk.write("system/fvSolution", """solvers { p_rgh { solver PCG; preconditioner { preconditioner GAMG; smoother DICGaussSeidel; nVcycles 1; tolerance 1e-9; relTol 0.1; } tolerance 1e-8; relTol 0.02; } p_rghFinal { $p_rgh; relTol 0.002; }
 "(U|T|k|omega).*" { solver PBiCGStab; preconditioner DILU; tolerance 1e-9; relTol 0; } }
PIMPLE { momentumPredictor yes; nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 0; }
relaxationFactors { equations { ".*" 1; } }
""")
    fk.control("buoyantBoussinesqPimpleFoam", end, 1e-3, write_every=end / 4, write_control="adjustableRunTime", extra="adjustTimeStep yes; maxCo 1.5; maxDeltaT 0.04;",
               functions="pr { type probes; libs (sampling); fields (U T); probeLocations ((0.02 2.535 0.005) (0.02 1.0 0.005)); writeControl timeStep; writeInterval 20; } " + f"fa {{ type fieldAverage; libs (fieldFunctionObjects); timeStart {end / 2}; writeControl writeTime; fields ( T {{ mean on; prime2Mean off; base time; }} U {{ mean on; prime2Mean off; base time; }} ); }}")
    fk.sh("blockMesh", "log.blockMesh")
    nc, ok = fk.cells(), fk.mesh_ok() or mesh_note()
    fk.sh("buoyantBoussinesqPimpleFoam", "log.b")
    pr = {}
    for X in ST:
        Ln = {"l": ((1e-6, X, .005), (.3, X, .005))}
        t = fk.sample_lines(f"t{int(X*1000)}", Ln, ["TMean"], n=2500, axis="x")["l"]; u = fk.sample_lines(f"u{int(X*1000)}", Ln, ["UMean"], n=2500, axis="x")["l"]
        pr[X] = np.c_[t[:, 0] * 1000, u[:, 2], (t[:, 1] - ta) / (tw - ta)]
    x, gT = wall("plate", "TMean")
    o = np.argsort(x[:, 1]); X = x[o, 1]; g = np.abs(gT[o, 0])
    Gr = 9.81 * (tw - ta) / ta * X ** 3 / nu ** 2
    Nu = g * X / (tw - ta)
    _, gU = wall("plate", "UMean"); dUdx = np.abs(gU[o, 1])      # d(Uy)/dx of the mean at the wall
    Ub = (9.81 * (tw - ta) / ta * nu) ** (1 / 3)
    tau = nu * dUdx / Ub ** 2
    h = np.array([[float(q) for q in l.replace("(", " ").replace(")", " ").split()] for l in open("postProcessing/pr/0/U") if l[0] != "#"])
    late, prev = h[h[:, 0] > .75 * end], h[(h[:, 0] > .5 * end) & (h[:, 0] < .75 * end)]
    return nc, ok, resid("log.b"), pr, np.c_[X, Gr, Gr * 0.71, Nu, tau], float(late[:, 2].mean() / prev[:, 2].mean() - 1), float(late[:, 2].std() / late[:, 2].mean())

if __name__ == "__main__":
    O = pool(run, {**{f"60_g{i}": ("60", f) for i, f in ((1, .6), (2, 1.), (3, 1.5))}, "100_g3": ("100", 1.5), "60_k1e-4": ("60", 1., 40., 1e-4)})
    for k, r in O.items():
        fk.csv(f"out/nu_{k}.csv", "x_m,Gr,GrPr,Nu,tau", r[4].T)
    for X, a in O["60_g3"][3].items():
        fk.csv(f"out/prof_{int(X*1000)}.csv", "y_mm,U,theta", a[::2].T)
    fk.csv("out/grid.csv", "cells,Nu_2535,Umax_2535", list(zip(*[(O[f"60_g{i}"][0], np.interp(2.535, O[f"60_g{i}"][4][:, 0], O[f"60_g{i}"][4][:, 3]), O[f"60_g{i}"][3][2.535][:, 1].max()) for i in (1, 2, 3)])))
    r = O["60_g3"]
    fk.meta(cells=int(r[0]), check_mesh=r[1], residuals=r[2], probe_drift={k: o[5] for k, o in O.items()}, probe_rms={k: o[6] for k, o in O.items()}, solver_version="OpenFOAM v2512")
