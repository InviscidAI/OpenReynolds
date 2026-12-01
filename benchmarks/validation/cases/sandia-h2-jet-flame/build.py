"""Axisymmetric H2 jet flame, reactingFoam with local time stepping, k-epsilon (C1 = 1.6, the round-jet value), EDC."""
import sys; sys.path.insert(0, "..")
import os, shutil
from pathlib import Path
import numpy as np, foamkit as fk
f = float(sys.argv[1]); NIT = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
TUT = Path(os.environ["FOAM_TUTORIALS"]) / "combustion"
R, RO, RF, LX = 1.875e-3, 2.42e-3, 0.4, 1.1
U, TF, TA = 296.0, 295.0, 294.0
th = np.radians(2.5); c, s = np.cos(th), np.sin(th)
n = lambda v: int(round(v * f))
def ratio(m, first, length):
    lo, hi = 1.0001, 2.0
    for _ in range(80):
        r = (lo + hi) / 2
        lo, hi = (r, hi) if first * (r**m - 1) / (r - 1) < length else (lo, r)
    return r ** (m - 1)
nx, n1, n2, n3 = n(130), n(8), max(2, n(3)), n(56)
gx, g3 = ratio(nx, 7e-4 / f, LX), ratio(n3, 2e-4 / f, RF - RO)
# 0,1 axis; then rings R, RO, RF: front (x=0, x=L) and back
v = [(0, 0, 0), (LX, 0, 0)]
for r in (R, RO, RF):
    v += [(0, r * c, -r * s), (LX, r * c, -r * s), (0, r * c, r * s), (LX, r * c, r * s)]
rg = lambda k: (2 + 4*k, 3 + 4*k, 4 + 4*k, 5 + 4*k)
a, b, d, e = rg(0)
B = [f"hex (0 1 {b} {a} 0 1 {e} {d}) ({nx} {n1} 1) simpleGrading ({gx:.6g} 1 1)"]
fr, bk = [f"(0 1 {b} {a})"], [f"(0 1 {e} {d})"]
inl, out = [f"(0 {a} {d} 0)"], [f"(1 {b} {e} 1)"]
for k, m, g in ((0, n2, 1), (1, n3, g3)):
    p, q = rg(k), rg(k + 1)
    B.append(f"hex ({p[0]} {p[1]} {q[1]} {q[0]} {p[2]} {p[3]} {q[3]} {q[2]}) ({nx} {m} 1) simpleGrading ({gx:.6g} {g:.6g} 1)")
    fr.append(f"({p[0]} {p[1]} {q[1]} {q[0]})"); bk.append(f"({p[2]} {p[3]} {q[3]} {q[2]})")
    inl.append(f"({p[0]} {q[0]} {q[2]} {p[2]})"); out.append(f"({p[1]} {q[1]} {q[3]} {p[3]})")
sd = rg(2)
fk.write("system/blockMeshDict", f"""scale 1; vertices ({' '.join('(%.9g %.9g %.9g)' % t for t in v)}); blocks ({' '.join(B)}); edges ();
boundary ( fuel {{ type patch; faces ({inl[0]}); }} lip {{ type wall; faces ({inl[1]}); }} air {{ type patch; faces ({inl[2]}); }}
 outlet {{ type patch; faces ({' '.join(out)}); }} side {{ type patch; faces (({sd[0]} {sd[1]} {sd[3]} {sd[2]})); }}
 front {{ type wedge; faces ({' '.join(fr)}); }} back {{ type wedge; faces ({' '.join(bk)}); }} axis {{ type empty; faces ((0 1 1 0)); }} ); mergePatchPairs ();""")
fk.control("reactingFoam", NIT, 1, write_every=min(NIT, 1000), extra="" )
fk.sh("blockMesh", "log.blockMesh")
shutil.copytree(TUT / "chemFoam/h2/chemkin", "chemkin", dirs_exist_ok=True)
fk.write("chemkin/transportProperties", '".*" { transport { As 1.512e-06; Ts 120.; } }\n"H2" { transport { As 6.362e-07; Ts 72.; } }\n')
fk.sh("chemkinToFoam chemkin/chem.inp chemkin/therm.dat chemkin/transportProperties constant/reactions constant/thermo", "log.chemkin")
fk.write("constant/thermophysicalProperties", 'thermoType { type hePsiThermo; mixture reactingMixture; transport sutherland; thermo janaf; energy sensibleEnthalpy; equationOfState perfectGas; specie specie; }\ninertSpecie N2; chemistryReader foamChemistryReader; foamChemistryFile "<constant>/reactions"; foamChemistryThermoFile "<constant>/thermo";\n')
fk.write("constant/chemistryProperties", """chemistryType { solver ode; method TDAC; } chemistry on; initialChemicalTimeStep 1e-7; Treact 350; importantSpecies { H2; H2O; O2; }
odeCoeffs { solver seulex; absTol 1e-9; relTol 1e-3; }
reduction { active off; log off; tolerance 1e-4; method none; initialSet { H2; } fuelSpecies { H2 1; } }
tabulation { active on; log off; printProportion off; printNumRetrieve off; tolerance 1e-3; method ISAT; scaleFactor { otherSpecies 1; Temperature 3000; Pressure 1e15; deltaT 1; }
 maxNLeafs 5000; chPMaxLifeTime 1000; maxGrowth 100; checkEntireTreeInterval 500; maxDepthFactor 2; minBalanceThreshold 30; MRURetrieve false; maxMRUSize 0; growPoints true; maxNumNewDim 10; variableTimeStep true; }
""")
fk.write("constant/combustionProperties", "combustionModel EDC; active true; EDCCoeffs { version v2005; }\n")
fk.write("constant/turbulenceProperties", "simulationType RAS; RAS { RASModel kEpsilon; turbulence on; printCoeffs on; kEpsilonCoeffs { C1 1.6; Prt 1; } }\n")
z = "type zeroGradient;"; W = {"front": "type wedge;", "back": "type wedge;", "axis": "type empty;"}
fx = lambda q: f"type fixedValue; value uniform {q};"
io = lambda q: f"type inletOutlet; inletValue uniform {q}; value uniform {q};"
YA = {"O2": 0.2315 * (1 - .0072), "H2O": 0.0072}; YA["N2"] = 1 - sum(YA.values())
sp = ["H2", "H", "O2", "O", "OH", "HO2", "H2O2", "H2O", "AR"]
for q in sp + ["N2"]:
    yf, ya = (1.0 if q == "H2" else 0.0), YA.get(q, 0.0)
    fk.field(f"0/{q}", "[0 0 0 0 0 0 0]", f"uniform {ya}", {"fuel": fx(yf), "air": fx(ya), "lip": z, "outlet": io(ya), "side": "type slip;", **W})
# fully developed pipe flow: 1/7 power law, mean 296 m/s
prof = "Umax*pow(max(1-r/Rp,1e-3),1.0/7.0)"
fk.field("0/U", "[0 1 -1 0 0 0 0]", "uniform (1 0 0)", {"fuel": f"""type codedFixedValue; value uniform ({U} 0 0); name pipe; code #{{ const vectorField& C = patch().Cf(); vectorField& u = *this; const scalar Rp = {R};
 scalarField w(C.size()); forAll(C, i) {{ const scalar r = Foam::sqrt(sqr(C[i].y()) + sqr(C[i].z())); w[i] = pow(max(1 - r/Rp, 1e-3), 1.0/7.0); }}
 const scalarField& A = patch().magSf(); const scalar m = gSum(w*A)/gSum(A); forAll(C, i) {{ u[i] = vector({U}*w[i]/m, 0, 0); }} #}};""",
    "air": fx("(1 0 0)"), "lip": "type noSlip;", "outlet": "type pressureInletOutletVelocity; value uniform (1 0 0);", "side": "type slip;", **W}, vector=True)
fk.field("0/p", "[1 -1 -2 0 0 0 0]", "uniform 101325", {"fuel": z, "air": z, "lip": z, "outlet": fx(101325), "side": "type slip;", **W})
fk.field("0/T", "[0 0 0 1 0 0 0]", f"uniform {TA}", {"fuel": fx(TF), "air": fx(TA), "lip": z, "outlet": io(TA), "side": "type slip;", **W})
k0 = 1.5 * (0.05 * U) ** 2; e0 = 0.09 ** .75 * k0 ** 1.5 / (0.07 * 2 * R)
ka = 1.5 * (0.02) ** 2; ea = 0.09 ** .75 * ka ** 1.5 / 0.005
fk.field("0/k", "[0 2 -2 0 0 0 0]", "uniform 0.1", {"fuel": fx(k0), "air": fx(ka), "lip": "type kqRWallFunction; value uniform 1;", "outlet": io(ka), "side": "type slip;", **W})
fk.field("0/epsilon", "[0 2 -3 0 0 0 0]", "uniform 1", {"fuel": fx(e0), "air": fx(ea), "lip": "type epsilonWallFunction; value uniform 1;", "outlet": io(ea), "side": "type slip;", **W})
cal = "type calculated; value uniform 0;"
fk.field("0/nut", "[0 2 -1 0 0 0 0]", "uniform 0", {'"(fuel|air|outlet)"': cal, "lip": "type nutkWallFunction; value uniform 0;", "side": "type slip;", **W})
fk.field("0/alphat", "[1 -1 -1 0 0 0 0]", "uniform 0", {'"(fuel|air|outlet)"': cal, "lip": "type compressible::alphatWallFunction; Prt 1; value uniform 0;", "side": "type slip;", **W})
fk.write("system/fvSchemes", """ddtSchemes { default localEuler; } gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) Gauss limitedLinearV 1; div(phi,Yi) Gauss limitedLinear01 1; div(phi,h) Gauss limitedLinear 1; div(phi,K) Gauss limitedLinear 1; div(phid,p) Gauss limitedLinear 1;
 div(phi,epsilon) Gauss limitedLinear 1; div(phi,Yi_h) Gauss limitedLinear01 1; div(phi,k) Gauss limitedLinear 1; div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; } interpolationSchemes { default linear; } snGradSchemes { default corrected; }""")
fk.write("system/fvSolution", """solvers { "rho.*" { solver diagonal; } p { solver PCG; preconditioner DIC; tolerance 1e-6; relTol 0.01; } pFinal { $p; relTol 0; }
 "(U|h|k|epsilon)" { solver PBiCGStab; preconditioner DILU; tolerance 1e-8; relTol 0.1; } "(U|h|k|epsilon)Final" { $U; } Yi { solver PBiCGStab; preconditioner DILU; tolerance 1e-9; relTol 0.1; } }
PIMPLE { momentumPredictor yes; nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 0; maxDeltaT 5e-4; maxCo 0.2; alphaTemp 0.1; rDeltaTSmoothingCoeff 0.05; rDeltaTDampingCoeff 1; }
relaxationFactors { equations { ".*" 1; } }""")
fk.write("system/setFieldsDict", f"defaultFieldValues (); regions ( boxToCell {{ box (0.002 0 -1) (0.2 0.012 1); fieldValues ( volScalarFieldValue T 2200 ); }} );")
if len(sys.argv) > 3:
    fk.sh(f"mapFields {sys.argv[3]} -consistent -sourceTime latestTime", "log.mapFields")
else:
    fk.sh("setFields", "log.setFields")
nc = fk.cells()
fk.control("reactingFoam", NIT, 1, write_every=min(NIT, 1000), functions="""pr { type probes; libs (sampling); fields (T U); writeControl timeStep; writeInterval 50; probeLocations ((0.16875 2e-4 0) (0.3375 2e-4 0) (0.50625 2e-4 0)); }""")
if fk.CORES > 1:                           # slices along the jet: each rank gets its share of hot cells
    fk.write("system/decomposeParDict", f"numberOfSubdomains {fk.CORES}; method simple; simpleCoeffs {{ n ({fk.CORES} 1 1); delta 0.001; }}")
    fk.sh("decomposePar -force", "log.decomposePar")
    fk.sh(f"mpirun --allow-run-as-root --oversubscribe --bind-to none -np {fk.CORES} reactingFoam -parallel", "log.reactingFoam")
    fk.sh("reconstructPar -latestTime", "log.reconstructPar")
else:
    fk.solve("reactingFoam", parallel=False)
F = ["T", "H2", "O2", "H2O", "OH", "H", "O", "HO2", "H2O2", "U"]
L = fk.sample_lines("prof", {"axial": ((0.001, 1e-5, 0), (1.0, 1e-5, 0)), "x14": ((.16875, 0, 0), (.16875, .12, 0)), "x12": ((.3375, 0, 0), (.3375, .12, 0)), "x34": ((.50625, 0, 0), (.50625, .16, 0))}, F, n=600, axis="distance")
# raw column order is whatever the file's header says
from glob import glob
def columns(q):
    g = sorted(glob(f"postProcessing/prof/*/{q}_*.xy"), key=lambda p: ("U" in Path(p).stem.split(q)[-1]))
    return g
WM = {"H2": 2.016, "O2": 31.998, "H2O": 18.015, "OH": 17.007, "H": 1.008, "O": 15.999, "HO2": 33.006, "H2O2": 34.014}
NH = {"H2": 2, "H2O": 2, "OH": 1, "H": 1, "HO2": 1, "H2O2": 2}; NO = {"O2": 2, "H2O": 1, "OH": 1, "O": 1, "HO2": 2, "H2O2": 2}
for q in L:
    d = {}; x = None
    for p in glob(f"postProcessing/prof/*/{q}_*.xy"):
        h = Path(p).stem[len(q) + 1:].split("_"); a = np.loadtxt(p); x = a[:, 0]
        for i, nme in enumerate(h):
            d[nme] = a[:, 1 + i]
    zh = sum(d[k] * NH[k] * 1.008 / WM[k] for k in NH); zo = sum(d[k] * NO[k] * 15.999 / WM[k] for k in NO)
    beta = lambda H, O: H / (2 * 1.008) - O / 15.999                 # Bilger, hydrogen and oxygen only
    b1 = beta(1.0, 0.0); b2 = beta(YA["H2O"] * 2.016 / 18.015, YA["O2"] + YA["H2O"] * 15.999 / 18.015)
    Z = (beta(zh, zo) - b2) / (b1 - b2)
    fk.csv(f"out/{q}.csv", "s_mm,Z,T,YO2,YH2,YH2O,Ux", [x * 1e3 + (1 if q == "axial" else 0), Z, d["T"], d["O2"], d["H2"], d["H2O"], d["U"]])
t = np.array([[float(q) for q in l.split()] for l in next(Path("postProcessing/pr").rglob("T")).read_text().splitlines() if not l.startswith("#")])
t = t[-20:]                                # the last 1000 iterations
fk.meta(probe_T=t[:, 1:].mean(0).tolist(), probe_T_drift=np.ptp(t[:, 1:], axis=0).tolist(), cells=int(nc), residuals=fk.final_residuals("log.reactingFoam"), iterations=NIT, mesh_ok=fk.mesh_ok(), solver_version="OpenFOAM v2512")
