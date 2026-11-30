from hk import fk, np, pool, ratio, resid, mesh_note
# NACA TN 1451: steam-jacketed tube, bore 1.785 in, 32 in heated, 20 in unheated calming tube with a sharp edge open to the room.
D = 1.785 * 0.0254; R = D / 2; LC, LH = 20 * 0.0254, 32 * 0.0254
P = 5 * D                           # plenum: 5 D long, 5 D radius, flush sharp edge
TIN, TW = 300.0, 373.15             # room air (the report's mu = W, D, Re give 300 K); saturated steam at 1 atm
LB = 0.45359237 / 3600
TH = np.radians(2.5)

def run(f, W):
    n = lambda v: int(round(v * f))
    nr, nc, nh, npx, npr = n(60), n(140), n(160), n(60), n(50)
    yw = 2.2e-5 / f
    gr = ratio(nr, yw, R)                                           # wall-first
    gc1, gc2 = ratio(nc // 2, R / 40 / f, LC / 2), ratio(nc // 2, R / 12 / f, LC / 2)
    nc = 2 * (nc // 2)
    gh, gp, gpr = ratio(nh, R / 12 / f, LH), ratio(npx, R / 40 / f, P), ratio(npr, yw, P - R)
    xs = [-LC - P, -LC, 0, LH]
    ct, st = np.cos(TH), np.sin(TH)
    # 0-3 axis; 4-7 r=R front, 8-11 r=R back; 12,13 r=P front; 14,15 back
    v = [(x, 0, 0) for x in xs] + [(x, R * ct, -R * st) for x in xs] + [(x, R * ct, R * st) for x in xs] + [(x, P * ct, s * P * st) for s in (-1, 1) for x in xs[:2]]
    vs = " ".join("(%.9g %.9g %.9g)" % p for p in v)
    ax = lambda a: f"hex ({a} {a+1} {a+5} {a+4} {a} {a+1} {a+9} {a+8})"
    # calming tube: fine at the lip, growing, then refined again at the start of heating
    up = f"((0.5 0.5 {gc1:.6g}) (0.5 0.5 {1/gc2:.6g}))"
    fk.write("system/blockMeshDict", f"""scale 1; vertices ({vs});
blocks ( {ax(0)} ({npx} {nr} 1) simpleGrading ({1/gp:.6g} {1/gr:.6g} 1)
 {ax(1)} ({nc} {nr} 1) simpleGrading ({up} {1/gr:.6g} 1)
 {ax(2)} ({nh} {nr} 1) simpleGrading ({gh:.6g} {1/gr:.6g} 1)
 hex (4 5 13 12 8 9 15 14) ({npx} {npr} 1) simpleGrading ({1/gp:.6g} {gpr:.6g} 1) );
edges (); boundary (
 inlet {{ type patch; faces ((0 4 8 0) (4 12 14 8)); }}
 outlet {{ type patch; faces ((3 7 11 3)); }}
 side {{ type patch; faces ((12 13 15 14)); }}
 lip {{ type wall; faces ((5 13 15 9)); }}
 calm {{ type wall; faces ((5 6 10 9)); }}
 hot {{ type wall; faces ((6 7 11 10)); }}
 front {{ type wedge; faces ((0 1 5 4) (1 2 6 5) (2 3 7 6) (4 5 13 12)); }}
 back {{ type wedge; faces ((0 1 9 8) (1 2 10 9) (2 3 11 10) (8 9 15 14)); }}
 axis {{ type empty; faces ((0 1 1 0) (1 2 2 1) (2 3 3 2)); }} ); mergePatchPairs ();""")
    fk.control("rhoSimpleFoam", 3500)
    fk.sh("blockMesh", "log.blockMesh")
    mdot = W * LB * 2 * TH / (2 * np.pi) * np.sin(2 * TH) / (2 * TH)    # through the flat-sided wedge
    area = 0.5 * P * P * np.sin(2 * TH)
    uin = W * LB / (np.pi * R * R) * (R / P) ** 2 / 1.177
    k = 1.5 * (0.02 * uin) ** 2; om = np.sqrt(k) / (0.09 ** .25 * 0.07 * P)
    z, w = "type zeroGradient;", "type wedge;"
    c = {"front": w, "back": w, "axis": "type empty;"}
    fx = lambda q: f"type fixedValue; value uniform {q};"
    WA = '"(lip|calm|hot)"'
    fl = lambda q: f"type inletOutlet; inletValue uniform {q}; value uniform {q};"
    fk.field("0/U", "[0 1 -1 0 0 0 0]", f"uniform ({uin:g} 0 0)", {"inlet": f"type flowRateInletVelocity; massFlowRate constant {mdot:.8g}; rhoInlet 1.177; value uniform ({uin:g} 0 0);", "outlet": z, "side": "type slip;", WA: "type noSlip;", **c}, vector=True)
    fk.field("0/p", "[1 -1 -2 0 0 0 0]", "uniform 101325", {"inlet": z, "outlet": fx(101325), "side": z, WA: z, **c})
    fk.field("0/T", "[0 0 0 1 0 0 0]", f"uniform {TIN}", {"inlet": fx(TIN), "outlet": z, "side": z, "lip": z, "calm": z, "hot": fx(TW), **c})
    fk.field("0/k", "[0 2 -2 0 0 0 0]", "uniform 0.5", {"inlet": fx(k), "outlet": z, "side": z, WA: fx(1e-10), **c})
    fk.field("0/omega", "[0 0 -1 0 0 0 0]", "uniform 2000", {"inlet": fx(om), "outlet": z, "side": z, WA: "type omegaWallFunction; value uniform 1e4;", **c})
    cal = "type calculated; value uniform 0;"
    fk.field("0/nut", "[0 2 -1 0 0 0 0]", "uniform 0", {"inlet": cal, "outlet": cal, "side": cal, WA: "type nutLowReWallFunction; value uniform 0;", **c})
    fk.field("0/alphat", "[1 -1 -1 0 0 0 0]", "uniform 0", {'"(inlet|outlet|side|lip|calm|hot)"': cal, **c})
    fk.write("constant/thermophysicalProperties", """thermoType { type hePsiThermo; mixture pureMixture; transport sutherland; thermo hConst; equationOfState perfectGas; specie specie; energy sensibleEnthalpy; }
mixture { specie { molWeight 28.96; } thermodynamics { Cp 1006; Hf 0; } transport { As 1.4584e-6; Ts 110.4; } }
""")
    fk.write("constant/turbulenceProperties", "simulationType RAS;\nRAS { RASModel kOmegaSST; turbulence on; printCoeffs on; kOmegaSSTCoeffs { Prt 0.85; } }\n")
    sc = fk.STEADY_SCHEMES.replace("div((nuEff*dev2(T(grad(U)))))", "div(phi,h) bounded Gauss limitedLinear 1; div(phi,K) bounded Gauss limitedLinear 1; div(phi,Ekp) bounded Gauss limitedLinear 1; div(((rho*nuEff)*dev2(T(grad(U)))))")
    fk.write("system/fvSchemes", sc)
    fk.write("system/fvSolution", """solvers { p { solver PCG; preconditioner { preconditioner GAMG; smoother DICGaussSeidel; nVcycles 1; tolerance 1e-9; relTol 0.1; } tolerance 1e-9; relTol 0.05; }
 "(U|k|omega|h)" { solver PBiCGStab; preconditioner DILU; tolerance 1e-12; relTol 0.01; } }
SIMPLE { nNonOrthogonalCorrectors 0; consistent yes; residualControl { p 2e-6; h 1e-7; "(k|omega)" 1e-7; } }
relaxationFactors { fields { p 0.8; rho 1; } equations { U 0.8; h 0.8; ".*" 0.6; } }
""")
    nc_, ok = fk.cells(), fk.mesh_ok() or mesh_note()
    fk.solve("rhoSimpleFoam", parallel=False)
    fk.write("system/wh", "type surfaces; libs (sampling); interpolationScheme cell; surfaceFormat raw; writeControl writeTime; fields (wallHeatFlux yPlus); surfaces { w { type patch; patches (hot); interpolate false; } }\n")
    fk.sh("rhoSimpleFoam -postProcess -latestTime -func wallHeatFlux; rhoSimpleFoam -postProcess -latestTime -func yPlus; postProcess -latestTime -func wh", "log.wh")
    from pathlib import Path
    a = np.loadtxt(next(Path("postProcessing/wh").rglob("wallHeatFlux*")), comments="#"); a = a[np.argsort(a[:, 0])]
    y = np.loadtxt(next(Path("postProcessing/wh").rglob("yPlus*")), comments="#")[:, 3].max()
    x, q = a[:, 0], np.abs(a[:, 3])
    # Reduced as the experiment was: section heat gain, mixed-mean temperature by energy balance, section-average conductance.
    ed = np.r_[0, 1.31, 1.31 + np.arange(1, 8), 8.31 + 2 * np.arange(1, 12)] * 0.0254
    xe = np.r_[0, 0.5 * (x[1:] + x[:-1]), LH]
    Q = np.r_[0, np.cumsum(q * np.diff(xe))] * 2 * np.pi * R        # cumulative heat, W
    Qe = np.interp(ed, xe, Q)
    Tm = TIN + (0.5 * (Qe[1:] + Qe[:-1])) / (W * LB * 1006)
    fc = np.diff(Qe) / (2 * np.pi * R * np.diff(ed)) / (TW - Tm) / 5.678263
    tb = TIN + Q / (W * LB * 1006)
    loc = q / (TW - np.interp(x, xe, tb)) / 5.678263
    return nc_, ok, resid("log.rhoSimpleFoam"), np.c_[0.5 * (ed[1:] + ed[:-1]) / D, fc], np.c_[x / D, loc], float(y)

if __name__ == "__main__":
    J = {f"{r}_g{i}": (f, w) for r, w in ((48800, 256), (36400, 190), (27200, 142)) for i, f in ((1, .6), (2, 1.), (3, 1.5)) if i == 3 or r == 48800}
    O = pool(run, J)
    for k, r in O.items():
        fk.csv(f"out/fc_{k}.csv", "x_D,fc", r[3].T); fk.csv(f"out/local_{k}.csv", "x_D,fc", r[4].T)
    G = [O[f"48800_g{i}"] for i in (1, 2, 3)]
    fk.csv("out/grid.csv", "cells,fc_xD14", [[r[0] for r in G], [np.interp(14.18, *r[3].T) for r in G]])
    r = G[2]
    fk.meta(cells=int(r[0]), check_mesh=r[1], residuals=r[2], yplus_max=r[5], solver_version="OpenFOAM v2512")
