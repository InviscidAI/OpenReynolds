from hk import fk, np, pool, ratio, resid, mesh_note, wall
from pathlib import Path
# Betts and Bokhari's cavity, 76 mm wide and 2.18 m high. Plate temperatures: the near-wall measurements extrapolated to
# the plates (mean of nine heights), spread symmetrically to the stated 19.6 and 39.9 C difference. The partially conducting
# floor and roof carry the temperature measured 0.16 mm from them at x = 19.05, 38.1 and 57.15 mm, linear in between.
W, H = 0.076, 2.18
CASES = {"lo": (15.02, 34.62, (19.48, 23.78, 27.15), (20.86, 27.36, 31.13)),
         "hi": (14.89, 54.79, (23.52, 30.76, 37.73), (29.50, 39.63, 46.81))}
XW = np.array([0, 19.05, 38.1, 57.15, 76]) / 1000
YS = (.05, .10, .30, .50, .70, .90, .95)

def run(key, f, end=150.0):
    tc, th, floor, roof = CASES[key]
    n = lambda v: 2 * int(round(v * f / 2))
    nx, ny = n(64), n(180)
    gx, gy = ratio(nx // 2, 2.5e-4 / f, W / 2), ratio(ny // 2, 5e-4 / f, H / 2)
    v = [(0, 0), (W, 0), (W, H), (0, H)]
    q = lambda a, b: f"({a} {b} {b+4} {a+4})"
    gr = lambda g: f"((0.5 0.5 {g:.6g}) (0.5 0.5 {1/g:.6g}))"
    fk.write("system/blockMeshDict", f"""scale 1; vertices ({' '.join(f'({x} {y} {z})' for z in (0, .01) for x, y in v)});
blocks ( hex (0 1 2 3 4 5 6 7) ({nx} {ny} 1) simpleGrading ({gr(gx)} {gr(gy)} 1) ); edges (); boundary (
 cold {{ type wall; faces ({q(0,3)}); }} hot {{ type wall; faces ({q(1,2)}); }} floor {{ type wall; faces ({q(0,1)}); }} roof {{ type wall; faces ({q(3,2)}); }}
 sides {{ type empty; faces ((0 1 2 3) (4 5 6 7)); }} ); mergePatchPairs ();""")
    g = gx ** (np.arange(nx // 2) / (nx // 2 - 1)); w = np.r_[g, g[::-1]]; w = w / w.sum() * W; xc = np.cumsum(w) - w / 2
    K = 273.15
    prof = lambda t: f"type fixedValue; value nonuniform List<scalar> {nx} (" + " ".join("%.6g" % (K + a) for a in np.interp(xc, XW, (tc, *t, th))) + ");"
    A = '"(cold|hot|floor|roof)"'
    e = {"sides": "type empty;"}
    tm = K + (tc + th) / 2
    init = f"nonuniform List<scalar> {nx*ny} (" + " ".join("%.6g" % (K + tc + (th - tc) * a / W) for a in np.tile(xc, ny)) + ")"
    fk.field("0/U", "[0 1 -1 0 0 0 0]", "uniform (0 0 0)", {A: "type noSlip;", **e}, vector=True)
    fk.field("0/p_rgh", "[0 2 -2 0 0 0 0]", "uniform 0", {A: "type fixedFluxPressure; rho rhok; value uniform 0;", **e})
    fk.field("0/T", "[0 0 0 1 0 0 0]", init, {"cold": f"type fixedValue; value uniform {K+tc};", "hot": f"type fixedValue; value uniform {K+th};", "floor": prof(floor), "roof": prof(roof), **e})
    fk.field("0/k", "[0 2 -2 0 0 0 0]", "uniform 1e-3", {A: "type fixedValue; value uniform 1e-12;", **e})
    fk.field("0/omega", "[0 0 -1 0 0 0 0]", "uniform 5", {A: "type omegaWallFunction; value uniform 100;", **e})
    fk.field("0/nut", "[0 2 -1 0 0 0 0]", "uniform 0", {A: "type nutLowReWallFunction; value uniform 0;", **e})
    fk.field("0/alphat", "[0 2 -1 0 0 0 0]", "uniform 0", {A: "type calculated; value uniform 0;", **e})
    mu = 1.4584e-6 * tm ** 1.5 / (tm + 110.4); nu = mu * 287.1 * tm / 101325     # air at the mean of the plate temperatures
    fk.write("constant/transportProperties", f"transportModel Newtonian; nu {nu:.6g}; beta {1/tm:.6g}; TRef {tm:.6g}; Pr 0.71; Prt 0.85;" + chr(10))
    fk.write("constant/g", "dimensions [0 1 -2 0 0 0 0]; value (0 -9.81 0);" + chr(10), "uniformDimensionedVectorField")
    fk.turbulence("kOmegaSST")
    fk.write("system/fvSchemes", """ddtSchemes { default Euler; } gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) Gauss limitedLinearV 1; div(phi,T) Gauss limitedLinear 1; div(phi,k) Gauss limitedLinear 1; div(phi,omega) Gauss limitedLinear 1; div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; } interpolationSchemes { default linear; } snGradSchemes { default corrected; } wallDist { method meshWave; }
""")
    fk.write("system/fvSolution", """solvers { p_rgh { solver PCG; preconditioner { preconditioner GAMG; smoother DICGaussSeidel; nVcycles 1; tolerance 1e-9; relTol 0.1; } tolerance 1e-8; relTol 0.02; } p_rghFinal { $p_rgh; relTol 0.001; }
 "(U|T|k|omega).*" { solver PBiCGStab; preconditioner DILU; tolerance 1e-9; relTol 0; } }
PIMPLE { momentumPredictor yes; nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; }
relaxationFactors { equations { ".*" 1; } }
""")
    fk.control("buoyantBoussinesqPimpleFoam", end, 1e-3, write_every=end / 4, write_control="adjustableRunTime", extra="adjustTimeStep yes; maxCo 2; maxDeltaT 0.2;",
               functions="pr { type probes; libs (sampling); fields (U T); probeLocations ((0.07 1.09 0.005) (0.01 0.3 0.005)); writeControl timeStep; writeInterval 20; }")
    fk.sh("blockMesh", "log.blockMesh")
    nc, ok = fk.cells(), fk.mesh_ok() or mesh_note()
    fk.sh("buoyantBoussinesqPimpleFoam", "log.b")
    out = {}
    for y in YS:
        Y = f"{int(round(y*100)):02d}"
        L = {"l": ((1e-6, y * H, .005), (W - 1e-6, y * H, .005))}
        t = fk.sample_lines("t" + Y, L, ["T"], n=500, axis="x")["l"]; u = fk.sample_lines("u" + Y, L, ["U"], n=500, axis="x")["l"]
        out[Y] = np.c_[t[:, 0] * 1000, t[:, 1] - K, u[:, 2]]
    x, gT = wall("hot")
    o = np.argsort(x[:, 1]); yb = x[o, 1]; gn = np.abs(gT[o, 0])
    ed = np.r_[0, .5 * (yb[1:] + yb[:-1]), H]
    Nu = float(np.sum(gn * np.diff(ed)) / H * W / (th - tc))       # constant conductivity
    h = np.array([[float(q) for q in l.replace("(", " ").replace(")", " ").split()] for l in open("postProcessing/pr/0/U") if l[0] != "#"])
    late = h[h[:, 0] > .75 * end]
    return nc, ok, resid("log.b"), out, Nu, float(np.std(late[:, 2]) / abs(np.mean(late[:, 2]))), float(np.mean(late[:, 2]) / np.mean(h[(h[:, 0] > .5 * end) & (h[:, 0] < .75 * end), 2]) - 1)

if __name__ == "__main__":
    O = pool(run, {f"{k}_g{i}": (k, f) for k in CASES for i, f in ((1, .55), (2, .8), (3, 1.1))})
    for k in CASES:
        for Y, a in O[k + "_g3"][3].items():
            fk.csv(f"out/p_{Y}_{k}.csv", "x_mm,T_C,V", a.T)
    fk.csv("out/grid.csv", "cells,Vmax_lo,Vmax_hi,Nu_lo,Nu_hi", list(zip(*[(O[f"lo_g{i}"][0], O[f"lo_g{i}"][3]["50"][:, 2].max(), O[f"hi_g{i}"][3]["50"][:, 2].max(), O[f"lo_g{i}"][4], O[f"hi_g{i}"][4]) for i in (1, 2, 3)])))
    r = O["lo_g3"]
    fk.meta(cells=int(r[0]), check_mesh=r[1], residuals=r[2], probe_rms_last_quarter={k: o[5] for k, o in O.items()}, probe_drift={k: o[6] for k, o in O.items()}, solver_version="OpenFOAM v2512")
