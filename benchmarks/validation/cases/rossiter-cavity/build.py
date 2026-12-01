import sys; sys.path[:0] = ["..", "../../.."]
import json, math, os
import numpy as np, foamkit as fk
L, DEP = 0.2032, 0.1016                     # 8 x 4 in
T0, REM, RG, GAM = 293.0, 2.2e6 / 0.3048, 287.0, 1.4   # stagnation temperature assumed 20 C; Re per metre as the tunnel held it
MACH = (.5, .6, .8, .9, .95, 1.1, 1.2)
JOBS = [f"{m}_1.3" for m in MACH] + ["0.8_1.7", "0.8_2.2"]
TEND, TREC = .06, .02                       # s; the record is TREC..TEND

def geo(first, length, r):
    n = max(2, int(round(math.log(1 + length * (r - 1) / first) / math.log(r))))
    lo, hi = 1 + 1e-9, 2.0
    for _ in range(100):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if first * (m**n - 1) / (m - 1) < length else (lo, m)
    return n, lo ** (n - 1)

def mesh(f):
    xu, xd, H = -.8, L + .8, .6
    g = 1 + .05 * f
    nc = round(160 / f); dx = L / nc
    nu, gu = geo(dx, -xu, g); nd, gd = geo(dx, xd - L, g)
    ny, gy = geo(.5e-3 * f, H, 1 + .06 * f)
    nb, gb = geo(.5e-3 * f, DEP / 2, g)
    P = [(0, -DEP), (L, -DEP), (L, 0), (0, 0), (xu, 0), (xd, 0), (xu, H), (0, H), (L, H), (xd, H)]
    v = "\n".join(f"({x} {y} 0)" for x, y in P) + "\n" + "\n".join(f"({x} {y} 0.01)" for x, y in P)
    hx = lambda a, b, c, d: f"({a} {b} {c} {d} {a+10} {b+10} {c+10} {d+10})"
    q = lambda a, b: f"({a} {b} {b+10} {a+10})"
    cav = f"((0.5 0.5 {gb:.6g}) (0.5 0.5 {1 / gb:.6g}))"
    fk.write("system/blockMeshDict", f"""scale 1; vertices ({v}); blocks (
 hex {hx(0,1,2,3)} ({nc} {2 * nb} 1) simpleGrading (1 {cav} 1)
 hex {hx(4,3,7,6)} ({nu} {ny} 1) simpleGrading ({1 / gu:.6g} {gy:.6g} 1)
 hex {hx(3,2,8,7)} ({nc} {ny} 1) simpleGrading (1 {gy:.6g} 1)
 hex {hx(2,5,9,8)} ({nd} {ny} 1) simpleGrading ({gd:.6g} {gy:.6g} 1) ); edges (); boundary (
 inlet {{ type patch; faces ({q(4,6)}); }} outlet {{ type patch; faces ({q(5,9)}); }} top {{ type patch; faces ({q(6,7)} {q(7,8)} {q(8,9)}); }}
 wall {{ type wall; faces ({q(4,3)} {q(3,0)} {q(0,1)} {q(1,2)} {q(2,5)}); }}
 sides {{ type empty; faces ((0 1 2 3) (4 3 7 6) (3 2 8 7) (2 5 9 8) (10 11 12 13) (14 13 17 16) (13 12 18 17) (12 15 19 18)); }} ); mergePatchPairs ();""")
    fk.sh("blockMesh", "log.blockMesh")

def setup(M):
    T = T0 / (1 + .2 * M * M); a = math.sqrt(GAM * RG * T); U = M * a
    mu = 1.458e-6 * T**1.5 / (T + 110.4); rho = REM * mu / U; p = rho * RG * T; nu = mu / rho
    k = 1.5 * (.002 * U) ** 2; om = k / (5 * nu)
    # 1/7-power layer at the inlet, thickness that grows to the measured 0.65 in at the lip on a flat plate
    xv = (.65 * .0254 / .37 * REM**.2) ** 1.25
    d0 = .37 * (xv - .8) ** .8 * REM**-.2
    z, em = "type zeroGradient;", "type empty;"
    wt = lambda f, v: f"type waveTransmissive; field {f}; psi thermo:psi; gamma {GAM}; fieldInf {v}; lInf 1; value uniform {v};"
    io = lambda v: f"type inletOutlet; inletValue uniform {v}; value uniform {v};"
    prof = f'type exprFixedValue; value uniform ({U:.6g} 0 0); valueExpr "vector({U:.8g}*min(1, pow(max(pos().y(), 1e-9)/{d0:.6g}, 1.0/7)), 0, 0)";'
    sup = M > 1
    fk.field("0/U", "[0 1 -1 0 0 0 0]", f"uniform ({U:.6g} 0 0)", {"inlet": prof, "outlet": io("(0 0 0)"), "top": f"type inletOutlet; inletValue uniform ({U:.6g} 0 0); value uniform ({U:.6g} 0 0);", "wall": "type noSlip;", "sides": em}, vector=True)
    fk.field("0/p", "[1 -1 -2 0 0 0 0]", f"uniform {p:.8g}", {"inlet": f"type fixedValue; value uniform {p:.8g};" if sup else z, "outlet": wt("p", f"{p:.8g}"), "top": wt("p", f"{p:.8g}"), "wall": z, "sides": em})
    fk.field("0/T", "[0 0 0 1 0 0 0]", f"uniform {T:.6g}", {"inlet": f"type fixedValue; value uniform {T:.6g};", "outlet": io(f"{T:.6g}"), "top": io(f"{T:.6g}"), "wall": z, "sides": em})
    fk.field("0/k", "[0 2 -2 0 0 0 0]", f"uniform {k:.6g}", {"inlet": f"type fixedValue; value uniform {k:.6g};", "outlet": io(f"{k:.6g}"), "top": io(f"{k:.6g}"), "wall": f"type kqRWallFunction; value uniform {k:.6g};", "sides": em})
    fk.field("0/omega", "[0 0 -1 0 0 0 0]", f"uniform {om:.6g}", {"inlet": f"type fixedValue; value uniform {om:.6g};", "outlet": io(f"{om:.6g}"), "top": io(f"{om:.6g}"), "wall": f"type omegaWallFunction; value uniform {om:.6g};", "sides": em})
    c = "type calculated; value uniform 0;"
    fk.field("0/nut", "[0 2 -1 0 0 0 0]", "uniform 0", {"inlet": c, "outlet": c, "top": c, "wall": "type nutUSpaldingWallFunction; value uniform 0;", "sides": em})
    fk.field("0/alphat", "[1 -1 -1 0 0 0 0]", "uniform 0", {"inlet": c, "outlet": c, "top": c, "wall": "type compressible::alphatWallFunction; value uniform 0;", "sides": em})
    fk.write("constant/thermophysicalProperties", f"""thermoType {{ type hePsiThermo; mixture pureMixture; transport const; thermo hConst; equationOfState perfectGas; specie specie; energy sensibleInternalEnergy; }}
mixture {{ specie {{ molWeight 28.97; }} thermodynamics {{ Cp 1004.5; Hf 0; }} transport {{ mu {mu:.8g}; Pr 0.71; }} }}""")
    fk.turbulence("kOmegaSST")
    fk.write("system/fvSchemes", """ddtSchemes { default backward; } gradSchemes { default Gauss linear; limited cellLimited Gauss linear 1; }
divSchemes { default none; div(phi,U) Gauss limitedLinearV 1; div(phi,e) Gauss limitedLinear 1; div(phi,K) Gauss limitedLinear 1; div(phiv,p) Gauss limitedLinear 1; div(phid,p) Gauss limitedLinear 1;
 div(phi,k) Gauss limitedLinear 1; div(phi,omega) Gauss limitedLinear 1; div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; } interpolationSchemes { default linear; } snGradSchemes { default corrected; } wallDist { method meshWave; }""")
    fk.write("system/fvSolution", """solvers { "rho.*" { solver diagonal; } p { solver PCG; preconditioner DIC; tolerance 1e-6; relTol 1e-2; } pFinal { $p; relTol 1e-3; }
 "(U|e|k|omega)(Final)?" { solver PBiCGStab; preconditioner DILU; tolerance 1e-9; relTol 1e-3; } }
PIMPLE { momentumPredictor yes; transonic no; nOuterCorrectors 2; nCorrectors 2; nNonOrthogonalCorrectors 0; pMin 1000; pMax 1e6; }""")
    return dict(T=T, U=U, p=p, q=.5 * rho * U * U, d0=d0, nu=nu)

def spec(t, y):
    dt = np.median(np.diff(t)); tt = np.arange(t[0], t[-1], dt); y = np.interp(tt, t, y); y = y - y.mean()
    w = np.hanning(len(y)); n = len(y) * 4
    P = np.abs(np.fft.rfft(y * w, n)) ** 2 * 2 * dt / (w**2).sum()
    return np.fft.rfftfreq(n, dt), P

def run(job):
    M, f = (float(v) for v in job.split("_"))
    c = setup(M)
    dt = 2.4e-6 * f
    pr = f"""probes {{ type probes; libs (sampling); writeControl timeStep; writeInterval 5; fields (p); probeLocations (({.9 * L} {-DEP + 4e-4} 0.005) (1e-3 {-DEP / 2} 0.005) ({.5 * L} {-DEP + 4e-4} 0.005)); }}
 avg {{ type fieldAverage; libs (fieldFunctionObjects); timeStart {TREC}; writeControl writeTime; fields (U {{ mean on; prime2Mean off; base time; }}); }}"""
    fk.control("rhoPimpleFoam", TEND, dt, write_every=TEND, functions=pr, write_control="runTime")
    mesh(f); n, ok = fk.cells(), fk.mesh_ok()
    # start: the boundary layer over a cavity at rest
    fk.write("system/setExprFieldsDict", f"""expressions ( U {{ field U; dimensions [0 1 -1 0 0 0 0];
 expression #{{ vector({c['U']:.8g}*pow(min(1, max(pos().y(), 1e-9)/{.65 * .0254}), 1.0/7)*(pos().y() > 0 ? 1 : 0), 0, 0) #}}; }} );""")
    fk.sh("setExprFields", "log.setExpr")
    fk.solve("rhoPimpleFoam", parallel=False)
    a = np.array([[float(v) for v in l.split()] for l in open("postProcessing/probes/0/p") if l[0] != "#"])
    a = a[a[:, 0] >= TREC]
    fr, P = spec(a[:, 0], a[:, 1])
    h = len(a) // 2
    pk = lambda fr, P: float(fr[(fr > 150)][P[fr > 150].argmax()])
    s = fk.sample_lines("bl", {"lip": ((-.02, 1e-5, .005), (-.02, .06, .005))}, ["UMean"], n=400, axis="y")["lip"]
    ue = s[-1, 1]; d99 = float(np.interp(.99 * ue, s[:, 1], s[:, 0])); dst = float(np.sum((1 - s[:, 1] / ue) * np.gradient(s[:, 0])))
    k = fr < 3000
    np.savetxt("spec.csv", np.column_stack([fr[k], 10 * np.log10(P[k] / c["q"] ** 2)]), delimiter=",")
    np.savetxt("trace.csv", a[:, :2], delimiter=",")
    json.dump(dict(M=M, f=f, cells=n, ok=ok, dom=pk(fr, P), dom1=pk(*spec(a[:h, 0], a[:h, 1])), dom2=pk(*spec(a[h:, 0], a[h:, 1])), rms=float(a[:, 1].std() / c["q"]), d99=d99, dst=dst, **c), open("r.json", "w"))

if __name__ == "__main__":
    a = sys.argv[1]
    if a == "list":
        print("\n".join(JOBS))
    elif a == "collect":
        R = {j: json.load(open(f"w/{j}/r.json")) for j in JOBS if os.path.exists(f"w/{j}/r.json")}
        F = [R[j] for j in JOBS if j in R and R[j]["f"] == 1.3]
        fk.csv("out/tones.csv", "M,U_m_s,f_dominant_hz,f_first_half,f_second_half,p_rms_over_q,delta99_m,delta_star_m", [[r[c] for r in F] for c in ("M", "U", "dom", "dom1", "dom2", "rms", "d99", "dst")])
        G = sorted((r for r in R.values() if r["M"] == .8), key=lambda r: r["cells"])
        fk.csv("out/grid.csv", "cells,f_dominant_hz,p_rms_over_q", [[r[c] for r in G] for c in ("cells", "dom", "rms")])
        S = [np.loadtxt(f"w/{r['M']}_1.3/spec.csv", delimiter=",") for r in F]
        fs = np.arange(50, 2500, 10.0)
        fk.csv("out/spectra.csv", "f_hz," + ",".join(f"M{r['M']}" for r in F), [fs] + [np.interp(fs, s[:, 0], s[:, 1]) for s in S])
        t = np.loadtxt("w/0.8_1.3/trace.csv", delimiter=","); fk.csv("out/trace_M0.8.csv", "t_s,p_pa", t[::10].T)
        fk.meta(cells=int(max(r["cells"] for r in R.values())), mesh_ok=all(r["ok"] for r in R.values()), runs=len(R), jobs=len(JOBS), solver_version="OpenFOAM v2512")
    else:
        run(a)
