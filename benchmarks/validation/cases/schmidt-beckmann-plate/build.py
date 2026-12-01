from hk import fk, np, pool, ratio, resid, mesh_note
from pathlib import Path
import bk
# Schmidt and Beckmann's small plate, 12 cm high, in still air: T_inf 518.68 R, plate 95.22 R hotter (NACA 1111).
TI, TW, L = 518.68 / 1.8, (518.68 + 95.22) / 1.8, 0.12
XO, YB, YT = 0.15, 0.06, 0.20     # half width, below, above
ST = {"0787": .787, "1575": 1.575, "2756": 2.756, "4331": 4.331}

def run(f, end=4.0):
    n = lambda v: int(round(v * f))
    nx, n0, n1, n2 = n(80), n(36), n(100), n(40)
    gx = ratio(nx, 1.5e-4 / f, XO)
    h = n1 // 2; n1 = 2 * h
    ga, gb = ratio(h, 6e-4 / f, L / 2), ratio(n0, 6e-4 / f, YB)
    ys = [-YB, 0, L, YT]
    v = [(x, y) for y in ys for x in (0, XO)]
    q = lambda a, b: f"({a} {b} {b+8} {a+8})"
    B = lambda i, m, g: f"hex ({2*i} {2*i+1} {2*i+3} {2*i+2} {2*i+8} {2*i+9} {2*i+11} {2*i+10}) ({nx} {m} 1) simpleGrading ({gx:.6g} {g} 1)"
    gm = f"((0.5 0.5 {ga:.6g}) (0.5 0.5 {1/ga:.6g}))"
    fk.write("system/blockMeshDict", f"""scale 1; vertices ({' '.join(f'({x} {y} {z})' for z in (0, .01) for x, y in v)});
blocks ( {B(0, n0, f'{1/gb:.6g}')} {B(1, n1, gm)} {B(2, n2, f'{ratio(n2, 6e-4/f, YT-L):.6g}')} ); edges (); boundary (
 plate {{ type wall; faces ({q(2,4)}); }} sym {{ type symmetryPlane; faces ({q(0,2)} {q(4,6)}); }}
 open {{ type patch; faces ({q(0,1)} {q(1,3)} {q(3,5)} {q(5,7)} {q(6,7)}); }}
 sides {{ type empty; faces ((0 1 3 2) (2 3 5 4) (4 5 7 6) (8 9 11 10) (10 11 13 12) (12 13 15 14)); }} ); mergePatchPairs ();""")
    c = {"sym": "type symmetryPlane;", "sides": "type empty;"}
    fk.field("0/U", "[0 1 -1 0 0 0 0]", "uniform (0 0 0)", {"plate": "type noSlip;", "open": "type pressureInletOutletVelocity; value uniform (0 0 0);", **c}, vector=True)
    fk.field("0/p_rgh", "[1 -1 -2 0 0 0 0]", "uniform 1e5", {"plate": "type fixedFluxPressure; value uniform 1e5;", "open": "type totalPressure; rho rho; psi none; gamma 1; p0 uniform 1e5; value uniform 1e5;", **c})
    fk.field("0/p", "[1 -1 -2 0 0 0 0]", "uniform 1e5", {'"(plate|open)"': "type calculated; value uniform 1e5;", **c})
    fk.field("0/T", "[0 0 0 1 0 0 0]", f"uniform {TI:.6g}", {"plate": f"type fixedValue; value uniform {TW:.6g};", "open": f"type inletOutlet; inletValue uniform {TI:.6g}; value uniform {TI:.6g};", **c})
    bk.thermo(); bk.gravity(href=YT); bk.numerics(outer=1, upwind="limitedLinearV 1"); fk.turbulence("laminar")
    bk.control(end, maxCo=1.5, maxDt=5e-3, functions="pr { type probes; libs (sampling); fields (U T); probeLocations ((0.003 0.11 0.005)); writeControl timeStep; writeInterval 20; }")
    fk.sh("blockMesh", "log.blockMesh")
    nc, ok = fk.cells(), fk.mesh_ok() or mesh_note()
    bk.solve()
    ft = 0.3048
    out = {}
    for k, xin in ST.items():
        X = xin * 0.0254
        t = fk.sample_lines("t" + k, {"l": ((1e-6, X, .005), (.03, X, .005))}, ["T"], n=800, axis="x")["l"]
        u = fk.sample_lines("u" + k, {"l": ((1e-6, X, .005), (.03, X, .005))}, ["U"], n=800, axis="x")["l"]
        out[k] = np.c_[88.26 * t[:, 0] / ft / (X / ft) ** .25, u[:, 2] / ft / (4.862 * np.sqrt(X / ft)), (t[:, 1] - TI) / (TW - TI)]
    h = np.array([[float(q) for q in l.replace("(", " ").replace(")", " ").split()] for l in open("postProcessing/pr/0/U") if l[0] != "#"])
    drift = float(abs(h[-1, 2] / h[len(h) * 3 // 4, 2] - 1))
    it = int(fk.sh("grep -c '^Time =' log.buoyantPimpleFoam", "log.it").strip())
    return nc, ok, resid("log.buoyantPimpleFoam"), out, it, drift

if __name__ == "__main__":
    O = pool(run, {"g1": (.7,), "g2": (1.,), "g3": (1.5,)})
    for k, a in O["g3"][3].items():
        fk.csv(f"out/p_{k}.csv", "eta,F,theta", a.T)
    fk.csv("out/grid.csv", "cells,Fmax_4331,theta1_4331", list(zip(*[(r[0], r[3]["4331"][:, 1].max(), np.interp(1.0, r[3]["4331"][:, 0], r[3]["4331"][:, 2])) for r in O.values()])))
    r = O["g3"]
    fk.meta(cells=int(r[0]), check_mesh=r[1], residuals=r[2], steps=r[4], probe_drift_last_quarter=r[5], solver_version="OpenFOAM v2512")
