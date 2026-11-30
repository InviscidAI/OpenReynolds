from hk import fk, np, pool, ratio, resid, mesh_note, wall
from pathlib import Path
import bk
# Jodlbauer's 9 cm pipe in still air (NACA TM 1366): wall 99.2 C, room 18.1 C. Half the section, polar grid out to 13 radii.
R, RO, TW, TI = 0.045, 0.6, 99.2 + 273.15, 18.1 + 273.15
GR = 3.76e6
NU = np.sqrt(9.81 / TI * (TW - TI) * (2 * R) ** 3 / GR)     # the report's viscosity, from its Grashof number
TAB = {0: (0, .760), 30: (1.181, .752), 60: (2.337, .718), 90: (3.430, .664), 120: (4.41, .581), 150: (5.24, .458)}

def run(f, end=8.0):
    n = lambda v: int(round(v * f))
    nr, na = n(110), n(64)
    gr = ratio(nr, 2e-4 / f, RO - R)
    s = np.sqrt(.5)
    v = [(0, -R), (R, 0), (0, R), (0, -RO), (RO, 0), (0, RO)]
    arcs = [(0, 1, R, -1), (1, 2, R, 1), (3, 4, RO, -1), (4, 5, RO, 1)]
    ar = " ".join(f"arc {a+k*6} {b+k*6} ({r*s:.9g} {g*r*s:.9g} {k*.01})" for k in (0, 1) for a, b, r, g in arcs)
    q = lambda a, b: f"({a} {b} {b+6} {a+6})"
    fk.write("system/blockMeshDict", f"""scale 1; vertices ({' '.join(f'({x} {y} {z})' for z in (0, .01) for x, y in v)});
blocks ( hex (0 3 4 1 6 9 10 7) ({nr} {na} 1) simpleGrading ({gr:.6g} 1 1) hex (1 4 5 2 7 10 11 8) ({nr} {na} 1) simpleGrading ({gr:.6g} 1 1) );
edges ( {ar} ); boundary (
 hot {{ type wall; faces ({q(0,1)} {q(1,2)}); }} open {{ type patch; faces ({q(3,4)} {q(4,5)}); }}
 sym {{ type symmetryPlane; faces ({q(0,3)} {q(5,2)}); }}
 sides {{ type empty; faces ((0 3 4 1) (1 4 5 2) (6 9 10 7) (7 10 11 8)); }} ); mergePatchPairs ();""")
    c = {"sym": "type symmetryPlane;", "sides": "type empty;"}
    fk.field("0/U", "[0 1 -1 0 0 0 0]", "uniform (0 0 0)", {"hot": "type noSlip;", "open": "type pressureInletOutletVelocity; value uniform (0 0 0);", **c}, vector=True)
    fk.field("0/p_rgh", "[1 -1 -2 0 0 0 0]", "uniform 101325", {"hot": "type fixedFluxPressure; value uniform 101325;", "open": "type totalPressure; rho rho; psi none; gamma 1; p0 uniform 101325; value uniform 101325;", **c})
    fk.field("0/p", "[1 -1 -2 0 0 0 0]", "uniform 101325", {'"(hot|open)"': "type calculated; value uniform 101325;", **c})
    fk.field("0/T", "[0 0 0 1 0 0 0]", f"uniform {TI:.6g}", {"hot": f"type fixedValue; value uniform {TW:.6g};", "open": f"type inletOutlet; inletValue uniform {TI:.6g}; value uniform {TI:.6g};", **c})
    bk.thermo(); bk.gravity(href=RO); bk.numerics(outer=2); fk.turbulence("laminar")
    bk.control(end, maxCo=1.5, maxDt=5e-3, functions="pr { type probes; libs (sampling); fields (U T); probeLocations ((0.05 0 0.005)); writeControl timeStep; writeInterval 20; }")
    fk.sh("blockMesh", "log.blockMesh")
    nc, ok = fk.cells(), fk.mesh_ok() or mesh_note()
    bk.solve()
    out = {}
    for a, (ff, g) in TAB.items():
        th = np.radians(a)
        d = np.array([np.sin(th), -np.cos(th)]); t = np.array([np.cos(th), np.sin(th)])
        e = lambda r: (max(r * d[0], 1e-6), r * d[1], .005)
        L = {"l": (e(R * 1.0001), e(R + .03))}
        T = fk.sample_lines(f"t{a}", L, ["T"], n=800)["l"]; U = fk.sample_lines(f"u{a}", L, ["U"], n=800)["l"]
        nn = T[:, 0] + R * 1e-4
        eta = nn * GR ** .25 * g / (R * 8 ** .25)
        P = (U[:, 1] * t[0] + U[:, 2] * t[1]) * R * 8 ** .5 / (NU * GR ** .5 * ff * g) if ff else 0 * eta
        out[a] = np.c_[eta, (T[:, 1] - TI) / (TW - TI), P]
    x, gT = wall("hot")
    h = np.array([[float(q) for q in l.replace("(", " ").replace(")", " ").split()] for l in open("postProcessing/pr/0/U") if l[0] != "#"])
    t = h[:, 0]
    last, prev = h[t > .75 * end, 2], h[(t > .5 * end) & (t <= .75 * end), 2]
    drift = [float(last.mean() / prev.mean() - 1), float(last.std() / last.mean())]
    dTdn = -(gT[:, 0] * x[:, 0] + gT[:, 1] * x[:, 1]) / R
    ang = np.degrees(np.arctan2(x[:, 0], -x[:, 1])); o = np.argsort(ang)
    Nu = dTdn * 2 * R / (TW - TI)          # on the wall conductivity
    return nc, ok, resid("log.buoyantPimpleFoam"), out, drift, np.c_[ang[o], Nu[o]]

if __name__ == "__main__":
    O = pool(run, {"g1": (.6,), "g2": (1.,), "g3": (1.5,)})
    for a, z in O["g3"][3].items():
        fk.csv(f"out/p_{a}.csv", "eta,theta,P", z.T)
    fk.csv("out/nu.csv", "angle_deg,Nu", O["g3"][5].T)
    fk.csv("out/grid.csv", "cells,Pmax_90,theta1_90,Nu_mean", list(zip(*[(r[0], r[3][90][:, 2].max(), np.interp(1., r[3][90][:, 0], r[3][90][:, 1]), r[5][:, 1].mean()) for r in O.values()])))
    r = O["g3"]
    fk.meta(cells=int(r[0]), check_mesh=r[1], residuals=r[2], probe_drift_and_rms_last_quarter={k: o[4] for k, o in O.items()}, solver_version="OpenFOAM v2512")
