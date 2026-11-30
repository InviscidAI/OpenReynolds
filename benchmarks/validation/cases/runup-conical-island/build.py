import sys, json
import vof
from vof import fk, np
D, RT, RC = 0.32, 3.6, 1.1                    # depth, toe radius, crest radius; 1:4 slope. Origin at the island centre, wave travels +x
H = {"A": 0.045 * D, "C": 0.181 * D}          # measured heights, NTHMP BP6
XG = {"A": -7.20, "C": -5.40}                 # the incident gauges' x, relative to the centre
X0, XU, XD, YM = -9.0, -16.0, 12.0, 10.0
DEG = [0, 22.5, 45, 67.5, 75, 80, 85, 87.5, 90, 92.5, 95, 100, 105, 112.5, 135, 157.5, 180, 202.5, 225, 247.5, 270, 292.5, 315, 337.5]

bedr = lambda r: np.clip((RT - r) * 0.25, 0, 0.625) - D

def main(case, f, ranks):
    h = H[case]
    dzu = h / {"A": 6, "C": 8}[case] / f
    delta = np.ceil(1.4 * h / dzu) * dzu
    zend = np.ceil({"A": 0.05, "C": 0.22}[case] / dzu) * dzu      # top of the beach that is meshed, above any runup
    nl = int(round(8 * f))
    lev = np.r_[-D + vof.graded([D - delta], nl, dzu)[0], np.arange(-int(round(delta / dzu)) + 1, int(round(zend / dzu)) + 1) * dzu]
    up, d = [], dzu
    while lev[-1] + sum(up) < zend + max(0.03, 0.8 * h):
        d *= 1.3; up.append(d)
    lev = np.round(np.r_[lev, lev[-1] + np.cumsum(up)], 9)
    nth = int(round(90 * f))
    # radial columns: one at every level the 1:4 slope meets, long gaps split; then stretching to the far boundary
    cr = np.sort(RT - 4 * (lev[lev <= zend + 1e-9] + D))
    dr = 0.06 / f
    rr = [cr[0]]
    for c in cr[1:]:
        n = max(1, int(np.ceil((c - rr[-1]) / dr - 1e-6)))
        rr += list(np.linspace(rr[-1], c, n + 1)[1:])
    while rr[-1] < 4.2:
        rr.append(rr[-1] + dr)
    d = dr
    ncirc = len(rr); rc = rr[-1]
    s = [0.0]
    while s[-1] < 12.0:
        d = min(d * 1.05, 0.28 / f); s.append(s[-1] + d)
    s = np.array(s[1:]) / s[-1]
    th = np.linspace(0, np.pi, nth + 1)
    X, Y = np.zeros((ncirc + len(s), nth + 1)), np.zeros((ncirc + len(s), nth + 1))
    # outer rectangle points: spread evenly along its perimeter, blended with the angle
    per = np.array([[XD, 0], [XD, YM], [XU, YM], [XU, 0]], float)
    L = np.r_[0, np.cumsum(np.hypot(*np.diff(per, axis=0).T))]
    crn = [np.arctan2(YM, XD), np.arctan2(YM, XU)]
    q = np.interp(th, [0, crn[0], crn[1], np.pi], L)
    ox, oy = np.interp(q, L, per[:, 0]), np.interp(q, L, per[:, 1])
    for i, r in enumerate(rr):
        X[i], Y[i] = r * np.cos(th), r * np.sin(th)
    for k, t in enumerate(s):
        X[ncirc + k], Y[ncirc + k] = (1 - t) * rc * np.cos(th) + t * ox, (1 - t) * rc * np.sin(th) + t * oy
    Y[:, 0] = 0; Y[:, -1] = 0
    bedn = np.r_[bedr(np.array(rr)), np.full(len(s), -D)]
    edges = lambda x, y: np.r_[bedr(np.hypot(x, y)), lev[lev > bedr(np.hypot(x, y)) + 1e-6]]
    vof.props(sigma=0)                                     # the wall contact angle is unknown; at 90 degrees it would hold the shoreline back 3 mm
    vof.numerics(nonorth=1)
    uth = sorted({round(abs((g - 90 + 180) % 360 - 180), 3) for g in DEG})
    rp = np.arange(rr[0] + 0.01, 2.60, 0.004)
    P3 = []
    for a in uth:
        t = np.radians(min(max(a, 0.6), 179.4))
        P3 += [(r * np.cos(t), r * np.sin(t), float(bedr(r)) + 0.15 * dzu) for r in rp]
    pts = " ".join("(%.6g %.6g %.6g)" % p for p in P3)
    ga = [(XG[case], 2.25), (-3.6, 0.02), (-2.6, 0.02), (0.0, 2.58), (2.6, 0.02)]
    cols = [(x, y, edges(x, y)) for x, y in ga]
    fo = vof.columns("lev", cols, 0.04)
    fo += f"wet {{ type probes; libs (sampling); fields (alpha.water); interpolationScheme cell; probeLocations ({pts}); executeControl runTime; executeInterval 0.05; writeControl runTime; writeInterval 0.05; }}\n"
    tend = 13.0
    vof.control(tend, 1e-3, tend, fo, maxCo=1.5, maxAlphaCo=0.35, max_dt=0.02)
    vof.level_mesh(bedn, lev, X, Y, ["inner", "outer", "bed", "atm", "midA", "midB"])
    n = fk.cells()
    P = {"inner": "wall", "outer": "slip", "midA": "sym", "midB": "sym", "bed": "wall", "atm": "atm"}
    vof.fields(P)
    C, V = vof.centres()
    dz = np.diff(lev)[np.clip(np.searchsorted(lev, C[:, 2]) - 1, 0, len(lev) - 2)]
    a, U = vof.solitary(C, dz, h, D, X0, bedr(np.hypot(C[:, 0], C[:, 1])))
    vof.fields(P, alpha=vof.nonuniform(a), U=vof.nonuniform(U))
    r = vof.run(int(ranks))
    t, hh = vof.read_columns("lev", cols)
    still = -np.array([float(bedr(np.hypot(x, y))) for x, y in ga])
    fk.csv("out/gauges.csv", "t_s,g4,g6,g9,g16,g22", [t, *(hh - still).T])
    t, w = vof.read_probes("wet", "alpha.water")
    w = w.reshape(len(t), len(uth), len(rp))
    R = []
    for k in range(len(uth)):
        m = w[:, k, :].max(0) > 0.5
        R.append(100 * float(bedr(rp[m].min())) if m.any() else np.nan)
    fk.csv("out/runup.csv", "theta_from_lee_deg,R_cm", [uth, R])
    json.dump(dict(case=case, factor=f, dr=dr, dz=float(dzu), cells=n, mesh_ok=fk.mesh_ok(), **r), open("out/info.json", "w"))

main(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]))
