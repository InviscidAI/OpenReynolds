import sys, json
import vof
from vof import fk, np
COT = 19.85

def main(tag, Hd, d, tend, f):
    """Solitary wave of height Hd*d, centred a wavelength offshore of the toe, on a 1:19.85 beach. x from the still shoreline, seaward positive."""
    H = Hd * d
    gam = np.sqrt(0.75 * Hd)
    x0 = d * COT
    xs0 = x0 + d * np.arccosh(np.sqrt(20)) / gam
    xmax = xs0 + 4.0 * d / gam
    R = 2.2 * d * Hd ** 0.85 if Hd > 0.1 else 6.0 * H     # generous freeboard on the beach; the runup itself is far lower
    delta = max(1.3 * H, 0.045 * d)                        # half band of fine layers about the still surface
    dzu = min(H / 10, 0.02 * d) / f
    zr = np.ceil(R / dzu) * dzu                            # beach end, on a level
    nlow = int(round(16 * f))
    lev = np.r_[-d + vof.graded([d - np.ceil(delta / dzu) * dzu], nlow, dzu)[0], np.arange(-np.ceil(delta / dzu) + 1, 1) * dzu,
                np.arange(1, int(round(zr / dzu)) + 1) * dzu]
    d1, up = dzu, []
    while not up or lev[-1] + sum(up) < zr + max(2.0 * H, 0.04 * d):
        d1 *= 1.25; up.append(d1)
    lev = np.round(np.r_[lev, lev[-1] + np.cumsum(up)], 9)
    dx1 = (0.06 * d if Hd < 0.1 else 0.05 * d) / f
    cross = np.sort(-COT * lev[lev <= zr + 1e-9])
    xs = [cross[0]]
    for c in cross[1:]:                                    # every level crossing is a column edge; long gaps are split
        n = max(1, int(np.ceil((c - xs[-1]) / dx1 - 1e-6)))
        xs += list(np.linspace(xs[-1], c, n + 1)[1:])
    xs = np.array(xs + list(np.linspace(xs[-1], xmax, int(round((xmax - xs[-1]) / dx1)) + 1)[1:]))
    bedx = -np.minimum(xs, x0) / COT
    vof.props(sigma=0)                                     # the wall contact angle is unknown; at 90 degrees it would hold the shoreline back 3 mm
    vof.numerics(nonorth=1)
    T = np.sqrt(d / vof.G)
    W = 0.02 * d
    k = xs[:-1] < 0.1 * x0
    bx = (0.5 * (xs[1:] + xs[:-1]))[k]
    pr = " ".join(f"({a:.6g} {-W/2:.6g} {-a/COT + 0.15*dzu:.6g})" for a in bx)
    fo = (f"wet {{ type probes; libs (sampling); fields (alpha.water); interpolationScheme cell; probeLocations ({pr}); executeControl runTime; executeInterval {0.1*T:g}; writeControl runTime; writeInterval {0.1*T:g}; }}\n")
    vof.control(tend * T, 2e-3 * T, 5 * T, fo, maxCo=1.5, maxAlphaCo=0.25, max_dt=0.05 * T, libs="purgeWrite 0;")
    vof.level_mesh(xs, bedx, lev, W, ["shore", "sea", "bed", "atm", "sides"])
    n = fk.cells()
    vof.fields({"shore": "wall", "sea": "slip", "sides": "empty", "bed": "wall", "atm": "atm"})
    C, V = vof.centres()
    i = np.clip(np.searchsorted(xs, C[:, 0]) - 1, 0, len(xs) - 2)
    dz = V / (np.diff(xs)[i] * W)
    bed = -np.minimum(C[:, 0], x0) / COT
    a, U = vof.solitary(C, dz, H, d, xs0, bed, -1)
    vof.fields({"shore": "wall", "sea": "slip", "sides": "empty", "bed": "wall", "atm": "atm"}, alpha=vof.nonuniform(a), U=vof.nonuniform(U))
    r = vof.run(1)
    xc = 0.5 * (xs[1:] + xs[:-1])
    col = np.clip(np.searchsorted(xs, C[:, 0]) - 1, 0, len(xc) - 1)
    bedc = 0.5 * (bedx[1:] + bedx[:-1])
    for s in {0.0185: (30, 40, 50, 60, 70), 0.3: (15, 20, 25, 30)}.get(Hd, ()):
        td = min((q for q in fk.Path(".").iterdir() if q.name[0].isdigit()), key=lambda q: abs(float(q.name) - s * T))
        raw = (td / "alpha.water").read_bytes()
        m = vof.re.search(rb"internalField\s+nonuniform List<scalar>\s*(\d+)\s*\(", raw)
        al = np.frombuffer(raw, "<f8", int(m.group(1)), m.end())
        depth = np.bincount(col, al * V, len(xc)) / (np.diff(xs) * W)
        ok = (depth > 0.2 * dzu) & (xc < 20.5 * d)
        fk.csv(f"out/prof_t{s}.csv", "x_d,eta_d", [xc[ok] / d, (depth + bedc)[ok] / d])
    tw, aw = vof.read_probes("wet", "alpha.water")
    run = np.array([(-bx[r > 0.5].min() / COT if (r > 0.5).any() else np.nan) for r in aw])
    fk.csv("out/runup.csv", "t_star,R_d", [tw / T, run / d])
    json.dump(dict(tag=tag, Hd=Hd, d=d, factor=f, cells=n, mesh_ok=fk.mesh_ok(), R_d=float(np.nanmax(run) / d), dz=float(dzu), dx=float(dx1), **r), open("out/info.json", "w"))

main(sys.argv[1], *map(float, sys.argv[2:]))
