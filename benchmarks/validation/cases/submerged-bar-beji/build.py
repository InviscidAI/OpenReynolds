import sys, json
import vof
from vof import fk, np
A1, T = 0.01099, 2.5259          # fundamental amplitude and period of the measured record at gauge 1 (reference/)
H = 2 * A1
XB = [0, 6, 12, 14, 17, 18.95, 23.95, 24.95]
ZB = [-.4, -.4, -.1, -.1, -.4, -.4, -.2, -.2]     # authors' bathymetry; constant 0.2 m depth beyond 23.95 m as they advise
XG = [6, 11, 12, 13, 14, 15, 16, 17]
bedf = lambda x: np.interp(x, XB, ZB)

def main(f, tend):
    dx = 0.022 / f
    # fine where the harmonics are made and released, twice as long before and after
    seg = lambda a, b, d0, d1: a + np.cumsum(np.linspace(d0, d1, int(round(2 * (b - a) / (d0 + d1))))) * (b - a) / np.linspace(d0, d1, int(round(2 * (b - a) / (d0 + d1)))).sum()
    xs = np.r_[0.0, seg(0, 8.5, 2 * dx, 2 * dx), seg(8.5, 10, 2 * dx, dx), seg(10, 17.6, dx, dx), seg(17.6, 19.5, dx, 2 * dx), seg(19.5, XB[-1], 2 * dx, 2.5 * dx)]
    dz = 0.0021 / f
    zlo, zhi = -0.022, 0.042
    n2, n1, n3 = int(round((zhi - zlo) / dz)), int(round(14 * f)), int(round(7 * f))
    def zfun(x, y):
        b = bedf(x)
        lo = vof.graded(zlo - b, n1, dz) + b[:, None]
        mid = zlo + (zhi - zlo) * np.arange(1, n2 + 1) / n2
        up = 0.12 - vof.graded([0.12 - zhi], n3, dz)[0, ::-1][1:]
        return np.c_[lo, np.tile(np.r_[mid, up], (len(x), 1))]
    W = 0.02
    vof.props(sigma=0)                                     # capillary effects are negligible at this scale and drive parasitic currents
    vof.numerics(nonorth=1)
    cols = [(x + 1e-4, W / 2, zfun(np.array([x + 1e-4]), None)[0]) for x in XG]
    fo = vof.columns("lev", cols, 0.02)
    vof.control(tend, 1e-3, tend, fo, maxCo=1.0, maxAlphaCo=0.3, max_dt=0.0012 / f, libs="libs (waveModels);")
    vof.column_mesh(xs, [0, W], zfun, ["inlet:patch", "outlet:patch", "sides:empty", "sides:empty", "bed:wall", "atm:patch"])
    n = fk.cells()
    fk.write("constant/waveProperties", f"""
inlet {{ alpha alpha.water; waveModel StokesII; nPaddle 1; waveHeight {H:g}; waveAngle 0; rampTime 5; activeAbsorption yes; wavePeriod {T:g}; }}
outlet {{ alpha alpha.water; waveModel shallowWaterAbsorption; nPaddle 1; }}""")
    wv = dict(U="type waveVelocity; value uniform (0 0 0);", p="type fixedFluxPressure; value uniform 0;", a="type waveAlpha; value uniform 0;")
    wo = dict(U="type waveVelocity; value uniform (0 0 0);", p="type fixedFluxPressure; value uniform 0;", a="type zeroGradient;")
    P = {"inlet": wv, "outlet": wo, "sides": "empty", "bed": "wall", "atm": "atm"}
    vof.fields(P)
    C, V = vof.centres()
    h = V / (np.diff(xs)[np.clip(np.searchsorted(xs, C[:, 0]) - 1, 0, len(xs) - 2)] * W)
    a = np.clip((0 - (C[:, 2] - h / 2)) / h, 0, 1)
    vof.fields(P, alpha=vof.nonuniform(a))
    r = vof.run(1)
    t, hh = vof.read_columns("lev", cols)
    fk.csv("out/gauges.csv", "t_s," + ",".join(f"G{k}" for k in range(1, 9)), [t, *(hh + bedf(np.array(XG) + 1e-4)).T])
    json.dump(dict(factor=f, dx=float(dx), dz=dz, cells=n, mesh_ok=fk.mesh_ok(), **r), open("out/info.json", "w"))

main(*map(float, sys.argv[1:]))
