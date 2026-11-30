import sys, json
import vof
from vof import fk, np
D, XW = 0.218, 23.23
TOE = [15.04, 19.40, 22.33, XW]
BED = [-D, -D + 4.36 / 53, -D + 4.36 / 53 + 2.93 / 150, -D + 4.36 / 53 + 2.93 / 150 + 0.90 / 13]
G4 = {"A": 12.64, "B": 14.06}
HD = {"A": 0.039, "B": 0.264}                   # "Actual H/d", run3abc.txt
TOP = {"A": 0.10, "B": 0.65}
X0 = {"A": 7.0, "B": 9.0}                      # crest at t = 0, on the flat, upstream of every gauge used
XS = {"A": 0.0, "B": 3.0}                      # upstream end; its reflections are not back within the run

bedf = lambda x: np.interp(x, [0] + TOE, [-D] + BED)

def main(case, f):
    H = HD[case] * D
    delta = 1.4 * H
    dzu = {"A": H / 10, "B": H / 9}[case] / f
    nu_, nl, nt = int(round(2.4 * delta / dzu)), int(round(16 * f)), int(round({"A": 6, "B": 22}[case] * f))
    dx = {"A": 0.012, "B": 0.012}[case] / f
    xs = np.linspace(XS[case], XW, int(round((XW - XS[case]) / dx)) + 1)
    def zfun(x, y):
        b = bedf(x)
        zu = np.maximum(-delta, b + 4 * dzu)
        lo = vof.graded(zu - b, nl, dzu) + b[:, None]
        zt = zu + 2.4 * delta
        mid = zu[:, None] + 2.4 * delta * np.arange(1, nu_ + 1) / nu_
        top = np.maximum(zt + 0.02, 0.10 + 0.0 * x) if case == "A" else np.interp(x, [0, 21.5, 22.7, XW], [0.22, 0.22, TOP["B"], TOP["B"]])
        h = top - zt
        e = h[:, None] - vof.graded(h, nt, dzu)[:, ::-1]          # fine at the band, coarser upwards
        return np.c_[lo, mid, zt[:, None] + e[:, 1:]]
    W = 0.01
    vof.props(sigma=0)                                     # capillary effects are negligible at this scale and drive parasitic currents
    vof.numerics(nonorth=1)
    gx = [G4[case], 15.04, 17.22, 19.40, 20.86, 22.33, 22.80, XW - dx / 2]
    gx = [x + 1e-4 for x in gx[:-1]] + gx[-1:]
    cols = [(x, W / 2, zfun(np.array([x]), None)[0]) for x in gx]
    fo = vof.columns("lev", cols, 0.02)
    tend = {"A": 24.0, "B": 16.0}[case]
    vof.control(tend, 5e-4, tend, fo, maxCo=1.0, maxAlphaCo=0.35, max_dt=0.01)
    vof.column_mesh(xs, [0, W], zfun, ["paddle:wall", "wall:wall", "sides:empty", "sides:empty", "bed:wall", "atm:patch"])
    n = fk.cells()
    P = {"paddle": "wall", "wall": "wall", "sides": "empty", "bed": "wall", "atm": "atm"}
    vof.fields(P)
    C, V = vof.centres()
    a, U = vof.solitary(C, V / (np.diff(xs)[0] * W), H, D, X0[case], bedf(C[:, 0]))
    vof.fields(P, alpha=vof.nonuniform(a), U=vof.nonuniform(U))
    r = vof.run(int(fk.CORES > 8) + 1)
    t, h = vof.read_columns("lev", cols)
    still = -bedf(np.array(gx))
    fk.csv("out/gauges.csv", "t_s,G4,G5,G6,G7,G8,G9,G10,wall", [t, *(h - still).T])
    json.dump(dict(case=case, Hd=HD[case], factor=f, cells=n, mesh_ok=fk.mesh_ok(), runup_m=float((h[:, -1] - still[-1]).max()), dx=dx, dz=dzu, **r), open("out/info.json", "w"))

main(sys.argv[1], float(sys.argv[2]))
