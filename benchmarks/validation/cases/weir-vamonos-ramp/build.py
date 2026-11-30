import sys, json
import vof
from vof import fk, np
P, LR, TOP = 0.200, 0.396, 0.42
Q = {"free": 28.03e-3, "submerged": 28.29e-3}            # m3/s, Table 2
ZD = {"free": 0.14696, "submerged": 0.22901}             # level at the downstream end of the grid, Table 2
B = 0.5
XU, XD, ZIN = -2.0, 2.6, 0.18

def main(kind, dx, tend, zout):
    q = Q[kind] / B
    nb = lambda l, d: int(round(l / d))
    # x: fine from -0.45 to 1.0, stretched outside
    def blk(L, d, g=1.0):
        if g == 1.0:
            return nb(L, d), 1.0
        n = int(np.ceil(np.log(1 + L / d * (g - 1)) / np.log(g)))
        return n, g ** (n - 1)
    nA, gA = blk(XU * -1 - 0.45, dx, 1.04)
    nB = nb(0.45, dx); nC = nb(LR, dx); nD = nb(0.604, dx); nE, gE = blk(XD - 1.0, dx, 1.04)
    n1, n1b = nb(ZIN, dx * 1.2), nb(P - ZIN, dx)
    n2 = nb(TOP - P, dx)
    xs = [XU, -0.45, 0.0, LR, 1.0, XD]
    V, idx = [], {}
    def vtx(x, z):
        k = (round(x, 6), round(z, 6))
        if k not in idx:
            idx[k] = len(V); V.append(k)
        return idx[k]
    blocks, faces = [], {"inlet": [], "inletTop": [], "face": [], "bed": [], "ramp": [], "atm": [], "outlet": [], "sides": []}
    def add(x0, x1, zb0, zb1, zt0, zt1, nx, nz, gx=1.0):
        blocks.append(([vtx(x0, zb0), vtx(x1, zb1), vtx(x1, zt1), vtx(x0, zt0)], nx, nz, gx))
    for (x0, x1, nx, gx) in ((xs[0], xs[1], nA, 1 / gA), (xs[1], xs[2], nB, 1.0)):
        add(x0, x1, 0, 0, ZIN, ZIN, nx, n1, gx); add(x0, x1, ZIN, ZIN, P, P, nx, n1b, gx); add(x0, x1, P, P, TOP, TOP, nx, n2, gx)
    add(xs[2], xs[3], P, 0, TOP, TOP, nC, n2); add(xs[3], xs[4], 0, 0, TOP, TOP, nD, n2); add(xs[4], xs[5], 0, 0, TOP, TOP, nE, n2, gE)
    N = len(V); W = 0.01
    e = lambda a, b: f"({a} {b} {b+N} {a+N})"
    v = idx
    g = lambda x, z: v[(round(x, 6), round(z, 6))]
    bl = "\n".join(f"hex ({b[0]} {b[1]} {b[2]} {b[3]} {b[0]+N} {b[1]+N} {b[2]+N} {b[3]+N}) ({nx} {nz} 1) simpleGrading ({gx:.6g} 1 1)" for b, nx, nz, gx in blocks)
    sides = " ".join(f"({b[0]} {b[1]} {b[2]} {b[3]}) ({b[0]+N} {b[1]+N} {b[2]+N} {b[3]+N})" for b, *_ in blocks)
    pat = {
     "inlet": ("patch", e(g(XU, 0), g(XU, ZIN))), "inletTop": ("wall", e(g(XU, ZIN), g(XU, P)) + e(g(XU, P), g(XU, TOP))),
     "face": ("wall", e(g(0, 0), g(0, ZIN)) + e(g(0, ZIN), g(0, P))), "ramp": ("wall", e(g(0, P), g(LR, 0))),
     "bed": ("wall", e(g(XU, 0), g(-.45, 0)) + e(g(-.45, 0), g(0, 0)) + e(g(LR, 0), g(1.0, 0)) + e(g(1.0, 0), g(XD, 0))),
     "atm": ("patch", "".join(e(g(a, TOP), g(b, TOP)) for a, b in zip(xs, xs[1:]))), "outlet": ("patch", e(g(XD, 0), g(XD, TOP))), "sides": ("empty", sides)}
    fk.write("system/blockMeshDict", "scale 1; vertices (" + "\n".join(f"({x} {z} {y})" for y in (0, W) for x, z in V) + f");\nblocks ({bl}); edges (); boundary (" +
             " ".join(f"{n} {{ type {t}; faces ({f}); }}" for n, (t, f) in pat.items()) + "); mergePatchPairs ();")
    vof.props(g=(0, -vof.G, 0), model="kOmegaSST", sigma=0); vof.numerics(nonorth=1)
    gx = np.r_[-1.5, -1.0, np.arange(-0.36, 0.83, 0.03)]
    bed = np.where((gx > 0) & (gx < LR), P * (1 - gx / LR), 0.0)
    gx = gx + 1e-4
    zu, zd = np.r_[np.linspace(0, ZIN, n1 + 1), np.linspace(ZIN, P, n1b + 1)[1:], np.linspace(P, TOP, n2 + 1)[1:]], lambda b: np.linspace(b, TOP, n2 + 1)
    cols = [(x, W / 2, zu if x < 0 else zd(b)) for x, b in zip(gx, bed)]
    fo = vof.columns("lev", cols, 0.05, up="y")
    # Both sides start full, so the ramp is wet and no pocket of air is left under the sheet as the tailwater falls.
    fo += "flux { type surfaceFieldValue; libs (fieldFunctionObjects); regionType patch; name outlet; fields (rhoPhi); operation sum; writeFields no; log no; executeControl runTime; executeInterval 0.05; writeControl runTime; writeInterval 0.05; }\n"
    vof.control(tend, 1e-4, tend, fo, maxCo=1.5, maxAlphaCo=0.4, max_dt=0.01)
    fk.sh("blockMesh", "log.blockMesh"); n = fk.cells()
    vin = q / ZIN
    k0 = 1.5 * (0.05 * vin) ** 2; om0 = np.sqrt(k0) / (0.09 ** 0.25 * 0.07 * ZIN)
    rw = vof.WATER[0] * vof.G * zout
    C, Vv = None, None
    PT = {"inlet": dict(U=f"type fixedValue; value uniform ({vin:.8g} 0 0);", p="type fixedFluxPressure; value uniform 0;", a="type fixedValue; value uniform 1;", k=f"type fixedValue; value uniform {k0:g};", o=f"type fixedValue; value uniform {om0:g};", n="type calculated; value uniform 0;"),
          "inletTop": "slip", "face": "wall", "ramp": "wall", "bed": "wall", "atm": "atm", "sides": "empty"}
    # outlet: hydrostatic water up to the measured tailwater level, atmospheric above; water may not enter above that level
    zf = np.arange(n2) * TOP / n2 + TOP / n2 / 2
    frac = np.clip((zout - (zf - TOP / n2 / 2)) / (TOP / n2), 0, 1)
    ls = lambda a: "nonuniform List<scalar> %d(%s)" % (len(a), " ".join("%.8g" % t for t in a))
    PT["outlet"] = dict(U="type pressureInletOutletVelocity; value uniform (0 0 0);", p=f"type fixedValue; value {ls(rw * frac)};", a=f"type inletOutlet; inletValue {ls((frac > 0.5) * 1.0)}; value {ls((frac > 0.5) * 1.0)};",
                        k=f"type inletOutlet; inletValue uniform {k0:g}; value uniform {k0:g};", o=f"type inletOutlet; inletValue uniform {om0:g}; value uniform {om0:g};", n="type calculated; value uniform 0;")
    vof.fields(PT, ras=(k0, om0))
    fk.write("system/setFieldsDict", f"defaultFieldValues (volScalarFieldValue alpha.water 0); regions (boxToCell {{ box (-10 -1 -1) (0 0.28 1); fieldValues (volScalarFieldValue alpha.water 1); }} boxToCell {{ box (0 -1 -1) (10 0.27 1); fieldValues (volScalarFieldValue alpha.water 1); }});")
    fk.sh("setFields", "log.setFields")
    r = vof.run(1)
    t, h = vof.read_columns("lev", cols)
    _, al = vof.read_probes("lev", "alpha.water")
    top, i = [], 0
    for _, _, e in cols:                                   # the needle gauge touches the top of the water: highest cell more than half full
        k = len(e) - 1
        a = al[:, i:i + k]; i += k
        j = k - 1 - np.argmax(a[:, ::-1] > 0.5, axis=1)
        top.append(np.asarray(e)[j] + a[np.arange(len(a)), j] * np.diff(e)[j])
    ztop, z = np.array(top).T, h + bed
    w = t > tend - 8
    fk.csv("out/profile.csv", "x_m,z_m,sd_m,z_water_column_m", [gx, ztop[w].mean(0), ztop[w].std(0), z[w].mean(0)])
    fk.csv("out/history.csv", "t_s,z_up_m,z_down_m", [t, ztop[:, 2], ztop[:, -1]])
    fl = np.loadtxt("postProcessing/flux/0/surfaceFieldValue.dat", comments="#")
    out = fl[fl[:, 0] > tend - 8, 1].mean() / vof.WATER[0] / W
    json.dump(dict(kind=kind, dx=dx, outlet_level=zout, level_at_measured_section=float(np.interp(0.805, gx, ztop[w].mean(0))), cells=n, mesh_ok=fk.mesh_ok(), q_in=q, q_out_mean=float(out), **r), open("out/info.json", "w"))

# The measured tailwater belongs to x = 0.805 m, where the level is still rising behind the jump; the outlet is at 2.6 m.
# With a third argument file (the first pass), the outlet level is corrected once by the difference at that section.
kind, dx, tend = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
zout = ZD[kind]
if len(sys.argv) > 4:
    r = json.load(open(sys.argv[4]))
    zout += ZD[kind] - r["level_at_measured_section"]
main(kind, dx, tend, zout)
