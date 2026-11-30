import sys; sys.path.insert(0, "..")
import numpy as np, foamkit as fk
# Re_H = 36,000 is on the channel-centre velocity at x/H = -4, which the inlet stretch
# accelerates to 1.0605 of the inlet value; the first run used the inlet value and so ran
# at Re_H = 38,200. Fixed here, before grading.
U, NU = 1.0, 1.0605 / 36000.0

def dist(n, first, length):
    """Geometric ratio last/first for n cells filling `length` from a first cell `first`."""
    lo, hi = 1.0001, 2.0
    for _ in range(80):
        r = (lo + hi) / 2
        lo, hi = (r, hi) if first * (r**n - 1) / (r - 1) < length else (lo, r)
    return r ** (n - 1)

def build(f):
    n = lambda v: int(round(v * f))
    h0 = 1.4e-3 / f
    nx0, nx1, nl, nu_ = n(100), n(170), n(60), n(110)
    gx0, gx1 = 1 / dist(nx0, .05 / f, 110), dist(nx1, .05 / f, 50)
    half = dist(nl // 2, h0, .5)
    ub, ut = n(80), nu_ - n(80)
    gb, gt = dist(ub, h0, 5.0), 1 / dist(ut, h0 * 8, 3.0)
    up = f"((0.625 {ub / nu_:.8f} {gb:.6g}) (0.375 {ut / nu_:.8f} {gt:.6g}))"
    low = f"((0.5 0.5 {half:.6g}) (0.5 0.5 {1 / half:.6g}))"
    pts = [(-110, 1), (0, 1), (0, 9), (-110, 9), (50, 1), (50, 9), (0, 0), (50, 0)]
    v = "\n".join(f"({x} {y} 0)" for x, y in pts) + "\n" + "\n".join(f"({x} {y} 0.1)" for x, y in pts)
    hexa = lambda a, b, c, d: f"({a} {b} {c} {d} {a+8} {b+8} {c+8} {d+8})"
    q = lambda a, b: f"({a} {b} {b+8} {a+8})"
    fk.write("system/blockMeshDict", f"""scale 1; vertices ({v});
blocks (
 hex {hexa(0,1,2,3)} ({nx0} {nu_} 1) simpleGrading ({gx0:.6g} {up} 1)
 hex {hexa(1,4,5,2)} ({nx1} {nu_} 1) simpleGrading ({gx1:.6g} {up} 1)
 hex {hexa(6,7,4,1)} ({nx1} {2 * (nl // 2)} 1) simpleGrading ({gx1:.6g} {low} 1) );
edges (); boundary (
 inlet {{ type patch; faces ({q(0,3)}); }}
 outlet {{ type patch; faces ({q(4,5)} {q(7,4)}); }}
 bottom {{ type wall; faces ({q(0,1)}); }}
 stepface {{ type wall; faces ({q(6,1)}); }}
 floor {{ type wall; faces ({q(6,7)}); }}
 top {{ type wall; faces ({q(3,2)} {q(2,5)}); }}
 sides {{ type empty; faces ((0 1 2 3) (1 4 5 2) (6 7 4 1) (8 9 10 11) (9 12 13 10) (14 15 12 9)); }}
); mergePatchPairs ();""")
    fk.sh("rm -rf constant/polyMesh [1-9]* postProcessing; blockMesh", "log.blockMesh")

def setup():
    W, E = '"(bottom|stepface|floor|top)"', "sides"
    em = "type empty;"
    k, om = 1.5 * (0.001) ** 2, 1.5 * (0.001) ** 2 / (0.01 * NU)
    z = "type zeroGradient;"
    fk.field("0/U", "[0 1 -1 0 0 0 0]", f"uniform ({U} 0 0)", {"inlet": f"type fixedValue; value uniform ({U} 0 0);", "outlet": z, W: "type noSlip;", E: em}, vector=True)
    fk.field("0/p", "[0 2 -2 0 0 0 0]", "uniform 0", {"inlet": z, "outlet": "type fixedValue; value uniform 0;", W: z, E: em})
    fk.field("0/k", "[0 2 -2 0 0 0 0]", f"uniform {k:g}", {"inlet": f"type fixedValue; value uniform {k:g};", "outlet": z, W: "type fixedValue; value uniform 1e-12;", E: em})
    fk.field("0/omega", "[0 0 -1 0 0 0 0]", f"uniform {om:g}", {"inlet": f"type fixedValue; value uniform {om:g};", "outlet": z, W: f"type omegaWallFunction; value uniform {om:g};", E: em})
    fk.field("0/nut", "[0 2 -1 0 0 0 0]", "uniform 0", {"inlet": "type calculated; value uniform 0;", "outlet": "type calculated; value uniform 0;", W: "type nutLowReWallFunction; value uniform 0;", E: em})
    fk.transport(NU); fk.turbulence("kOmegaSST"); fk.steady(tol=2e-6)

def reattach(x, cf):
    """Last downstream sign change of the floor's friction: the main bubble's end, not the corner eddy's."""
    i = [j for j in range(len(x) - 1) if cf[j] < 0 <= cf[j + 1] and x[j] > 2][0]
    return x[i] - cf[i] * (x[i + 1] - x[i]) / (cf[i + 1] - cf[i])

f = float(sys.argv[1])
setup(); fk.control("simpleFoam", 8000); build(f)
n = fk.cells()
fk.solve("simpleFoam", parallel=False)
s = fk.wall_shear("floor", "simpleFoam")
cf = -s[:, 3] / 0.5
print(f, n, reattach(s[:, 0], cf), flush=True)
fk.csv("out/grid.csv", "cells,reattach_H", [[n], [reattach(s[:, 0], cf)]])
if f != 1.6:
    sys.exit()
b = fk.wall_shear("bottom", "simpleFoam")
lines = {"ref": ((-4, 1, .05), (-4, 9, .05))}
for x in (-4, 1, 4, 6, 10):
    lines[f"u{x}".replace("-", "m")] = ((x, 1.0 if x < 0 else 0.0, .05), (x, 8.99, .05))
L = fk.sample_lines("prof", lines, ["U"], n=1600, axis="y")
uref = L["ref"][:, 1].max()
fk.csv("out/cf.csv", "x_H,cf", [np.r_[b[:, 0], s[:, 0]], -np.r_[b[:, 3], s[:, 3]] / (0.5 * uref**2)])
P = fk.sample_lines("pw", {"pb": ((-20, 1.0005, .05), (-1e-3, 1.0005, .05)), "pf": ((1e-3, 5e-4, .05), (49, 5e-4, .05))}, ["p"], n=1500, axis="x")
a = np.vstack([P["pb"], P["pf"]]); fk.csv("out/cp.csv", "x_H,cp", [a[:, 0], a[:, 1] / (0.5 * uref**2)])
for x in (-4, 1, 4, 6, 10):
    r = L[f"u{x}".replace("-", "m")]; fk.csv(f"out/u_x{x}.csv", "y_H,u", [r[:, 0], r[:, 1] / uref])
fk.meta(cells=int(n), residuals=fk.final_residuals("log.simpleFoam"), uref=float(uref), mesh_ok=fk.mesh_ok(), solver_version="OpenFOAM v2512")
