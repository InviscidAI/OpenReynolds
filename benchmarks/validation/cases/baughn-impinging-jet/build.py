from hk import fk, np, pool, ratio, resid, mesh_note, tight
from pathlib import Path
# D = 1, bulk velocity 1, nu = 1/Re. Axis along x: plate at x = 0, nozzle lip at x = H, fully developed pipe flow in -x.
PR, TH, UPL, RO = 0.71, np.radians(2.5), 2.0, 12.0
R, AMB = 0.5, 1e-6

def pipe(f, re, L=100.0):
    """Pipe flow 95 diameters from a uniform inlet, on the nozzle's radial cells: the experiment's pipe is 80 or more long."""
    Path("pipe").mkdir(exist_ok=True); import os; os.chdir("pipe")
    nr, yw, nx = int(round(60 * f)), 4e-4 * 23000 / re / f * .8, 200
    g = 1 / ratio(nr, yw, R); ct, st = np.cos(TH), np.sin(TH)
    v = [(x, *p) for x in (-L, 0) for p in ((0, 0), (R * ct, -R * st), (R * ct, R * st))]
    fk.write("system/blockMeshDict", f"""scale 1; vertices ({' '.join('(%.9g %.9g %.9g)' % p for p in v)});
blocks ( hex (0 3 4 1 0 3 5 2) ({nx} {nr} 1) simpleGrading (4 {g:.6g} 1) ); edges ();
boundary ( a {{ type patch; faces ((0 1 2 0)); }} b {{ type patch; faces ((3 4 5 3)); }}
 wall {{ type wall; faces ((1 4 5 2)); }} front {{ type wedge; faces ((0 3 4 1)); }} back {{ type wedge; faces ((0 3 5 2)); }} axis {{ type empty; faces ((0 3 3 0)); }} ); mergePatchPairs ();""")
    z, fx = "type zeroGradient;", lambda q: f"type fixedValue; value uniform {q};"
    c = {"b": z, "front": "type wedge;", "back": "type wedge;", "axis": "type empty;"}
    cal = "type calculated; value uniform 0;"
    fk.field("0/U", "[0 1 -1 0 0 0 0]", "uniform (1 0 0)", {"a": fx("(1 0 0)"), "wall": "type noSlip;", **c}, vector=True)
    fk.field("0/p", "[0 2 -2 0 0 0 0]", "uniform 0", {"a": z, "wall": z, **c, "b": fx(0)})
    fk.field("0/k", "[0 2 -2 0 0 0 0]", "uniform 0.005", {"a": fx(.004), "wall": fx(1e-12), **c})
    fk.field("0/omega", "[0 0 -1 0 0 0 0]", "uniform 2", {"a": fx(2), "wall": "type omegaWallFunction; value uniform 1e3;", **c})
    fk.field("0/nut", "[0 2 -1 0 0 0 0]", "uniform 0", {"a": cal, "wall": "type nutLowReWallFunction; value uniform 0;", **c, "b": cal})
    fk.transport(1 / re); fk.turbulence("kOmegaSST"); fk.steady(tol=1e-6, rU=0.9, rt=0.7); tight()
    s = Path("system/fvSolution").read_text(); Path("system/fvSolution").write_text(s.replace("U 1e-06; ", ""))
    fk.control("simpleFoam", 1500); fk.sh("blockMesh", "log.blockMesh"); fk.sh("simpleFoam", "log.simpleFoam")
    q = fk.sample_lines("pr", {"l": ((-5.01, 1e-6, 0), (-5.01, R * ct * .99999, 0))}, ["k", "omega"], n=3000, axis="y")["l"]
    u = fk.sample_lines("pu", {"l": ((-5.01, 1e-6, 0), (-5.01, R * ct * .99999, 0))}, ["U"], n=3000, axis="y")["l"]
    os.chdir("..")
    return q[:, 0] / ct, u[:, 1], q[:, 1], q[:, 2]

def run(f, H, re):
    ry, ru, rk, ro = pipe(f, re)
    n = lambda v: int(round(v * f))
    nu = 1 / re
    nr, nx, nt, no = n(60), n(90 + 18 * H), n(50), n(150)
    yw = 4e-4 * 23000 / re / f * .8
    xw = 4e-4 * 23000 / re / f
    g1, g2 = ratio(nr, yw, R), ratio(no, yw, RO - R)
    half = nx * 2 // 3
    gx1, gx2 = ratio(half, xw, H * .6), 1 / ratio(nx - half, .01 / f, H * .4)
    gx = f"((0.6 {half/nx:.8f} {gx1:.6g}) (0.4 {1-half/nx:.8f} {gx2:.6g}))"
    gt = ratio(nt, .01 / f, UPL)
    ct, st = np.cos(TH), np.sin(TH)
    P = lambda x, r, s: (x, r * ct, s * r * st)
    # axis 0,1,2 ; front: 3 (0,R) 4 (H,R) 5 (T,R) pipe side ; 6 (0,RO) 7 (H,RO) 8 (T,RO) 9 (T,R) ambient side ; back = +7
    T = H + UPL
    ring = [(0, R), (H, R), (T, R), (0, RO), (H, RO), (T, RO), (T, R)]
    v = [(0, 0, 0), (H, 0, 0), (T, 0, 0)] + [P(x, r, -1) for x, r in ring] + [P(x, r, 1) for x, r in ring]
    b = lambda i: i + 7
    def blk(a, c):  # axis block from axis vertex a to a+1, outer vertices c, c+1
        return f"hex ({a} {a+1} {c+1} {c} {a} {a+1} {b(c+1)} {b(c)})"
    def out(p, q, r, s):
        return f"hex ({p} {q} {r} {s} {b(p)} {b(q)} {b(r)} {b(s)})"
    fk.write("system/blockMeshDict", f"""scale 1; vertices ({' '.join('(%.9g %.9g %.9g)' % p for p in v)});
blocks ( {blk(0,3)} ({nx} {nr} 1) simpleGrading ({gx} {1/g1:.6g} 1)
 {blk(1,4)} ({nt} {nr} 1) simpleGrading ({gt:.6g} {1/g1:.6g} 1)
 {out(3,4,7,6)} ({nx} {no} 1) simpleGrading ({gx} {g2:.6g} 1)
 {out(4,9,8,7)} ({nt} {no} 1) simpleGrading ({gt:.6g} {g2:.6g} 1) );
edges (); boundary (
 inlet {{ type patch; faces ((2 5 12 2)); }}
 plate {{ type wall; faces ((0 3 10 0) (3 6 13 10)); }}
 tube {{ type wall; faces ((4 5 12 11) (4 9 16 11)); }}
 top {{ type patch; faces ((9 8 15 16)); }}
 side {{ type patch; faces ((6 7 14 13) (7 8 15 14)); }}
 front {{ type wedge; faces ((0 1 4 3) (1 2 5 4) (3 4 7 6) (4 9 8 7)); }}
 back {{ type wedge; faces ((0 1 11 10) (1 2 12 11) (10 11 14 13) (11 16 15 14)); }}
 axis {{ type empty; faces ((0 1 1 0) (1 2 2 1)); }} ); mergePatchPairs ();""")
    fk.control("simpleFoam", 5000, functions=scalar(PR))
    fk.sh("blockMesh", "log.blockMesh")
    # inlet values on the inlet's own faces (radial grading identical to the pipe run)
    ed = R * (1 - np.r_[0, np.cumsum(g1 ** (np.arange(nr) / (nr - 1)))] / np.cumsum(g1 ** (np.arange(nr) / (nr - 1)))[-1])[::-1]
    rc = 0.5 * (ed[1:] + ed[:-1])
    U, K, O = (np.interp(rc, ry, q) for q in (ru, rk, np.log(ro)))
    U *= 0.5 * R * R / np.sum(U * 0.5 * (ed[1:] ** 2 - ed[:-1] ** 2))
    L = lambda q: f"type fixedValue; value nonuniform List<scalar> {nr} (" + " ".join("%.8g" % a for a in q) + ");"
    z = "type zeroGradient;"; c = {"front": "type wedge;", "back": "type wedge;", "axis": "type empty;"}
    W, A = '"(plate|tube)"', '"(top|side)"'
    io = lambda q: f"type inletOutlet; inletValue uniform {q:g}; value uniform {q:g};"
    fk.field("0/U", "[0 1 -1 0 0 0 0]", "uniform (0 0 0)", {"inlet": f"type fixedValue; value nonuniform List<vector> {nr} (" + " ".join("(%.8g 0 0)" % -a for a in U) + ");", A: "type pressureInletOutletVelocity; value uniform (0 0 0);", W: "type noSlip;", **c}, vector=True)
    fk.field("0/p", "[0 2 -2 0 0 0 0]", "uniform 0", {"inlet": z, "top": "type totalPressure; p0 uniform 0; value uniform 0;", "side": "type totalPressure; p0 uniform 0; value uniform 0;", W: z, **c})
    fk.field("0/k", "[0 2 -2 0 0 0 0]", "uniform 1e-3", {"inlet": L(K), A: io(AMB), W: "type fixedValue; value uniform 1e-12;", **c})
    fk.field("0/omega", "[0 0 -1 0 0 0 0]", "uniform 1", {"inlet": L(np.exp(O)), A: io(AMB / nu), W: "type omegaWallFunction; value uniform 1e3;", **c})
    cal = "type calculated; value uniform 0;"
    fk.field("0/nut", "[0 2 -1 0 0 0 0]", "uniform 0", {"inlet": cal, A: cal, W: "type nutLowReWallFunction; value uniform 0;", **c})
    fk.field("0/T", "[0 0 0 0 0 0 0]", "uniform 0", {"inlet": "type fixedValue; value uniform 0;", A: io(0), "plate": "type fixedGradient; gradient uniform 1;", "tube": z, **c})
    fk.transport(nu); fk.turbulence("kOmegaSST"); fk.steady(tol=2e-6, rU=0.8, rt=0.7); tight()
    s = Path("system/fvSolution").read_text(); Path("system/fvSolution").write_text(s.replace("U 2e-06; ", "").replace("solver GAMG; smoother GaussSeidel; tolerance 1e-9; relTol 0.05;", "solver PCG; preconditioner { preconditioner GAMG; smoother DICGaussSeidel; nVcycles 1; tolerance 1e-9; relTol 0.1; } tolerance 1e-9; relTol 0.05;"))
    ncell, ok = fk.cells(), fk.mesh_ok() or mesh_note()
    fk.solve("simpleFoam", parallel=False)
    fk.write("system/ws", "type surfaces; libs (sampling); interpolationScheme cell; surfaceFormat raw; writeControl writeTime; fields (T yPlus); surfaces { w { type patch; patches (plate); interpolate false; } }\n")
    fk.sh("simpleFoam -postProcess -latestTime -func yPlus; postProcess -latestTime -func ws", "log.ws")
    a = np.loadtxt(next(Path("postProcessing/ws").rglob("T_*")), comments="#"); a = a[np.argsort(a[:, 1])]
    yp = np.loadtxt(next(Path("postProcessing/ws").rglob("yPlus*")), comments="#")[:, 3].max()
    prof = {}
    for rr in (1.0, 2.5):
        q = fk.sample_lines(f"u{int(rr*10)}", {"l": ((1e-5, rr, 0), (.4, rr, 0))}, ["U"], n=1500, axis="x")["l"]
        prof[rr] = np.c_[q[:, 0], np.linalg.norm(q[:, 1:4], axis=1)]
    it = fk.sh("grep -c '^Time =' log.simpleFoam", "log.it").strip()
    return ncell, ok, resid("log.simpleFoam"), np.c_[a[:, 1] / ct, 1 / a[:, 3]], prof, float(yp), float(ru[0]), int(it)

def scalar(pr):
    from hk import scalar_fo
    return scalar_fo(pr)

if __name__ == "__main__":
    C = {"2lr": (2, 23000), "2hr": (2, 70000), "6lr": (6, 23000)}
    J = {f"{k}_g{i}": (f, *v) for k, v in C.items() for i, f in ((1, .6), (2, .9), (3, 1.25)) if i > 1 or k == "2lr"}
    O = pool(run, J)
    for k, r in O.items():
        fk.csv(f"out/nu_{k}.csv", "r_D,Nu", r[3].T)
    for rr, p in O["2lr_g3"][4].items():
        fk.csv(f"out/u_2lr_{int(rr*10)}.csv", "y_D,U_Ub", p.T)
    fk.csv("out/grid.csv", "cells,Nu0", list(zip(*[(O[f"2lr_g{i}"][0], np.interp(0, *O[f"2lr_g{i}"][3].T)) for i in (1, 2, 3)])))
    r = O["2lr_g3"]
    fk.meta(cells=int(r[0]), check_mesh=r[1], residuals=r[2], yplus_max={k: o[5] for k, o in O.items()}, iterations={k: o[7] for k, o in O.items()}, pipe_centreline_over_bulk=r[6], solver_version="OpenFOAM v2512")
