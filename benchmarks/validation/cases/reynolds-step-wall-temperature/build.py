from hk import fk, np, pool, ratio, wall, resid, scalar_fo, mesh_note, tight
# Units: free stream 1, Re per unit length 1e6, so x is Re_x/1e6. Plate 0 to 3.6: unheated to x = S, then at constant temperature.
NU, PR, L, UP, H = 1e-6, 0.70, 3.6, 0.4, 1.0
TU, MUT = 0.025, 10.0      # measured free-stream turbulence 2 to 3 percent; eddy/molecular viscosity 10 is a standard choice

def run(f, S):
    n = lambda v: int(round(v * f))
    nu_, nc_, nh, ny = n(40), n(90), n(180), n(100)
    h = n(90) // 2
    gx0, gx1, gx2, gy = 1 / ratio(nu_, 1.5e-3 / f, UP), ratio(h, 1.5e-3 / f, S / 2), ratio(nh, 5e-4 / f, L - S), ratio(ny, 1.2e-5 / f, H)
    gc, nc_ = ratio(h, 5e-4 / f, S / 2), 2 * h
    up = f"((0.5 0.5 {gx1:.6g}) (0.5 0.5 {1/gc:.6g}))"
    v = [(-UP, 0), (0, 0), (S, 0), (L, 0), (-UP, H), (0, H), (S, H), (L, H)]
    vs = " ".join(f"({x} {y} {z})" for z in (0, .1) for x, y in v)
    q = lambda a, b: f"({a} {b} {b+8} {a+8})"
    fk.write("system/blockMeshDict", f"""scale 1; vertices ({vs});
blocks ( hex (0 1 5 4 8 9 13 12) ({nu_} {ny} 1) simpleGrading ({gx0:.6g} {gy:.6g} 1)
 hex (1 2 6 5 9 10 14 13) ({nc_} {ny} 1) simpleGrading ({up} {gy:.6g} 1)
 hex (2 3 7 6 10 11 15 14) ({nh} {ny} 1) simpleGrading ({gx2:.6g} {gy:.6g} 1) );
edges (); boundary (
 inlet {{ type patch; faces ({q(0,4)}); }}
 outlet {{ type patch; faces ({q(3,7)}); }}
 sym {{ type symmetryPlane; faces ({q(0,1)}); }}
 top {{ type symmetryPlane; faces ({q(4,5)} {q(5,6)} {q(6,7)}); }}
 cold {{ type wall; faces ({q(1,2)}); }}
 plate {{ type wall; faces ({q(2,3)}); }}
 sides {{ type empty; faces ((0 1 5 4) (1 2 6 5) (2 3 7 6) (8 9 13 12) (9 10 14 13) (10 11 15 14)); }} ); mergePatchPairs ();""")
    k = 1.5 * TU**2; om = k / (MUT * NU)
    z, s, e = "type zeroGradient;", "type symmetryPlane;", "type empty;"
    c = {"sym": s, "top": s, "sides": e, "outlet": z}
    fx = lambda val: f"type fixedValue; value uniform {val};"
    fk.field("0/U", "[0 1 -1 0 0 0 0]", "uniform (1 0 0)", {"inlet": fx("(1 0 0)"), '"(cold|plate)"': "type noSlip;", **c}, vector=True)
    fk.field("0/p", "[0 2 -2 0 0 0 0]", "uniform 0", {"inlet": z, '"(cold|plate)"': z, **c, "outlet": fx(0)})
    fk.field("0/k", "[0 2 -2 0 0 0 0]", f"uniform {k:g}", {"inlet": fx(k), '"(cold|plate)"': fx(1e-12), **c})
    fk.field("0/omega", "[0 0 -1 0 0 0 0]", f"uniform {om:g}", {"inlet": fx(om), '"(cold|plate)"': f"type omegaWallFunction; value uniform {om:g};", **c})
    fk.field("0/nut", "[0 2 -1 0 0 0 0]", "uniform 0", {"inlet": "type calculated; value uniform 0;", '"(cold|plate)"': "type nutLowReWallFunction; value uniform 0;", **c})
    fk.field("0/T", "[0 0 0 0 0 0 0]", "uniform 0", {"inlet": fx(0), "cold": fx(0), "plate": fx(1), **c})
    fk.transport(NU); fk.turbulence("kOmegaSST"); fk.steady(tol=2e-7, rt=0.8); tight()
    fk.control("simpleFoam", 3000, functions=scalar_fo(PR))
    fk.sh("blockMesh", "log.blockMesh")
    nc = fk.cells(); ok = fk.mesh_ok() or mesh_note()
    fk.solve("simpleFoam", parallel=False)
    x, g = wall("plate")
    return nc, ok, resid("log.simpleFoam"), np.c_[x[:, 0], -g[:, 1] * NU / PR]

if __name__ == "__main__":
    R = pool(run, {f"{s}_g{i}": (f, v) for s, v in (("0506", .506), ("0509", .509), ("1000", 1.0)) for i, f in ((1, .6), (2, 1.), (3, 1.6))})
    for k, r in R.items():
        fk.csv(f"out/st_{k}.csv", "Rex_1e6,St", r[3].T)
    G = [R[f"0506_g{i}"] for i in (1, 2, 3)]
    fk.csv("out/grid.csv", "cells,St_at_0p569e6", [[r[0] for r in G], [np.interp(.569, *r[3].T) for r in G]])
    r = R["1000_g3"]
    fk.meta(cells=int(r[0]), check_mesh=r[1], residuals=r[2], solver_version="OpenFOAM v2512")
