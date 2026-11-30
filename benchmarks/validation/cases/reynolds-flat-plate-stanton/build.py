from hk import fk, np, pool, ratio, wall, resid, scalar_fo, mesh_note, tight
# Units: free stream 1, Re per unit length 1e6, so x is Re_x/1e6. Plate 0 to 3.6, constant wall temperature.
NU, PR, L, UP, H = 1e-6, 0.70, 3.6, 0.4, 1.0
TU, MUT = 0.025, 10.0      # measured free-stream turbulence 2 to 3 percent; eddy/molecular viscosity 10 is a standard choice

def run(f):
    n = lambda v: int(round(v * f))
    nu_, nx, ny = n(40), n(220), n(100)
    gx0, gx1, gy = 1 / ratio(nu_, 1.5e-3 / f, UP), ratio(nx, 1.5e-3 / f, L), ratio(ny, 1.2e-5 / f, H)
    v = [(-UP, 0), (0, 0), (L, 0), (-UP, H), (0, H), (L, H)]
    vs = " ".join(f"({x} {y} {z})" for z in (0, .1) for x, y in v)
    q = lambda a, b: f"({a} {b} {b+6} {a+6})"
    fk.write("system/blockMeshDict", f"""scale 1; vertices ({vs});
blocks ( hex (0 1 4 3 6 7 10 9) ({nu_} {ny} 1) simpleGrading ({gx0:.6g} {gy:.6g} 1)
 hex (1 2 5 4 7 8 11 10) ({nx} {ny} 1) simpleGrading ({gx1:.6g} {gy:.6g} 1) );
edges (); boundary (
 inlet {{ type patch; faces ({q(0,3)}); }}
 outlet {{ type patch; faces ({q(2,5)}); }}
 sym {{ type symmetryPlane; faces ({q(0,1)}); }}
 top {{ type symmetryPlane; faces ({q(3,4)} {q(4,5)}); }}
 plate {{ type wall; faces ({q(1,2)}); }}
 sides {{ type empty; faces ((0 1 4 3) (1 2 5 4) (6 7 10 9) (7 8 11 10)); }} ); mergePatchPairs ();""")
    k = 1.5 * TU**2; om = k / (MUT * NU)
    z, s, e = "type zeroGradient;", "type symmetryPlane;", "type empty;"
    c = {"sym": s, "top": s, "sides": e, "outlet": z}
    fx = lambda val: f"type fixedValue; value uniform {val};"
    fk.field("0/U", "[0 1 -1 0 0 0 0]", "uniform (1 0 0)", {"inlet": fx("(1 0 0)"), "plate": "type noSlip;", **c}, vector=True)
    fk.field("0/p", "[0 2 -2 0 0 0 0]", "uniform 0", {"inlet": z, "plate": z, **c, "outlet": fx(0)})
    fk.field("0/k", "[0 2 -2 0 0 0 0]", f"uniform {k:g}", {"inlet": fx(k), "plate": fx(1e-12), **c})
    fk.field("0/omega", "[0 0 -1 0 0 0 0]", f"uniform {om:g}", {"inlet": fx(om), "plate": f"type omegaWallFunction; value uniform {om:g};", **c})
    fk.field("0/nut", "[0 2 -1 0 0 0 0]", "uniform 0", {"inlet": "type calculated; value uniform 0;", "plate": "type nutLowReWallFunction; value uniform 0;", **c})
    fk.field("0/T", "[0 0 0 0 0 0 0]", "uniform 0", {"inlet": fx(0), "plate": fx(1), **c})
    fk.transport(NU); fk.turbulence("kOmegaSST"); fk.steady(tol=2e-7, rt=0.8); tight()
    fk.control("simpleFoam", 3000, functions=scalar_fo(PR))
    fk.sh("blockMesh", "log.blockMesh")
    nc = fk.cells(); ok = fk.mesh_ok() or mesh_note()
    fk.solve("simpleFoam", parallel=False)
    x, g = wall("plate")
    st = -g[:, 1] * NU / PR
    tau = -fk.wall_shear("plate", "simpleFoam")[:, 3]
    y1 = 0.5 * 1.2e-5 / f
    return nc, ok, resid("log.simpleFoam"), np.c_[x[:, 0], st], float((np.sqrt(np.abs(tau)) * y1 / NU)[x[:, 0] > .1].max())

if __name__ == "__main__":
    R = pool(run, {"g1": (0.6,), "g2": (1.0,), "g3": (1.6,)})
    for k, r in R.items():
        fk.csv(f"out/st_{k}.csv", "Rex_1e6,St", r[3].T)
    fk.csv("out/grid.csv", "cells,St_at_2e6", [[r[0] for r in R.values()], [np.interp(2.0, *r[3].T) for r in R.values()]])
    r = R["g3"]
    fk.meta(cells=int(r[0]), check_mesh=r[1], residuals=r[2], yplus_max=r[4], solver_version="OpenFOAM v2512")
