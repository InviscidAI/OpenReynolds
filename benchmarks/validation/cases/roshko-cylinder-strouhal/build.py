import sys, json
import bluff as b
from bluff import fk, np
RES = [50, 60, 70, 80, 90, 100, 110, 125]
GRIDS = {"c": (96, 64, .02), "m": (136, 90, .014), "f": (192, 125, .01)}   # cells round, radial, first cell
GRIDS["h"] = GRIDS["f"]                                                       # the fine grid at half the time step
JOBS = [f"f{r}" for r in RES] + ["c100", "m100", "h100"]
SCHEMES = """ddtSchemes { default backward; } gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) Gauss linear; div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; } interpolationSchemes { default linear; } snGradSchemes { default corrected; }"""
SOL = """solvers { "(p|pFinal)" { solver GAMG; smoother GaussSeidel; tolerance 1e-7; relTol 0.01; } pFinal { $p; relTol 0; }
 "(U|UFinal)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-9; relTol 0; } }
PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 0; }"""

def transient(re, end, dt):
    b.fields("cyl", re)
    fk.write("system/fvSchemes", SCHEMES); fk.write("system/fvSolution", SOL.replace('"(p|pFinal)"', "p"))
    # an asymmetric start, so the wake does not wait for round-off to become unstable
    fk.control("pimpleFoam", end, dt, write_every=end, functions=b.forces(.1))
    fk.write("system/setFieldsDict", "defaultFieldValues (); regions ( boxToCell { box (0.5 -1 -1) (4 0.5 1); fieldValues ( volVectorFieldValue U (0.3 0.3 0) ); } );")
    fk.sh("setFields", "log.setFields")
    fk.solve("pimpleFoam", parallel=False)
    return b.coeffs()

def strouhal(t, cl, t0):
    """From the upward zero crossings of the lift after t0: mean frequency and the cycles' spread."""
    m = t > t0; t, y = t[m], cl[m] - cl[m].mean()
    i = np.nonzero((y[:-1] < 0) & (y[1:] >= 0))[0]
    z = t[i] - y[i] * (t[i + 1] - t[i]) / (y[i + 1] - y[i])
    per = np.diff(z)
    return 1 / per.mean(), per.std() / per.mean(), len(per), z

if __name__ == "__main__":
    a = sys.argv[1]
    if a == "list":
        print("\n".join(JOBS))
    elif a == "collect":
        R = [json.load(open(f"w/{j}/r.json")) for j in JOBS]
        f = [r for r in R if r["job"][0] == "f"]
        fk.csv("out/strouhal.csv", "Re,St,period_scatter,cycles,Cd,Cl_rms,St_first_half", [[r[k] for r in f] for k in ("Re", "St", "sd", "n", "Cd", "Clrms", "St1")])
        g = sorted((r for r in R if r["Re"] == 100 and r["job"][0] != "h"), key=lambda r: r["cells"])
        half = next(r for r in R if r["job"][0] == "h")
        fk.csv("out/grid.csv", "cells,St,Cd", [[r[k] for r in g] for k in ("cells", "St", "Cd")])
        fk.meta(cells=f[0]["cells"], mesh_ok=all(r["ok"] for r in R), solver_version="OpenFOAM v2512", dt=f[0]["dt"], St_100_half_dt=half["St"], max_courant=max(r["Co"] for r in R), far_radius_d=100)
    else:
        nt, nr, d1 = GRIDS[a[0]]; re = float(a[1:])
        b.ogrid("cyl", nt, nr, 100, d1)
        n, ok = fk.cells(), fk.mesh_ok()
        end, dt = (360 if re <= 60 else 240), (.01 if a[0] == "h" else .02)
        t, cd, cl = transient(re, end, dt)
        t0 = end - 120                   # the last 120 time units, about 15 to 20 cycles
        St, sd, k, z = strouhal(t, cl, t0)
        mid = t0 + 60
        St1 = strouhal(t[t < mid], cl[t < mid], t0)[0]
        w = (t >= z[0]) & (t <= z[-1])
        import re as rx
        Co = max(float(v) for v in rx.findall(r"Courant Number mean: \S+ max: (\S+)", open("log.pimpleFoam").read())[100:])
        json.dump({"job": a, "Re": re, "St": St, "sd": sd, "n": k, "St1": St1, "Cd": float(cd[w].mean()), "Clrms": float(np.std(cl[w])), "cells": n, "ok": ok, "dt": dt, "Co": Co}, open("r.json", "w"))
