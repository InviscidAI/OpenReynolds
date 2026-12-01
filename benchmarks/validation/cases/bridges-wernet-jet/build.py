import os, re, sys
from pathlib import Path
import numpy as np
import tmr, foamkit as fk
# lengths in exit radii (grid units); R = 0.0254 m enters only through the viscosity, so it
# stays a length-1 problem: nu_ref = a_ref / 560100 as on NASA's page (Re 5601 at M = 0.01).
LEVELS = {4: 3000, 2: 5000, 1: 7500}
root, GA, RGAS, T0, P0 = Path(__file__).resolve().parent, 1.4, 287.0, 294.44, 101325.0
A0 = (GA * RGAS * T0)**.5; RHO = P0 / (RGAS * T0); MU = RHO * A0 / 560100; UCO = .01 * A0
RU = {4: 0.9, 2: 0.9, 1: 0.97}  # equation relaxation: the fine grid needs the larger pseudo-time step, the coarse ones the smaller
K, OM = 9e-9 * A0**2, 1e-6 * RHO * A0**2 / MU
def patch(b, s, x, y):
    n = {(0, "i0"): "inlet", (0, "j1"): "nozzle", (1, "i0"): "far", (1, "j0"): "nozzle", (1, "j1"): "far", (2, "i0"): "nozzle", (2, "i1"): "outlet", (2, "j1"): "far"}[(b, s)]
    return np.full(len(x), n, object)

def mesh(lv, case="."):
    return tmr.Mesh(tmr.load(root / "grid.xz", lv), patch, {"nozzle": "wall"}, wedge=0.5, tol=1e-7, case=case)

def level(lv, iters):
    d = root / f"run/s{lv}"; d.mkdir(parents=True, exist_ok=True); os.chdir(d)
    m = mesh(lv)
    z, S = "type zeroGradient;", m.side
    fix = lambda v: f"type fixedValue; value uniform {v};"
    io = lambda v: f"type inletOutlet; inletValue uniform {v}; value uniform {v};"
    u0 = f"({UCO:.8g} 0 0)"
    F = {
     "U": ("[0 1 -1 0 0 0 0]", u0, dict(inlet=f"type pressureInletVelocity; value uniform (20 0 0);", far=f"type freestreamVelocity; freestreamValue uniform {u0}; value uniform {u0};", outlet="type inletOutlet; inletValue uniform (0 0 0); value uniform (0 0 0);", nozzle="type noSlip;")),
     "p": ("[1 -1 -2 0 0 0 0]", P0, dict(inlet=f"type totalPressure; rho none; psi thermo:psi; gamma {GA}; p0 uniform {1.19671 * P0:.8g}; value uniform {P0};", far=f"type freestreamPressure; freestreamValue uniform {P0}; value uniform {P0};", outlet=fix(P0), nozzle=z)),
     "T": ("[0 0 0 1 0 0 0]", T0, dict(inlet=f"type totalTemperature; rho none; psi thermo:psi; gamma {GA}; T0 uniform {T0}; value uniform {T0};", far=io(T0), outlet=io(T0), nozzle=z)),
     "k": ("[0 2 -2 0 0 0 0]", K, dict(inlet=fix(K), far=io(K), outlet=io(K), nozzle=fix(1e-9))),
     "omega": ("[0 0 -1 0 0 0 0]", OM, dict(inlet=fix(OM), far=io(OM), outlet=io(OM), nozzle=f"type omegaWallFunction; value uniform {OM};")),
     "nut": ("[0 2 -1 0 0 0 0]", 0, dict(inlet="type calculated; value uniform 0;", far="type calculated; value uniform 0;", outlet="type calculated; value uniform 0;", nozzle="type nutLowReWallFunction; value uniform 0;")),
     "alphat": ("[1 -1 -1 0 0 0 0]", 0, dict(inlet="type calculated; value uniform 0;", far="type calculated; value uniform 0;", outlet="type calculated; value uniform 0;", nozzle="type compressible::alphatWallFunction; Prt 0.9; value uniform 0;")),
    }
    for f, (dim, v, bc) in F.items():
        bc[S] = m.sidebc; fk.field(f"0/{f}", dim, f"uniform {v}", bc, vector=f == "U")
    # start: the jet column at its isentropic speed
    Ux = np.concatenate([np.where((x > -.5) & (y < 1), .5 * A0, UCO).ravel() if b == 2 else (np.where(b == 0, 30., UCO) * np.ones(x.size)) for b, (x, y) in enumerate(zip(m.xc, m.yc))])
    t = Path("0/U").read_text()
    Path("0/U").write_text(t.replace(f"internalField uniform {u0};", "internalField nonuniform List<vector> %d\n(\n%s\n);" % (len(Ux), "\n".join("(%.6g 0 0)" % v for v in Ux))))
    fk.write("constant/thermophysicalProperties", f"""thermoType {{ type hePsiThermo; mixture pureMixture; transport const; thermo hConst; equationOfState perfectGas; specie specie; energy sensibleEnthalpy; }}
mixture {{ specie {{ molWeight {8314.46 / RGAS:.6f}; }} thermodynamics {{ Cp {GA * RGAS / (GA - 1):.6f}; Hf 0; }} transport {{ mu {MU:.8g}; Pr 0.72; }} }}""")
    fk.turbulence("kOmegaSST")
    fk.control("rhoSimpleFoam", iters, write_every=iters // 10)
    fk.write("system/fvSchemes", """ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; grad(U) cellLimited Gauss linear 1; }
divSchemes { default none; div(phi,U) bounded Gauss linearUpwind grad(U); div(phi,h) bounded Gauss limitedLinear 1; div(phi,K) bounded Gauss limitedLinear 1; div(phi,Ekp) bounded Gauss limitedLinear 1;
  div(phi,k) bounded Gauss limitedLinear 1; div(phi,omega) bounded Gauss limitedLinear 1; div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; } interpolationSchemes { default linear; } snGradSchemes { default corrected; } wallDist { method meshWave; }""")
    fk.write("system/fvSolution", f"""solvers {{ p {{ solver GAMG; smoother DICGaussSeidel; tolerance 1e-9; relTol 0.05; maxIter 30; }}
 "(U|h|k|omega)" {{ solver PBiCGStab; preconditioner DILU; tolerance 1e-14; relTol 0.02; maxIter 30; }} }}
SIMPLE {{ nNonOrthogonalCorrectors 0; consistent yes; transonic no; pMin {.5 * P0}; pMax {1.5 * P0}; residualControl {{ "(p|U|h|k|omega)" 1e-8; }} }}
relaxationFactors {{ fields {{ p 1; rho 1; }} equations {{ p 1; U {RU[lv]}; h {RU[lv]}; "(k|omega)" 0.7; }} }}""")
    fk.sh("checkMesh -constant", "log.checkMesh", check=False)
    fk.sh("rhoSimpleFoam", "log.simpleFoam")
    return m

def look(m, time):
    U, k = m.read("U", time), m.read("k", time)
    xc, yc = m.xc[2], m.yc[2]; u = U[2][..., 0]
    uj = u[0, 0]
    return U, k, uj, xc[:, 0] / 2, u[:, 0] / uj

if len(sys.argv) > 1:  # one grid, as one process
    level(int(sys.argv[1]), LEVELS[int(sys.argv[1])]); sys.exit()
os.chdir(root)
tmr.fan({f"job{lv}": (lv,) for lv in LEVELS})
rows = []
for lv in LEVELS:
    os.chdir(root / f"run/s{lv}")
    m = mesh(lv, "/tmp/mesh"); m.case = Path(".").resolve()
    row = [m.ncells]
    for back in (0, 1):
        U, k, uj, xd, uc = look(m, tmr.latest(back=back))
        row += [uj / A0, np.interp(10, xd, uc), np.interp(20, xd, uc), float(np.interp(-.9, -uc[xd > 3], xd[xd > 3]))]
    rows.append(row); st = tmr.status()
    print(lv, ["%.5g" % v for v in row], st, flush=True)
U, k, uj, xd, uc = look(m, tmr.latest())
os.chdir(root)
fk.csv("out/centreline.csv", "x_D,u", [xd[xd < 30], uc[xd < 30]])
for x in (2, 5, 10, 15, 20):
    y, u = tmr.column(m, 2, 2 * x, U[2][..., 0]); kk = tmr.column(m, 2, 2 * x, k[2])[1]; s = y < 8
    fk.csv(f"out/u_x{x}.csv", "r_D,u,k", [y[s] / 2, u[s] / uj, kk[s] / uj**2])
fk.csv("out/grid.csv", "cells,Mach_acoustic,uc_10,uc_20,x90,e1,e2,e3,e4", list(zip(*rows)))
fk.meta(cells=m.ncells, uj_over_a=float(uj / A0), solver_version="OpenFOAM v2512", **st)
