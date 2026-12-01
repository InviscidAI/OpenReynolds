import sys, json, os
import ogrid as A
from ogrid import fk, np
# lengths in plate widths l, times in seconds scaled so that U0 = 0.2 m/s is one: unit length l, unit time l/U0
U0, NU, RHOS, G0 = 0.20, 0.89e-6, 2.7, 9.81
PL = {"b5": (1.62e-3, 5, 60, 2.2), "b8": (0.81e-3, 8, 45, 3.0), "b14": (0.81e-3, 14, 45, 4.0)}
G = {"c": .55, "m": .77, "f": 1.0}
JOBS = ["b14_f", "b8_f", "b5_f", "b14_m", "b8_m", "b5_m", "b8_c"]

CODE = r"""
    static vector x(Zero), v(Zero), a(Zero);
    static scalar th=0, w=0, al=0;                     // turn from the meshed attitude, spin, spin rate
    static label last=-1;
    const scalar m=%(m).10g, I=%(I).10g, W=%(W).10g, nu=%(nu).10g, span=%(span)g, th0=%(th0).10g;
    const scalar m1=%(m1).10g, m2=%(m2).10g, I2=%(I2).10g;   // reference added mass along, across, and in rotation: a stabiliser that cancels as dt goes to 0
    const Time& t=mesh().time();
    if (t.timeIndex()!=last)
    {
        last=t.timeIndex();
        vector F(Zero); scalar Q=0;
        if (t.timeIndex()>1 && mesh().foundObject<volVectorField>("U"))
        {
            const label pI=mesh().boundaryMesh().findPatchID("plate");
            const volVectorField& U=mesh().lookupObject<volVectorField>("U");
            const volScalarField& p=mesh().lookupObject<volScalarField>("p");
            const fvMesh& fm=refCast<const fvMesh>(mesh());
            const vectorField& Sf=fm.Sf().boundaryField()[pI];
            const vectorField& Cf=fm.Cf().boundaryField()[pI];
            tmp<volTensorField> gU=fvc::grad(U);
            const tensorField& g=gU().boundaryField()[pI];
            vectorField f(p.boundaryField()[pI]*Sf - nu*(Sf & twoSymm(g)));
            F=gSum(f)/span; F.z()=0;
            Q=gSum((Cf-x) ^ f).z()/span;
        }
        const scalar dt=t.deltaTValue();
        const vector e1(Foam::cos(th0+th),Foam::sin(th0+th),0), e2(-e1.y(),e1.x(),0);
        const vector rhs=F+vector(0,-W,0)+m1*(a&e1)*e1+m2*(a&e2)*e2;
        a=((rhs&e1)/(m+m1))*e1+((rhs&e2)/(m+m2))*e2;
        al=(Q+I2*al)/(I+I2);
        v+=dt*a; x+=dt*v; w+=dt*al; th+=dt*w;
        if (Pstream::master()) { OFstream os("traj.dat", IOstreamOption(), IOstreamOption::APPEND); os<<t.value()<<" "<<x.x()<<" "<<x.y()<<" "<<th<<" "<<v.x()<<" "<<v.y()<<" "<<w<<endl; }
    }
    auto tnew=tmp<pointField>::New(points0());
    auto& pts=tnew.ref();
    const scalar c=Foam::cos(th), s=Foam::sin(th);
    forAll(pts,i)
    {
        const point p0=pts[i];
        pts[i].x()=x.x()+c*p0.x()-s*p0.y();
        pts[i].y()=x.y()+s*p0.x()+c*p0.y();
    }
    return tnew;
"""

def plate(b, f):
    """Closed clockwise curve round a 1 x b plate with corner radius b/10: lower right -> lower left -> upper."""
    r = .1 * b; nc = max(3, int(6 * f)); dc = r * np.pi / 2 / nc
    def flat(p, q):
        L = np.hypot(*(np.subtract(q, p)))
        big = .02 / f
        n = max(4, int(np.ceil((L / big + 2 * np.log(max(big / dc, 1.01)) / np.log(1.15)) if L > 8 * dc else L / dc)))
        s = A.side(0, L, n, dc, dc) if L / n > dc * 1.02 else np.linspace(0, L, n + 1)
        return np.asarray(p) + np.outer(s / L, np.subtract(q, p))
    def arc(cx, cy, a0):
        th = np.radians(np.linspace(a0, a0 - 90, nc + 1)); return np.column_stack([cx + r * np.cos(th), cy + r * np.sin(th)])
    X, Y = .5 - r, b / 2 - r
    segs = [flat((X, -b / 2), (-X, -b / 2)), arc(-X, -Y, 270), flat((-.5, -Y), (-.5, Y)), arc(-X, Y, 180), flat((-X, b / 2), (X, b / 2)), arc(X, Y, 90), flat((.5, Y), (.5, -Y)), arc(X, -Y, 0)]
    return np.vstack([s[:-1] for s in segs])

def run(job):
    pl, g = job.split("_"); h, ib, rel, tend = PL[pl]; f = G[g]; b = 1 / ib; l = h * ib
    nu = NU / (U0 * l); gr = G0 * l / U0**2; tu = l / U0
    C = plate(b, f); h0 = 2.5e-3 / f
    P = A.ogrid(C, int(105 * f), h0, 25.0)
    if A.min_area(P) <= 0:
        raise SystemExit("folded grid")
    th0 = np.radians(-rel)                                      # released tilted down to the right
    Rm = np.array([[np.cos(th0), np.sin(th0)], [-np.sin(th0), np.cos(th0)]])
    P = P @ Rm
    fk.steady(); fk.control("pimpleFoam", 1, .1)
    A.write_mesh(P, wall="plate")
    nc, ok = fk.cells(), fk.mesh_ok()
    m = RHOS * b; I = m * (1 + b * b) / 12
    code = CODE % dict(m=m, I=I, W=(RHOS - 1) * b * gr, nu=nu, span=A.SPAN, th0=th0, m1=0.3, m2=3.5, I2=0.12)
    fk.write("constant/dynamicMeshDict", "dynamicFvMesh dynamicMotionSolverFvMesh;\nmotionSolver coded;\nname fall;\ncodeInclude #{\n#include \"OFstream.H\"\n#};\ncode #{" + code + "#};\n")
    em = {"sides": "type empty;"}
    fk.field("0/U", "[0 1 -1 0 0 0 0]", "uniform (0 0 0)", {**em, "far": "type inletOutlet; inletValue uniform (0 0 0); value uniform (0 0 0);", "plate": "type movingWallVelocity; value uniform (0 0 0);"}, True)
    fk.field("0/p", "[0 2 -2 0 0 0 0]", "uniform 0", {**em, "far": "type fixedValue; value uniform 0;", "plate": "type zeroGradient;"})
    fk.transport(nu); fk.turbulence("laminar")
    dt = 3.0e-3 / f; dt = min(dt, 4e-3); te = tend / tu
    fk.control("pimpleFoam", te, dt, write_every=te)
    fk.write("system/fvSchemes", """ddtSchemes { default backward; } gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) Gauss linearUpwind grad(U); div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; } interpolationSchemes { default linear; } snGradSchemes { default corrected; }""")
    fk.write("system/fvSolution", """solvers { p { solver GAMG; smoother DICGaussSeidel; tolerance 1e-6; relTol 0.02; } pFinal { $p; relTol 0.005; } "pcorr.*" { $p; relTol 0; tolerance 1e-5; }
 "U.*" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-9; relTol 0.01; } }
PIMPLE { nOuterCorrectors 1; nCorrectors 3; nNonOrthogonalCorrectors 0; correctPhi no; moveMeshOuterCorrectors no; checkMeshCourantNo no; }""")
    if os.path.exists("traj.dat"):
        os.remove("traj.dat")
    log = fk.solve("pimpleFoam", parallel=False)
    a = np.loadtxt("traj.dat")
    k = np.arange(0, len(a), max(1, len(a) // 900))
    fk.csv(f"out/{job}.csv", "t_s,x_cm,y_cm,theta_rad,vx,vy,omega", [a[k, 0] * tu, a[k, 1] * l * 100, a[k, 2] * l * 100, a[k, 3], a[k, 4] * U0 * 100, a[k, 5] * U0 * 100, a[k, 6] / tu])
    import re
    co = np.array([float(x) for x in re.findall(r"Courant Number mean: [\d.e+-]+ max: ([\d.e+-]+)", log)])
    json.dump({"job": job, "cells": nc, "ok": ok, "steps": len(a), "dt_s": dt * tu, "courant_max": float(co.max()), "courant_median": float(np.median(co))}, open("r.json", "w"))

if sys.argv[1] == "list":
    print("\n".join(JOBS))
elif sys.argv[1] == "collect":
    import shutil
    R = [json.load(open(f"../w/{j}/r.json")) for j in JOBS]
    for j in JOBS:
        shutil.copy(f"../w/{j}/out/{j}.csv", "out/")
    fk.meta(cells=max(r["cells"] for r in R), runs=R, solver_version="OpenFOAM v2512")
else:
    run(sys.argv[1])
