"""Solve every scenario, inside the workspace image. Writes work/<id>/<mesh>/ and work/<id>/answer.json."""
import json, math, os, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "validation")]
import foamkit as fk
from scenarios import SCENARIOS

NAMES = ["fine", "medium", "coarse"]


def duct_mesh(L, H, nx, ny, grade):
    fk.write("system/blockMeshDict", f"""scale 1; vertices ((0 0 0) ({L} 0 0) ({L} {H} 0) (0 {H} 0) (0 0 {H}) ({L} 0 {H}) ({L} {H} {H}) (0 {H} {H}));
blocks (hex (0 1 2 3 4 5 6 7) ({nx} {ny} 1) simpleGrading (1 ((0.5 0.5 {grade}) (0.5 0.5 {1 / grade})) 1)); edges ();
boundary ( inlet {{ type patch; faces ((0 4 7 3)); }} outlet {{ type patch; faces ((1 2 6 5)); }}
 lower {{ type wall; faces ((0 1 5 4)); }} upper {{ type wall; faces ((3 7 6 2)); }} sides {{ type empty; faces ((0 3 2 1) (4 5 6 7)); }} );
""")


def stations(x1, x2, H, every):
    def plane(n, x):
        return (f'{n} {{ type surfaceFieldValue; libs (fieldFunctionObjects); writeFields false; log false; writeControl timeStep; writeInterval {every}; '
                f'regionType sampledSurface; name {n}; sampledSurfaceDict {{ type cuttingPlane; planeType pointAndNormal; pointAndNormalDict {{ point ({x} {H/2} 0); normal (1 0 0); }} interpolate true; }} operation areaAverage; fields (p); }}')
    return plane("pA", x1) + plane("pB", x2)


def last(fn):
    f = sorted(Path("postProcessing").rglob(fn))[-1]
    return float([x for x in f.read_text().splitlines() if x.strip() and x[0] != "#"][-1].split()[1])


def channel(s, ny):
    lam = s["kind"] == "plates"
    H, L, x1, x2 = (2e-3, .2, .1, .15) if lam else (.1, 8, 5, 7)
    U = s.get("U", .25 if lam else 10)
    nu, rho = s.get("nu", 1e-6 if lam else 1.5e-5), s.get("rho", 998 if lam else 1.2)
    model = "laminar" if lam else s.get("model", "kOmegaSST")
    ras, resolved = model != "laminar", s.get("resolved")
    duct_mesh(L, H, 200 if lam else s.get("nx", 240), ny, 150 if resolved else 1)
    fk.transport(nu); fk.turbulence(model); fk.steady(1e-7 if ras else 1e-8)
    fk.control("simpleFoam", s.get("iterations", 4000), functions=stations(x1, x2, H, 1)
               + ("yPlus1 { type yPlus; libs (fieldFunctionObjects); writeControl writeTime; }" if ras else ""))
    sides = {"sides": "type empty;"}
    wall = "type noSlip;"
    fk.field("0/U", "[0 1 -1 0 0 0 0]", f"uniform ({U} 0 0)", {"inlet": f"type fixedValue; value uniform ({U} 0 0);", "outlet": "type zeroGradient;",
             "lower": wall, "upper": "type slip;" if s.get("upper") == "slip" else wall, **sides}, vector=True)
    fk.field("0/p", "[0 2 -2 0 0 0 0]", "uniform 0", {"outlet": "type fixedValue; value uniform 0;", '"(inlet|lower|upper)"': "type zeroGradient;", **sides})
    if ras:
        k = 1.5 * (.05 * U) ** 2
        om = math.sqrt(k) / (.09 ** .25 * .07 * H)
        kw = "type fixedValue; value uniform 1e-12;" if resolved else f"type kqRWallFunction; value uniform {k};"
        nw = "type nutLowReWallFunction; value uniform 0;" if resolved else "type nutkWallFunction; value uniform 0;"
        out = {"outlet": "type zeroGradient;", **sides}
        fk.field("0/k", "[0 2 -2 0 0 0 0]", f"uniform {k}", {"inlet": f"type fixedValue; value uniform {k};", '"(lower|upper)"': kw, **out})
        fk.field("0/omega", "[0 0 -1 0 0 0 0]", f"uniform {om}", {"inlet": f"type fixedValue; value uniform {om};", '"(lower|upper)"': f"type omegaWallFunction; value uniform {om};", **out})
        fk.field("0/nut", "[0 2 -1 0 0 0 0]", "uniform 0", {'"(inlet|outlet)"': "type calculated; value uniform 0;", '"(lower|upper)"': nw, **sides})
    fk.sh("blockMesh", "log.blockMesh")
    fk.cells()
    fk.solve("simpleFoam")
    got = {"v": rho * (last("pA/*/*.dat") - last("pB/*/*.dat")) / (x2 - x1)}
    if ras:
        rows = [x.split() for x in sorted(Path("postProcessing").rglob("yPlus.dat"))[-1].read_text().splitlines() if x and x[0] != "#"]
        got["yplus"] = float(rows[-1][4])
    return got


def cylinder(s, mesh):
    nr, nt = mesh
    R, re_ = s.get("far", 60.0), s.get("re", 40)
    c = R / math.sqrt(2); a = .5 / math.sqrt(2)
    p = lambda r, d: f"({r * math.cos(math.radians(d)):.10g} {r * math.sin(math.radians(d)):.10g} Z)"
    pts = [p(.5, 0), p(R, 0), p(.5, 90), p(R, 90), p(.5, 180), p(R, 180)]
    verts = " ".join([x.replace("Z", "0") for x in pts] + [x.replace("Z", "1") for x in pts])
    arc = " ".join(f"arc {i} {j} {p(r, d).replace('Z', z)}" for k, z in ((0, "0"), (6, "1")) for i, j, r, d in
                   ((k, k + 2, .5, 45), (k + 2, k + 4, .5, 135), (k + 1, k + 3, R, 45), (k + 3, k + 5, R, 135)))
    ratio = max(2.0, (R / .5) ** 1.0 * 2)
    fk.write("system/blockMeshDict", f"""scale 1; vertices ({verts});
blocks ( hex (0 1 3 2 6 7 9 8) ({nr} {nt // 2} 1) simpleGrading ({ratio} 1 1) hex (2 3 5 4 8 9 11 10) ({nr} {nt // 2} 1) simpleGrading ({ratio} 1 1) );
edges ({arc});
boundary ( cylinder {{ type wall; faces ((0 2 8 6) (2 4 10 8)); }} far {{ type patch; faces ((1 3 9 7) (3 5 11 9)); }}
 symmetry {{ type symmetryPlane; faces ((0 1 7 6) (4 5 11 10)); }} sides {{ type empty; faces ((0 1 3 2) (2 3 5 4) (6 7 9 8) (8 9 11 10)); }} );
""")
    fk.transport(1 / re_); fk.turbulence("laminar"); fk.steady(1e-7)
    fk.control("simpleFoam", 3000, functions="forces { type forceCoeffs; libs (forces); writeControl timeStep; writeInterval 1; patches (cylinder); rho rhoInf; rhoInf 1; "
               f"magUInf 1; lRef 1; Aref {.5 * s.get('aref', 1)}; liftDir (0 1 0); dragDir (1 0 0); CofR (0 0 0); pitchAxis (0 0 1); log false; }}")
    rest = {"symmetry": "type symmetryPlane;", "sides": "type empty;"}
    fk.field("0/U", "[0 1 -1 0 0 0 0]", "uniform (1 0 0)", {"cylinder": "type noSlip;", "far": "type inletOutlet; inletValue uniform (1 0 0); value uniform (1 0 0);", **rest}, vector=True)
    fk.field("0/p", "[0 2 -2 0 0 0 0]", "uniform 0", {"cylinder": "type zeroGradient;", "far": "type outletInlet; outletValue uniform 0; value uniform 0;", **rest})
    fk.sh("blockMesh", "log.blockMesh")
    fk.cells()
    fk.solve("simpleFoam")
    f = sorted(Path("postProcessing").rglob("coefficient*.dat"))[-1].read_text().splitlines()
    head = [x for x in f if x.startswith("# Time")][-1].lstrip("# ").split()
    return {"v": float(f[-1].split()[head.index("Cd")])}


def main():
    only = sys.argv[1:]
    for s in SCENARIOS:
        home = HERE / "work" / s["id"]
        if (only and s["id"] not in only) or (home / "answer.json").exists():
            continue
        got = {}
        for name, m in zip(NAMES, reversed(s["meshes"])):
            d = home / name
            d.mkdir(parents=True, exist_ok=True)
            os.chdir(d)
            got[name] = (cylinder if s["kind"] == "cylinder" else channel)(s, m)
        v = {n: g["v"] for n, g in got.items()}
        v["yplus"] = got["fine"].get("yplus", 0)
        v["spread"] = 100 * (max(g["v"] for g in got.values()) - min(g["v"] for g in got.values())) / abs(v["fine"])
        (home / "answer.json").write_text(json.dumps({"values": v, "answer": s["answer"].format(**v)}, indent=1))
        print(s["id"], {k: round(x, 4) for k, x in v.items()}, flush=True)


main()
