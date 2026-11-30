import sys, json
import vof
from vof import fk, np
H, B, L, D = 0.300, 0.600, 1.610, 0.600
XW = L - B                      # x measured from the gate, downstream positive; reservoir is x < 0
GAUGE = [("H1", -0.300), ("H2", 0.265), ("H3", 0.514), ("H4", 0.7625)]
SENS = [0.003, 0.015, 0.030, 0.080]

def main(dx):
    n = lambda l: int(round(l / dx))
    y = dx / 2
    fk.write("system/blockMeshDict", f"""scale 1; vertices ((-{B} 0 0) ({XW} 0 0) ({XW} {y*2} 0) (-{B} {y*2} 0) (-{B} 0 {D}) ({XW} 0 {D}) ({XW} {y*2} {D}) (-{B} {y*2} {D}));
blocks (hex (0 1 2 3 4 5 6 7) ({n(L)} 1 {n(D)}) simpleGrading (1 1 1)); edges (); boundary (
 floor {{ type wall; faces ((0 1 2 3)); }} left {{ type wall; faces ((0 3 7 4)); }} right {{ type wall; faces ((1 2 6 5)); }}
 atm {{ type patch; faces ((4 5 6 7)); }} sides {{ type empty; faces ((0 1 5 4) (3 2 6 7)); }} ); mergePatchPairs ();""")
    vof.props(water=(997.0, 8.9e-7), sigma=0.072)      # 25 C, as stated in section 2.4
    vof.numerics()
    front = [(x, y, 0.5 * dx) for x in np.arange(dx / 2, XW, dx)]
    fp = " ".join(f"({a:.6g} {b:.6g} {c:.6g})" for a, b, c in front)
    cols = [(x + 1e-4, y, np.linspace(0, D, n(D) + 1)) for _, x in GAUGE]
    fo = (vof.columns("lev", cols, 0.005)
          + vof.wall_probes("press", "right", [(XW, y, z) for z in SENS], 0.0002)
          + f"front {{ type probes; libs (sampling); fields (alpha.water); interpolationScheme cell; probeLocations ({fp}); executeControl runTime; executeInterval 0.002; writeControl runTime; writeInterval 0.002; }}\n")
    vof.control(2.0, 1e-4, 2.0, fo, maxCo=1.0, maxAlphaCo=0.3)
    fk.sh("blockMesh", "log.blockMesh")
    ncell = fk.cells()
    W = {"floor": "wall", "left": "wall", "right": "wall", "atm": "atm", "sides": "empty"}
    vof.fields(W)
    fk.write("system/setFieldsDict", f"defaultFieldValues (volScalarFieldValue alpha.water 0); regions (boxToCell {{ box (-10 -1 -1) (0 1 {H}); fieldValues (volScalarFieldValue alpha.water 1); }});")
    fk.sh("setFields", "log.setFields")
    r = vof.run(1)
    t, h = vof.read_columns("lev", cols)
    fk.csv("out/levels.csv", "t_s," + ",".join(n for n, _ in GAUGE), [t, *h.T])
    t, p = vof.read_probes("press")
    fk.csv("out/pressure.csv", "t_s,P1,P2,P3,P4", [t, *p.T])
    t, a = vof.read_probes("front", "alpha.water")
    xs = np.array([f[0] for f in front])
    xf = np.array([xs[row > 0.5].max() if (row > 0.5).any() else 0.0 for row in a])
    fk.csv("out/front.csv", "t_s,x_m", [t, xf])
    json.dump(dict(dx=dx, cells=ncell, mesh_ok=fk.mesh_ok(), **r), open("out/info.json", "w"))

main(float(sys.argv[1]))
