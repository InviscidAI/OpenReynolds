import sys, json
import vof
from vof import fk, np
L, HT, FILL = 0.900, 0.508, 0.093
FLUID = {"oil": ((990.0, 5e-5), 0.033), "water": ((998.0, 8.96e-7), 0.0728)}      # Table 1 of the SPHERIC sheet, 19 C

HALF = 0.031              # half the 62 mm width, between the side wall (z = 0) and the symmetry plane

def main(fl, dx, tend, dim, ranks):
    nx, ny = int(round(L / dx)), int(round(HT / dx))
    d3 = dim == "3D"
    zw, nz = (HALF, 7) if d3 else (dx, 1)
    side = "wall { type wall; faces ((0 3 2 1)); } mid { type symmetryPlane; faces ((4 5 6 7)); }" if d3 else "sides { type empty; faces ((0 3 2 1) (4 5 6 7)); }"
    fk.write("system/blockMeshDict", f"""scale 1; vertices ((-{L/2} 0 0) ({L/2} 0 0) ({L/2} {HT} 0) (-{L/2} {HT} 0) (-{L/2} 0 {zw}) ({L/2} 0 {zw}) ({L/2} {HT} {zw}) (-{L/2} {HT} {zw}));
blocks (hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 {6 if d3 else 1})); edges (); boundary (
 left {{ type wall; faces ((0 4 7 3)); }} walls {{ type wall; faces ((1 2 6 5) (0 1 5 4) (3 7 6 2)); }} {side} ); mergePatchPairs ();""")
    liq, sig = FLUID[fl]
    vof.props(water=liq, sigma=sig, g=(0, -vof.G, 0))
    vof.numerics(extra_controls="pRefPoint (0 0.45 %g); pRefValue 0;" % (0.9 * zw))
    # The tank's own frame: the mesh stands still, gravity turns, and the Euler, centrifugal and Coriolis terms are sources.
    # Columns: linear acceleration (g0 minus gravity seen in the tank), angular velocity, angular acceleration, rad and s.
    m = np.loadtxt(f"motion_{fl}.csv", delimiter=",", skiprows=1)
    t, ph, om, al = m[:, 0], *np.radians(m[:, 1:4].T)
    rows = "\n".join("(%.6g ((%.9g %.9g 0) (0 0 %.9g) (0 0 %.9g)))" % (a, vof.G * np.sin(b), -vof.G + vof.G * np.cos(b), c, d) for a, b, c, d in zip(t, ph, om, al))
    fk.Path("constant/motion.dat").write_text(f"{len(m)}\n(\n{rows}\n)\n")
    fk.write("constant/fvOptions", 'roll { type tabulatedAccelerationSource; active yes; timeDataFileName "<constant>/motion.dat"; selectionMode all; U U; }')
    fo = vof.wall_probes("press", "left", [(-L / 2, FILL, 0.95 * zw if d3 else dx / 2)], 0.00025)
    vof.control(tend, 1e-4, tend, fo, maxCo=1.0, maxAlphaCo=0.3, max_dt=0.005)
    fk.sh("blockMesh", "log.blockMesh")
    n = fk.cells()
    vof.fields({"left": "wall", "walls": "wall", **({"wall": "wall", "mid": "sym"} if d3 else {"sides": "empty"})})
    # the fill line falls inside a cell row: give that row its exact fraction
    C, V = vof.centres()
    a = np.clip((FILL - (C[:, 1] - dx / 2)) / dx, 0, 1)
    vof.fields({"left": "wall", "walls": "wall", **({"wall": "wall", "mid": "sym"} if d3 else {"sides": "empty"})}, alpha=vof.nonuniform(a))
    fk.sh("rm -f 0/C* 0/V", "log.rm")
    r = vof.run(ranks)
    t, p = vof.read_probes("press")
    fk.csv("out/p.csv", "t_s,p_mbar", [t, p[:, 0] / 100])
    json.dump(dict(fluid=fl, dim=dim, dx=dx, cells=n, mesh_ok=fk.mesh_ok(), **r), open("out/info.json", "w"))

main(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4], int(sys.argv[5]))
