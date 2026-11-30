import sys, json
import vof
from vof import fk, np
# x from the far end wall, the reservoir is x > 1.992; y = 0 is the side wall, 0.5 the symmetry plane
L, DAM, H0, TOP = 3.22, 1.992, 0.55, 1.0
BX, BY, BZ = (0.6635, 0.8245), 0.295, 0.161
PRS = [(BX[1], 0.471, z) for z in (0.021, 0.061, 0.101, 0.141)] + [(x, 0.471, BZ) for x in (0.8035, 0.7635, 0.7235, 0.6835)]
HX = [0.496, 0.992, 1.488, 2.638]

def seg(a, b, d):
    n = max(1, int(round((b - a) / d)))
    return list(np.linspace(a, b, n + 1))[1:]

def main(dx, ranks, tend):
    xs = [0.0] + seg(0, BX[0], dx) + seg(BX[0], BX[1], dx) + seg(BX[1], L, dx)
    ys = [0.0] + seg(0, BY, dx) + seg(BY, 0.5, dx)
    zl = [0.0] + seg(0, BZ, dx) + seg(BZ, 0.64, dx)
    zu = [zl[-1]]; d = dx
    while zu[-1] < TOP - 1e-9:                     # stretched above 0.64 m, where only spray goes
        d *= 1.08; zu.append(zu[-1] + d)
    zu = 0.64 + (np.array(zu[1:]) - 0.64) * (TOP - 0.64) / (zu[-1] - 0.64)
    zs = np.r_[zl, zu]
    vof.props(); vof.numerics()
    fo = vof.wall_probes("press", "box", PRS, 0.001) + vof.columns("lev", [(x + 1e-4, 0.5 - dx / 4, zs) for x in HX], 0.01)
    vof.control(tend, 2e-4, tend, fo, maxCo=1.0, maxAlphaCo=0.4, max_dt=0.005)
    vof.column_mesh(xs, ys, lambda x, y: np.tile(zs, (len(x), 1)), ["walls:wall", "walls:wall", "walls:wall", "mid:symmetryPlane", "walls:wall", "atm:patch"], extra="box { type wall; faces (); }")
    fk.write("system/topoSetDict", f"""actions (
 {{ name c0; type cellSet; action new; source boxToCell; box ({BX[0]} {BY} -1) ({BX[1]} 1 {BZ}); }}
 {{ name c0; type cellSet; action invert; }} );""")
    fk.write("system/createPatchDict", "pointSync false; patches ();")
    fk.sh("topoSet && subsetMesh -overwrite -patch box c0 && rm -rf constant/polyMesh/sets 0/*", "log.subset")
    n = fk.cells()
    P = {"walls": "wall", "box": "wall", "mid": "sym", "atm": "atm"}
    vof.fields(P)
    C, V = vof.centres()
    i = np.clip(np.searchsorted(zs, C[:, 2]) - 1, 0, len(zs) - 2)
    a = np.clip((H0 - zs[i]) / np.diff(zs)[i], 0, 1)
    j = np.clip(np.searchsorted(xs, C[:, 0]) - 1, 0, len(xs) - 2)
    a *= np.clip((np.array(xs)[j + 1] - DAM) / np.diff(xs)[j], 0, 1)
    vof.fields(P, alpha=vof.nonuniform(a))
    fk.sh("rm -f 0/C* 0/V", "log.rm")
    r = vof.run(int(ranks))
    t, p = vof.read_probes("press")
    fk.csv("out/pressure.csv", "t_s," + ",".join(f"P{k}" for k in range(1, 9)), [t, *p.T])
    t, h = vof.read_columns("lev", [(x, 0, zs) for x in HX])
    fk.csv("out/levels.csv", "t_s,H1,H2,H3,H4", [t, *h.T])
    json.dump(dict(dx=dx, cells=n, mesh_ok=fk.mesh_ok(), **r), open("out/info.json", "w"))

main(*map(float, sys.argv[1:]))
