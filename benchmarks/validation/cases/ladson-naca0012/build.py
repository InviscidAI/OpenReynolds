import sys
from pathlib import Path
import numpy as np
import tmr, afoil, foamkit as fk
RE, STEPS, ITERS = 6e6, (4, 2, 1), (2000, 3000, 3500)
ALPHA = (0, 4, 8, 10, 12, 14, 15, 16)

def patch(b, side, x, y):
    return np.where((side == "j0") & (np.hypot(x, y) < 3), "wall", "far").astype(object)

if len(sys.argv) > 1:
    root, al = Path(sys.argv[1]), float(sys.argv[2])
    m, U, p, w, rows, st = afoil.chain(root, f"a{al:g}", al, RE, STEPS, ITERS, 0.00052, patch)
    fk.csv(root / f"out/surface_a{al:g}.csv", "x_c,cp,cf,upper", [w["x"], w["cp"], w["cf"], w["upper"]])
    fk.csv(root / f"out/force_a{al:g}.csv", "alpha,cells,cl,cd,cl_earlier,cd_earlier,yplus_median,yplus_max", list(zip(*[(al,) + r for r in rows])))
    (root / f"out/status_a{al:g}.json").write_text(__import__("json").dumps(st))
else:
    root = Path(".").resolve()
    tmr.fan({f"a{a:g}": (root, a) for a in ALPHA})
    rows = [l for a in ALPHA for l in Path(f"out/force_a{a:g}.csv").read_text().splitlines()[1:]]
    Path("out/forces.csv").write_text(Path(f"out/force_a{ALPHA[0]:g}.csv").read_text().splitlines()[0] + "\n" + "\n".join(rows) + "\n")
    import json
    st = {f"a{a:g}": json.loads(Path(f"out/status_a{a:g}.json").read_text()) for a in ALPHA}
    for a in ALPHA:
        Path(f"out/force_a{a:g}.csv").unlink(); Path(f"out/status_a{a:g}.json").unlink()
    n = int(float(rows[-1].split(",")[1]))
    fk.meta(cells=n, runs=st, residuals=st["a10"]["residuals"], mesh_ok=st["a10"]["mesh_ok"], checkmesh_flags=st["a10"]["checkmesh_flags"], solver_version="OpenFOAM v2512")
