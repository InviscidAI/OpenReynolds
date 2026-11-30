import sys, json, shutil, os
sys.path.insert(0, "..")
import foamkit as fk
grids = [json.load(open(f"../g{d}/out/info.json")) for d in sys.argv[1:]]
for d in sys.argv[1:]:
    for f in os.listdir(f"../g{d}/out"):
        if f.endswith(".csv"):
            shutil.copy(f"../g{d}/out/{f}", f"out/{f[:-4]}_{d}.csv")
fk.meta(cells=grids[-1]["cells"], grids=grids, mesh_ok=grids[-1]["mesh_ok"], solver_version="OpenFOAM v2512")
