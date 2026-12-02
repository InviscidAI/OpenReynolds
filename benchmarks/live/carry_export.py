"""The carry demo's solve, kept for a page that draws it itself.

`modal_isaacsim.carry` solves the tumbler and renders it in Isaac Sim. This keeps the
solve and drops the renderer: `liquid_solve.solve_carry` on a plain Warp image, once per
gripper acceleration, and for each run a uniform sample of the water's particles, every
frame, with the solver's own speed, beside the glass's travel and what the run measured.
A uniform sample keeps the spill in proportion: a run that loses 7% of its water loses
7% of the sample.

    MODAL_PROFILE=inviscid python -m modal run benchmarks/live/carry_export.py \\
        --accels 2.0,3.5,5.0 --radius 0.001

Writes `results/carry-export/carry-a<accel>-r<radius>.npz` and a `.json` of what the
solve emitted, the trace included. The npz holds `x` (frames, sample, 3) in metres from
the glass's starting axis, `speed` (frames, sample) in m/s, and per frame `t`, `mug_x`,
`a_cmd` and `out`, the count of all the run's particles outside the glass. The sample is
kept in particle order, which is the order of the fill and so of place: draw fewer from it
at random, never the first few.

Run 2026-12-02 at 2.0 mm (40,484 particles, 323.9 mL), L40S, about 160 s each:

    accel m/s2   spilled mL   highest water mm, at s   move ends s
       2.0          0.0          82.8, 0.147             0.497
       3.5         22.0         128.4, 0.533             0.344
       5.0         36.2         142.6, 0.333             0.283
"""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import modal

# Locally this file sits beside `modal_run.py`; in the container the repository is /repo.
sys.path[:0] = [str(Path(__file__).resolve().parent), "/repo/benchmarks/live"]
from modal_run import _gpu_name, image

RESULTS = Path(__file__).resolve().parent / "results" / "carry-export"

app = modal.App("openreynolds-carry-export")


@app.function(image=image, gpu="L40S", timeout=3600)
def solve(accel: float, radius: float, frames: int, sample: int) -> dict:
    sys.path[:0] = ["/repo", "/repo/benchmarks/live"]
    import liquid_solve
    import numpy as np

    out: dict = {"gpu": _gpu_name(), "accel": accel, "radius": radius, "frames": frames}

    def emit(key, value):
        out[key] = value
        if key != "trace":
            print(f"a={accel} {key}: {value}", flush=True)

    started = time.time()
    state = liquid_solve.solve_carry(emit, radius=radius, frames=frames, accel=accel)
    out["wall_seconds"] = round(time.time() - started, 1)
    x = state["x"]
    pick = np.sort(np.random.default_rng(0).choice(x.shape[1], min(sample, x.shape[1]),
                                                   replace=False))
    out["sample"] = len(pick)
    buf = io.BytesIO()
    np.savez_compressed(buf, x=x[:, pick], speed=state["speed"][:, pick], t=state["t"],
                        mug_x=state["mug_x"], a_cmd=state["a_cmd"], out=state["out"],
                        spacing=state["spacing"], slow=state["slow"])
    return {"result": out, "npz": buf.getvalue()}


@app.local_entrypoint()
def main(accels: str = "2.0,3.5,5.0", radius: float = 0.001, frames: int = 165,
         sample: int = 8000) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    runs = [(float(a), radius, frames, sample) for a in accels.split(",") if a.strip()]
    for got in solve.starmap(runs):
        r = got["result"]
        name = f"carry-a{r['accel']:.1f}-r{r['radius'] * 1e3:.1f}"
        (RESULTS / f"{name}.npz").write_bytes(got["npz"])
        (RESULTS / f"{name}.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8")
        print(f"{name}: {r.get('fluid_particles')} particles, spilled "
              f"{r.get('out_of_mug_final_ml')} mL, solver {r.get('solver_seconds')} s, "
              f"wall {r['wall_seconds']} s on {r['gpu']}")
