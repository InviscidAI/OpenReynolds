"""The solver half of the Isaac Sim demos: no Kit, no USD, no renderer.

Each `solve_*` advances its world, emits the numbers the demo publishes and returns the
state of every frame as arrays. `liquid_draw.py` draws those arrays and adds nothing to
them. The two halves are apart so that a picture can be looked at and redrawn without
paying for the solve again, and so that no number can come from a mesh.

`modal_isaacsim.py` runs both in one Isaac Sim process, on Kit's own Warp.
"""

from __future__ import annotations

import math
import time
import warnings
from typing import Any, Callable

import numpy as np

Emit = Callable[[str, Any], None]
State = dict[str, Any]

FPS = 30


def relax(world: Any, *, steps: int = 300, seconds: float = 0.35) -> None:
    """Bring a lattice of particles to rest without letting it explode.

    The fill puts every particle one spacing from its neighbours and from the wall's own
    particles, which the kernel sums to about 7% over the rest density. The constant-density
    solve corrects that in one step, and the velocity it needs to do so is
    `0.07 spacing / dt` -- 0.8 m/s in the mug -- which nothing then takes back. **The demos
    used to run that kick off for 0.6 s and call the result settled**: in the 4 mm mug run
    324 of the 498 particles counted as spilled had left before the hand moved, and in the
    5 mm tank the water filled to 50 mm was standing at 86 mm as froth.

    So the first `steps` discard the velocity after each step, which leaves the solver moving
    particles apart and no energy behind, and then `seconds` of damped motion lets the
    column find its hydrostatic pressure. Nothing here is drawn or measured.
    """
    for _ in range(steps):
        world.step()
        world.v.zero_()
    start = world.time
    keep = 0.98 ** (world.dt / 1.0e-4)
    while world.time - start < seconds:
        world.step()
        world.v.assign(world.v.numpy() * keep)


def _trapezoid(s: float, accel: float, ramp: float, travel: float):
    """Distance, velocity and acceleration `s` seconds into a trapezoidal move."""
    cruise = max(travel / (accel * ramp) - ramp, 0.0)
    if s <= 0.0:
        return 0.0, 0.0, 0.0
    if s < ramp:
        return 0.5 * accel * s * s, accel * s, accel
    x1, v1 = 0.5 * accel * ramp * ramp, accel * ramp
    s -= ramp
    if s < cruise:
        return x1 + v1 * s, v1, 0.0
    x2 = x1 + v1 * cruise
    s -= cruise
    if s < ramp:
        return x2 + v1 * s - 0.5 * accel * s * s, v1 - accel * s, -accel
    return x2 + v1 * ramp - 0.5 * accel * ramp * ramp, 0.0, 0.0


# -- a mug of water on a gripper --------------------------------------------------------

MUG = {"r_in": 0.042, "wall": 0.006, "height": 0.090, "base": 0.012, "sides": 48,
       "ramp": 0.14}


def solve_carry(emit: Emit, *, radius: float = 0.0007, frames: int = 150,
                accel: float = 3.5, travel: float = 0.10, fill: float = 0.058,
                settle: float = 0.25, slow: float = 5.0, device: str = "cuda:0") -> State:
    """The mug moved by a commanded acceleration. `modal_isaacsim._carry` has the case."""
    from openreynolds.live.sph import SphWorld
    from openreynolds.live.world import Domain

    r_in, wall, height, base = (MUG[k] for k in ("r_in", "wall", "height", "base"))
    sides, ramp = MUG["sides"], MUG["ramp"]
    # Wide enough that no drop reaches its edge in shot: `clamp_to_domain` stops it there.
    domain = Domain(origin=(0.0, 0.0, 0.0), size=(0.72, 0.56, 0.20), faces={"-z": "wall"})
    world = SphWorld(domain=domain, particle_radius=radius, fluid="water", device=device)
    cx, cy = 0.300, domain.size[1] / 2.0
    with warnings.catch_warnings():
        # The wrench on the mug is not read by anything here.
        warnings.simplefilter("ignore", RuntimeWarning)
        mug = world.add_body(position=(cx, cy, 0.0), label="mug")
        world.add_shape("cylinder", body=mug, position=(0.0, 0.0, base / 2.0),
                        scale=(r_in + wall, base / 2.0, 0.0))
        half = (r_in + wall) * math.tan(math.pi / sides) * 1.03
        for k in range(sides):
            ang = 2.0 * math.pi * k / sides
            mid = r_in + wall / 2.0
            world.add_shape(
                "box", body=mug,
                position=(mid * math.cos(ang), mid * math.sin(ang), (base + height) / 2.0),
                orientation=(0.0, 0.0, math.sin(ang / 2.0), math.cos(ang / 2.0)),
                scale=(wall / 2.0, half, (height - base) / 2.0))
    world.boundary_from_domain()
    # A disc of strips: a square box either misses the round bore's edge or puts its own
    # corners outside the wall.
    strips = np.arange(int(round(domain.size[1] / world.spacing))) * world.spacing \
        + 0.5 * world.spacing
    count = 0
    for y in strips:
        chord = r_in ** 2 - (y - cy) ** 2
        if chord > 0.0:
            count += world.fill_box(
                (cx - math.sqrt(chord), y - world.spacing / 4, base),
                (cx + math.sqrt(chord), y + world.spacing / 4, base + fill))
    emit("fluid_particles", int(count))
    emit("boundary_particles", int(world.n_boundary))
    emit("spacing_mm", round(world.spacing * 1e3, 3))
    emit("dt", float(world.dt))

    mark = time.time()
    relax(world)
    for _ in range(int(settle / world.dt)):
        world.step()
    emit("settle_solver_seconds", round(time.time() - mark, 1))
    settled = world.positions()
    speeds = np.linalg.norm(world.velocities(), axis=1)
    inside = np.hypot(settled[:, 0] - cx, settled[:, 1] - cy) < r_in
    emit("settled_speed_p95_mps", round(float(np.percentile(speeds, 95)), 4))
    emit("settled_density_error", {k: float(v) for k, v in world.density_error().items()})
    emit("out_of_mug_at_start", int((np.hypot(
        settled[:, 0] - cx, settled[:, 1] - cy) > r_in + wall).sum()))
    depth = 2.0 * float((settled[inside, 2] - base).mean())
    emit("still_depth_m", round(depth, 5))

    move_stop = 2.0 * ramp + max(travel / (accel * ramp) - ramp, 0.0)
    emit("move_seconds", round(move_stop, 4))
    emit("peak_speed_mps", round(accel * ramp, 4))
    lead = 0.04                      # the still mug, on screen before the hand moves
    stride = max(int(round(1.0 / (FPS * slow) / world.dt)), 1)
    emit("steps_per_frame", stride)
    emit("slow_motion", round(1.0 / (FPS * stride * world.dt), 2))
    emit("simulated_seconds", round(frames * stride * world.dt, 4))

    kept: State = {"x": [], "speed": [], "mug_x": [], "t": [], "a_cmd": [], "out": []}
    slosh, trace = [], []
    solver = 0.0
    t = -lead
    for step in range(frames * stride):
        x, v, a_cmd = _trapezoid(t, accel, ramp, travel)
        world.set_body_state(mug, position=(cx + x, cy, 0.0),
                             velocity=(v, 0.0, 0.0, 0.0, 0.0, 0.0))
        mark = time.time()
        world.step()
        solver += time.time() - mark
        t += float(world.dt)
        last = (step + 1) % stride == 0
        if step % 4 and not last:
            continue
        points = world.positions()
        rel = points - np.array([cx + x, cy, 0.0])
        r = np.hypot(rel[:, 0], rel[:, 1])
        held = r < r_in
        slosh.append((t, float(rel[held, 0].mean())))
        if not last:
            continue
        out = int((r > r_in + wall).sum())
        kept["x"].append((points - [cx, cy, 0.0]).astype(np.float32))
        # Row for row with `x`: the solver's own speed, which `carry_export` colours by.
        kept["speed"].append(np.linalg.norm(world.velocities(), axis=1).astype(np.float16))
        kept["mug_x"].append(x)
        kept["t"].append(t)
        kept["a_cmd"].append(a_cmd)
        kept["out"].append(out)
        trace.append({
            "t": round(t, 4), "a_cmd": round(a_cmd, 3), "mug_x_mm": round(x * 1e3, 2),
            "centroid_offset_mm": round(slosh[-1][1] * 1e3, 3),
            "surface_top_mm": round(float(points[:, 2].max()) * 1e3, 2),
            "surface_p999_mm": round(float(np.percentile(points[held, 2], 99.9)) * 1e3, 2),
            "out_of_mug": out})
    emit("trace", trace)
    emit("solver_seconds", round(solver, 1))
    emit("solver_mlups", round(frames * stride * world.n_fluid / solver / 1e6, 3))
    emit("stable", bool(world.stable()))
    emit("final_density_error", {k: float(v) for k, v in world.density_error().items()})

    swing = np.asarray(slosh)
    post = swing[swing[:, 0] > move_stop + 0.02]
    sig = post[:, 1] - post[:, 1].mean()
    cross = [post[i, 0] + (post[i + 1, 0] - post[i, 0]) * abs(sig[i])
             / max(abs(sig[i + 1] - sig[i]), 1e-30)
             for i in range(len(sig) - 1) if sig[i] * sig[i + 1] < 0]
    emit("zero_crossings_s", [round(float(c), 4) for c in cross])
    if len(cross) >= 3:
        emit("slosh_period_measured_s", round(float(2.0 * np.mean(np.diff(cross))), 4))
    k = 1.8412 / r_in
    emit("slosh_period_lamb_s",
         round(2.0 * math.pi / math.sqrt(9.81 * k * math.tanh(k * depth)), 4))
    emit("quasi_static_tilt_deg", round(math.degrees(math.atan(accel / 9.81)), 2))
    top = int(np.argmax([row["surface_p999_mm"] for row in trace]))
    emit("peak_surface_mm", trace[top]["surface_p999_mm"])
    emit("peak_surface_at_s", trace[top]["t"])
    emit("rim_height_mm", height * 1e3)
    emit("out_of_mug_final", trace[-1]["out_of_mug"])
    emit("out_of_mug_final_ml", round(trace[-1]["out_of_mug"] * world.spacing ** 3 * 1e6, 3))
    return {**{k: np.asarray(v) for k, v in kept.items()}, "spacing": world.spacing,
            "cy": 0.0, "accel": accel, "slow": 1.0 / (FPS * stride * world.dt)}


# -- a hull towed through a tank --------------------------------------------------------

TANK = (0.60, 0.20, 0.11)
WATERLINE = 0.050
HULL = {"length": 0.134, "beam": 0.044, "draft": 0.022, "freeboard": 0.020}


def wigley(x, z):
    """The Wigley hull's half breadth at `x` along it and `z` above the waterline.

    `B/2 (1 - (2x/L)^2)(1 - (z/T)^2)`, wall sided above the waterline: the towing tank's
    own analytic hull, so what is sampled and what is drawn are one formula.
    """
    along = 1.0 - (2.0 * np.asarray(x) / HULL["length"]) ** 2
    down = 1.0 - (np.minimum(z, 0.0) / HULL["draft"]) ** 2
    return 0.5 * HULL["beam"] * np.maximum(along, 0.0) * np.maximum(down, 0.0)


def solve_boat(emit: Emit, *, radius: float = 0.001, frames: int = 140,
               speed: float = 0.46, settle: float = 0.15, slow: float = 5.0,
               start_x: float = 0.115, ramp: float = 0.15,
               device: str = "cuda:0") -> State:
    """The driven hull. `modal_isaacsim._boat` has the case."""
    from openreynolds.live.sph import SphWorld
    from openreynolds.live.world import Domain

    domain = Domain(origin=(0.0, 0.0, 0.0), size=TANK,
                    faces={"-x": "wall", "+x": "wall", "-y": "wall", "+y": "wall",
                           "-z": "wall", "+z": "outlet"})
    world = SphWorld(domain=domain, particle_radius=radius, fluid="water", device=device)
    s = world.spacing
    cy = TANK[1] / 2.0
    hull = world.add_body(position=(start_x, cy, WATERLINE), label="hull")
    # One box to a row of lattice sites along x, so that the sites the solver keeps are
    # exactly the sites inside the Wigley surface. A box one site tall and wide is all
    # shell, which fills the hull.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # each ROW is one spacing thin
        for z in np.arange(s / 2, TANK[2], s) - WATERLINE:
            if not -HULL["draft"] < z < HULL["freeboard"]:
                continue
            for y in np.arange(s / 2, TANK[1], s) - cy:
                breadth = float(wigley(0.0, z))
                if abs(y) >= breadth:
                    continue
                reach = 0.5 * HULL["length"] * math.sqrt(1.0 - abs(y) / breadth)
                if reach > s:
                    world.add_shape("box", body=hull, position=(0.0, y, z),
                                    scale=(reach, 0.45 * s, 0.45 * s))
    world.boundary_from_domain()
    count = world.fill_below(WATERLINE)
    emit("fluid_particles", int(count))
    emit("boundary_particles", int(world.n_boundary))
    emit("spacing_mm", round(s * 1e3, 3))
    emit("dt", float(world.dt))
    displaced = 4.0 / 9.0 * HULL["length"] * HULL["beam"] * HULL["draft"]
    emit("displaced_volume_m3", displaced)
    weight = displaced * world.rho0 * 9.81
    emit("displaced_weight_N", weight)
    emit("froude", round(speed / math.sqrt(9.81 * HULL["length"]), 4))

    def command(t: float):
        if t <= 0.0:
            return start_x, 0.0
        if t < ramp:
            return start_x + 0.5 * speed / ramp * t * t, speed * t / ramp
        return start_x + 0.5 * speed * ramp + speed * (t - ramp), speed

    mark = time.time()
    relax(world, seconds=0.30)
    for _ in range(int(settle / world.dt)):
        world.step()
    settled = world.positions()
    emit("settle_solver_seconds", round(time.time() - mark, 1))
    still = float(np.percentile(settled[:, 2], 99))
    emit("still_waterline_m", round(still, 5))
    emit("settled_speed_p95_mps", round(float(np.percentile(
        np.linalg.norm(world.velocities(), axis=1), 95)), 4))
    emit("settled_density_error", {k: float(v) for k, v in world.density_error().items()})
    static = []
    for _ in range(80):
        world.step()
        static.append([float(v) for v in world.wrench(hull)[0]])
    static_f = np.asarray(static).mean(axis=0)
    emit("static_force_N", [round(float(v), 5) for v in static_f])
    emit("static_fz_over_displaced_weight", round(float(static_f[2] / weight), 4))

    stride = max(int(round(1.0 / (FPS * slow) / world.dt)), 1)
    emit("steps_per_frame", stride)
    emit("slow_motion", round(1.0 / (FPS * stride * world.dt), 2))
    emit("simulated_seconds", round(frames * stride * world.dt, 4))
    kept: State = {"x": [], "hull_x": [], "t": [], "u": [], "bow": []}
    trace = []
    solver = 0.0
    t = -0.03
    half = 0.5 * HULL["length"]
    for step in range(frames * stride):
        x, u = command(t)
        world.set_body_state(hull, position=(x, cy, WATERLINE),
                             velocity=(u, 0.0, 0.0, 0.0, 0.0, 0.0))
        mark = time.time()
        world.step()
        solver += time.time() - mark
        t += float(world.dt)
        if (step + 1) % stride:
            continue
        points = world.positions()
        ahead = points[np.abs(points[:, 0] - (x + half + 0.0175)) < 0.0275]
        bow = float(ahead[:, 2].max()) - still if len(ahead) else float("nan")
        force, _ = world.wrench(hull)
        kept["x"].append(points.astype(np.float32))
        kept["hull_x"].append(x)
        kept["t"].append(t)
        kept["u"].append(u)
        kept["bow"].append(bow)
        trace.append({
            "t": round(t, 4), "u_cmd": round(u, 4), "hull_x_m": round(x, 4),
            "bow_wave_mm": None if bow != bow else round(bow * 1e3, 2),
            "surface_top_mm": round(float(points[:, 2].max()) * 1e3, 2),
            "force_N": [round(float(v), 5) for v in force]})
    emit("trace", trace)
    emit("solver_seconds", round(solver, 1))
    emit("stable", bool(world.stable()))
    emit("final_density_error", {k: float(v) for k, v in world.density_error().items()})
    moving = [row for row in trace if row["u_cmd"] > 0.9 * speed
              and row["bow_wave_mm"] is not None]
    if moving:
        emit("bow_wave_mm_mean", round(float(np.mean([r["bow_wave_mm"] for r in moving])), 2))
        emit("bow_wave_mm_peak", max(r["bow_wave_mm"] for r in moving))
        emit("hull_force_N_mean", [round(float(v), 5) for v in np.mean(
            [r["force_N"] for r in moving], axis=0)])
    return {**{k: np.asarray(v) for k, v in kept.items()}, "spacing": s, "cy": cy,
            "still": still, "slow": 1.0 / (FPS * stride * world.dt)}


# -- a dam break ------------------------------------------------------------------------

DAM_TANK = (0.36, 0.16, 0.16)
DAM_COLUMN = (0.12, 0.16, 0.12)


def solve_dam(emit: Emit, *, radius: float = 0.0009, frames: int = 150, slow: float = 5.0,
              device: str = "cuda:0") -> State:
    """The dam break on the particle solver. `modal_isaacsim._freesurface_demo` has why.

    The column is brought to rest against a gate -- a static box where the released face
    is -- and the gate is then taken away between one step and the next, which is the ideal
    dam break and not a real gate's.
    """
    from openreynolds.live.sph import SphWorld
    from openreynolds.live.world import Domain

    def build(gate: bool):
        world = SphWorld(domain=Domain(origin=(0.0, 0.0, 0.0), size=DAM_TANK, faces="wall"),
                         particle_radius=radius, fluid="water", device=device)
        if gate:
            world.add_shape("box", position=(DAM_COLUMN[0] + 0.004, DAM_TANK[1] / 2,
                                             DAM_TANK[2] / 2),
                            scale=(0.004, DAM_TANK[1] / 2, DAM_TANK[2] / 2))
        world.boundary_from_domain()
        return world

    still = build(True)
    still.fill_box((0.0, 0.0, 0.0), DAM_COLUMN)
    mark = time.time()
    relax(still)
    emit("settle_solver_seconds", round(time.time() - mark, 1))
    emit("settled_density_error", {k: float(v) for k, v in still.density_error().items()})
    emit("settled_speed_p95_mps", round(float(np.percentile(
        np.linalg.norm(still.velocities(), axis=1), 95)), 4))

    world = build(False)
    # The settled column, at the settled positions, in a tank without the gate.
    world._fluid_x.append(still.positions().astype(np.float64))
    world._fluid_v.append(np.zeros((still.n_fluid, 3)))
    world._count()
    emit("fluid_particles", int(world.n_fluid))
    emit("boundary_particles", int(world.n_boundary))
    emit("spacing_mm", round(world.spacing * 1e3, 3))
    emit("dt", float(world.dt))
    emit("initial_water_volume_m3", world.n_fluid * world.spacing ** 3)
    stride = max(int(round(1.0 / (FPS * slow) / world.dt)), 1)
    emit("steps_per_frame", stride)
    emit("total_steps", stride * (frames - 1))
    emit("slow_motion", round(1.0 / (FPS * stride * world.dt), 2))
    emit("physical_seconds", round(stride * (frames - 1) * world.dt, 4))
    kept: State = {"x": [], "t": []}
    trace, solver = [], 0.0
    for frame in range(frames):
        if frame:                      # the first picture is the column at t = 0
            mark = time.time()
            for _ in range(stride):
                world.step()
            solver += time.time() - mark
        points = world.positions()
        kept["x"].append(points.astype(np.float32))
        kept["t"].append(frame * stride * world.dt)
        low = points[points[:, 2] < 3.0 * world.spacing]
        trace.append({"t": round(kept["t"][-1], 4),
                      "front_m": round(float(np.percentile(low[:, 0], 99.5)), 4),
                      "top_m": round(float(points[:, 2].max()), 4),
                      "speed_max_mps": round(float(np.linalg.norm(
                          world.velocities(), axis=1).max()), 3)})
    emit("trace", trace)
    emit("solver_seconds", round(solver, 1))
    emit("solver_mlups", round(stride * (frames - 1) * world.n_fluid / solver / 1e6, 3))
    emit("stable", bool(world.stable()))
    emit("final_density_error", {k: float(v) for k, v in world.density_error().items()})
    reach = [row["t"] for row in trace if row["front_m"] > DAM_TANK[0] - 0.005]
    emit("front_reaches_wall_s", reach[0] if reach else None)
    return {"x": np.asarray(kept["x"]), "t": np.asarray(kept["t"]), "spacing": world.spacing,
            "slow": 1.0 / (FPS * stride * world.dt)}


def solve_dam_lattice(emit: Emit, *, cells: int = 240, frames: int = 150, seconds: float = 1.0,
              device: str = "cuda:0") -> State:
    """The same column on the lattice free surface, which is frozen: still containers only."""
    import warp as wp
    from openreynolds.live.cases import _free_surface_world
    from openreynolds.live.freesurface import CELL_FLUID, CELL_INTERFACE

    fluid, scaling = _free_surface_world(
        cells=cells, size=DAM_TANK, depth=0.06, faces="wall", collision="trt",
        smagorinsky=0.0, device=device, gravity=9.81)
    fluid.initialise_column((0.0, 0.0, 0.0), DAM_COLUMN)
    emit("lattice_shape", list(fluid.shape))
    emit("dx", fluid.dx)
    emit("dt", scaling.dt)
    emit("initial_water_volume_m3", float(fluid.water_volume()))
    stride = max(int(round(seconds / scaling.dt / frames)), 1)
    emit("steps_per_frame", stride)
    emit("total_steps", stride * frames)
    emit("physical_seconds", round(stride * frames * scaling.dt, 4))
    kept: State = {"fill": [], "t": []}
    trace = []
    solver = 0.0
    for frame in range(frames):
        # The released column first: the first picture is the state at t = 0.
        if frame:
            mark = time.time()
            for _ in range(stride):
                fluid.step()
            wp.synchronize()
            solver += time.time() - mark
        # `fill` is stale in a cell that is now gas, so the flags say which to read:
        # `surface_height` counts the same two.
        flags = fluid._flags.numpy()
        fill = np.where((flags == CELL_FLUID) | (flags == CELL_INTERFACE),
                        fluid.fill.numpy(), 0.0)
        kept["fill"].append(np.clip(fill * 255.0 + 0.5, 0, 255).astype(np.uint8))
        kept["t"].append(frame * stride * scaling.dt)
        depth = fluid.surface_height(axis=2)
        trace.append({"t": round(kept["t"][-1], 4),
                      "wet_fraction": round(float(np.isfinite(depth).mean()), 4),
                      "max_depth_m": round(float(np.nanmax(depth)), 5),
                      "volume_m3": round(float(fluid.water_volume()), 9)})
    emit("trace", trace)
    emit("solver_seconds", round(solver, 1))
    emit("solver_mlups", round(
        stride * (frames - 1) * float(np.prod(fluid.shape)) / solver / 1e6, 1))
    emit("mass_drift", {k: float(v) for k, v in fluid.mass_drift().items()})
    emit("fluid_touching_gas", int(fluid.fluid_touching_gas()))
    emit("final_water_volume_m3", float(fluid.water_volume()))
    return {"fill": np.asarray(kept["fill"]), "t": np.asarray(kept["t"]), "dx": fluid.dx,
            "slow": 1.0 / (FPS * stride * scaling.dt)}


# -- a submarine ------------------------------------------------------------------------

SUB_DIAMETER = 0.01
SUB_FINENESS = 3.0               # half the straight section, in radii


def solve_submarine(emit: Emit, *, cells_per_d: int = 0, reynolds: float = 100.0,
                    frames: int = 150, device: str = "cuda:0") -> State:
    """The self-propelled hull. `modal_isaacsim._submarine` has the case and the argument."""
    import newton

    import warp as wp
    from openreynolds.live.couple import NewtonCoupling
    from openreynolds.live.units import Scaling
    from openreynolds.live.world import Domain, FluidWorld

    emit("newton_version", newton.__version__)

    # -- the hull and the water ----------------------------------------------------
    #
    # Every dimension and the scaling come from `cases.run_underwater`, which is the
    # validated setup: a 10 mm capsule in water at `u_lattice = 0.04`, the Reynolds
    # scaling built by `Scaling.for_reynolds` on the diameter. The fineness ratio of
    # 4 is that case's elongated hull, the one it reports rather than grades.
    diameter = SUB_DIAMETER
    radius = diameter / 2.0
    length_ratio = SUB_FINENESS
    half_height = length_ratio * radius
    # The resolution is chosen by the repository, not here. Asking for 16 cells per
    # diameter at Re 100 is **refused**, and rightly:
    #
    #   UnphysicalScaling: tau_plus is 0.51920, within 0.02 of the 1/2 at which the
    #   collision stops relaxing anything
    #
    # `cases._cells_for` exists because the first GPU run of the sphere case hit the
    # same wall at the same number, and its docstring says so. It returns 20 here.
    # A fixed resolution across a range of Reynolds numbers is the thing that has no
    # business being hard-coded, so `--cells-per-d` defaults to 0 meaning "ask".
    from openreynolds.live.cases import _cells_for

    cells_per_d = int(cells_per_d) if cells_per_d else _cells_for(reynolds, 0.04)
    emit("cells_per_d", cells_per_d)
    dx = diameter / cells_per_d
    scaling = Scaling.for_reynolds(dx, diameter, reynolds, "water",
                                   u_lattice=0.04, scheme="trt")
    speed_target = scaling.reference_velocity
    water = scaling.fluid

    # A box the submarine would leave in a couple of seconds, with the moving window
    # on so that it does not. `follow=0` re-centres the lattice on body 0 whenever it
    # has drifted past `follow_slack` of the box, which is exactly the case the
    # window is correct for: a body that swims in a straight line is not driven by
    # its own wake. `run_falling_sphere` records the case where that is false.
    # -- no moving window, and that is a measurement too --------------------------
    #
    # `follow=0` is the validated way to keep a travelling body in frame and it is
    # what `cases.run_underwater` and `run_falling_sphere` use. It did not survive
    # here, and the evidence is unambiguous. With `follow=0, follow_slack=0.15` and
    # the hull started 35 mm off centre, the window shifted once on the first step
    # and the voxelisation then **collapsed**: `solid_cells` went from 23,184 to a
    # range of 0 to 2,346, `world.wrench(0)` returned exactly 0.0 on every frame,
    # and the submarine accelerated in a perfect straight line at
    #
    #     measured dv per frame  3.756e-04 m/s
    #     T / m                  3.7545e-04 m/s
    #
    # which is a body in vacuum to four significant figures. The fluid was still
    # being solved; it simply had nothing in it.
    #
    # This is reported rather than worked around in `world.py`, which this file is
    # not allowed to touch. The workaround here is to not need the window: a domain
    # twice as long in x, the hull started a quarter of the way along, and nothing
    # shifting. That costs 15.4 M nodes instead of 7.7 M and buys a run where the
    # body stays voxelised from the first step to the last.
    size = (24.0 * diameter, 8.0 * diameter, 10.0 * diameter)
    domain = Domain(origin=(0.0, 0.0, 0.0), size=size,
                    faces={"-x": "outlet", "+x": "outlet", "-y": "slip",
                           "+y": "slip", "-z": "slip", "+z": "slip"})
    world = FluidWorld(domain=domain, dx=dx, fluid="water", scaling=scaling,
                       substeps=1, collision="trt", smagorinsky=0.0,
                       device=device, follow=None)
    emit("lattice_shape", list(world.shape))
    emit("nodes", int(world.nodes))
    emit("dx", world.dx)
    emit("dt", float(world.dt))

    # -- the Newton body -----------------------------------------------------------
    #
    # Neutrally buoyant on purpose: with the shape's density set to the water's,
    # `NewtonCoupling(buoyancy=True)` adds `rho V g` upward and Newton's gravity pulls
    # `rho_s V g` down, and they cancel to the precision of the voxelised volume. What
    # is left is thrust and fluid, which is what the measurement below needs.
    start = (3.0 * diameter, size[1] / 2.0, size[2] / 2.0)
    # A capsule's axis is its local z, which `cases.run_underwater` states and
    # measured; a quarter turn about y takes z to x so the hull lies along the
    # direction it swims.
    turn = wp.quat(0.0, math.sin(math.pi / 4.0), 0.0, math.cos(math.pi / 4.0))

    def build(density: float, gravity: float = -9.81):
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        # `add_body` already makes the free joint; do not add one.
        hull_body = builder.add_body(
            xform=wp.transform(wp.vec3(*start), wp.quat_identity()), label="hull")
        cfg = builder.default_shape_cfg.copy()
        cfg.density = density
        cfg.has_shape_collision = False
        builder.add_shape_capsule(
            hull_body, xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), turn),
            radius=radius, half_height=half_height, cfg=cfg)
        built = builder.finalize()
        # Gravity BEFORE the solver is constructed, not after. `SolverMuJoCo`
        # converts the Newton model into a MuJoCo model in its constructor, so a
        # `set_gravity` that lands afterwards updates one of them and not the other.
        # Doing it in the wrong order sent the hull to 59 m/s within 98 steps and to
        # 1e8 m by the next frame -- a divergence that looks like a coupling blow-up
        # and is a model the solver never saw.
        built.set_gravity((0.0, 0.0, gravity))
        engine = newton.solvers.SolverMuJoCo(
            built, disable_contacts=True, solver="newton",
            integrator="implicitfast", iterations=10)
        return built, engine

    # -- gravity and buoyancy are both OFF, and that is a measurement ------------
    #
    # The intent was a neutrally buoyant hull: give it the water's density so that
    # `m = rho_w * V`, keep `NewtonCoupling(buoyancy=True)` so D9's analytic
    # displaced-weight path is exercised, and let thrust and fluid do the rest. Two
    # runs measured why that cannot work at this scale.
    #
    # **Run one, density = rho_water.** The hull *rose* at 15 mm/s and climbed 130 mm
    # while travelling 6.5 mm forward. Newton takes the mass from the analytic
    # capsule, 2.87979e-6 m3; the coupling takes the displaced weight from the
    # voxelised hull, 23,184 cells of (0.5 mm)^3 = 2.898e-6 m3. They differ by
    # **0.632%**, and
    #
    #     weight                                2.8198e-05 N  =  5,104 x the thrust
    #     net buoyancy from that 0.632%         1.7801e-04 N  =     32 x the thrust
    #     volume error the thrust could absorb      0.0196%
    #
    # **Run two, density calibrated to the voxel count.** Setting the density so that
    # `m = rho_w * V_voxel` at the starting pose drove the residual from 1.78e-4 N to
    # **9.7e-10 N**, and it still did not hold, because the voxelisation is a
    # function of where the body sits relative to the grid. Measured over the run:
    #
    #     solid cells          22,992 to 23,192, a swing of 200
    #     buoyancy swing       2.4481e-04 N  =  **44 x the thrust**
    #
    # and the hull sank out of frame on the mean deficit.
    #
    # So neutral buoyancy here is the cancellation of two forces five thousand times
    # larger than the one the demo is about, to a precision the voxelisation is two
    # orders of magnitude short of. **A body that is neutrally buoyant by definition
    # has no net weight, and the exact way to say that is for neither force to
    # exist.** Gravity goes to zero and `buoyancy=False`, which is not an evasion: it
    # is numerically identical to the ideal being modelled and it removes a 44x noise
    # source from a measurement of a 5.5e-6 N force.
    #
    # **What this costs, said plainly: D9's buoyancy path is NOT exercised by this
    # demo.** `cases.run_underwater` and `run_falling_sphere` still cover it. What is
    # exercised here is the momentum-exchange wrench and the pose feedback, which is
    # what "two-way coupled" names and what the balance check below tests.
    #
    # The fix that would let a submarine float properly is in `couple.py` and is
    # written up in the notes: let the caller pass the displaced volume instead of
    # having it recounted from the voxels every step.
    model, engine = build(water.rho, gravity=0.0)
    world.initialise()
    link = NewtonCoupling(model, engine, world, dt=float(world.dt), buoyancy=False)
    emit("gravity", [0.0, 0.0, 0.0])
    emit("buoyancy_enabled", False)
    analytic = math.pi * radius * radius * 2.0 * half_height             + 4.0 / 3.0 * math.pi * radius ** 3
    emit("analytic_volume_m3", analytic)
    emit("hull_mass_kg", float(model.body_mass.numpy()[0]))
    # NOT `world.solid_cells(0)` here. `NewtonCoupling.__init__` does push the body
    # poses at construction as of `1096a13`, but pushing poses is not voxelising:
    # `solid_cells` reads `owner`, and `owner` is written by the voxelisation inside
    # `world.step()`. So before the first `link.step()` it reads 0 -- which is
    # precisely the reading that
    # `world.solid_cells`' own docstring warns means "a body too small for its
    # lattice", and a 10 mm capsule on a 0.5 mm lattice is nothing of the kind. The
    # real count is emitted after the first step below, where it is a diagnostic
    # rather than an artifact of when it was taken.
    emit("solid_cells_before_any_step", int(world.solid_cells(0)))

    volume = math.pi * radius * radius * 2.0 * half_height \
        + 4.0 / 3.0 * math.pi * radius ** 3
    area = math.pi * radius * radius
    emit("hull_volume_m3", volume)
    emit("frontal_area_m2", area)

    # The thrust that should hold the target Reynolds number, from a guessed Cd. It
    # is a guess and it does not have to be right: whatever speed it settles at is
    # measured, and the Cd reported below is computed from that speed and this
    # thrust, not from the guess.
    # 3.5, not 1.4. Run seven measured Cd near 5.8 at Re 43 for this fineness-4
    # hull, which is several times a sphere's and is the right way round at this
    # Reynolds number -- `cases.run_underwater` says the same of its elongated hull.
    # A thrust sized for Cd 1.4 therefore settled at Re 49 and was still climbing
    # after twelve seconds. This aims the terminal speed at Re 100.
    cd_guess = 3.5
    thrust = 0.5 * water.rho * speed_target ** 2 * area * cd_guess
    emit("thrust_N", thrust)
    emit("target_speed_mps", speed_target)

    # Long enough to actually reach terminal speed, which run six did not: it was
    # still accelerating linearly when the dive began, so its "cruise speed" was a
    # number from the middle of a ramp and its Cd of 3.9 was meaningless. With drag
    # working, `v_term = sqrt(2T / (rho A Cd))` is 11 to 13 mm/s for Cd between 0.8
    # and 1.2, and the time constant `m v / T` is about 6 s, so 9 s of settling is
    # about one and a half of them.
    settle = int(7.0 / float(world.dt))
    dive_start = int(settle * 0.72)
    dive_stop = dive_start + int(0.35 / float(world.dt))
    total = settle + int(3.5 / float(world.dt))
    stride = max(total // frames, 1)
    total = stride * frames
    emit("total_steps", total)
    emit("steps_per_frame", stride)
    emit("dive_window_steps", [dive_start, dive_stop])
    emit("simulated_seconds", round(total * float(world.dt), 3))

    joint_f = np.zeros(6, dtype=np.float32)
    axial: list = []
    trace: list = []
    kept: State = {k: [] for k in ("u", "pos", "quat", "speed", "vel", "t", "pitch")}
    PITCH_PULSE = 4.0e-7
    start_pos = np.asarray(start)
    solver_seconds = 0.0

    def body_pose():
        """Position and orientation of the hull, as numpy, from Newton's own state.

        `link.state` is the public accessor and is the state `step()` will read
        next, which is what matters after the coupling swaps `state_0` and
        `state_1` at the end of every step.
        """
        q = link.state.body_q.numpy()[0]
        return np.asarray(q[:3], dtype=float), np.asarray(q[3:7], dtype=float)

    def rotate(quat, vector):
        """Rotate `vector` by the (x, y, z, w) quaternion. Warp and Newton's order."""
        x, y, z, w = [float(v) for v in quat]
        u = np.array([x, y, z])
        return (vector * (w * w - u.dot(u)) + 2.0 * u * u.dot(vector)
                + 2.0 * w * np.cross(u, vector))

    for step in range(total):
        position, quat = body_pose()
        axis = rotate(quat, np.array([1.0, 0.0, 0.0]))
        joint_f[:] = 0.0
        joint_f[:3] = (axis * thrust).astype(np.float32)
        if dive_start <= step < dive_stop:
            # A short pitch-down pulse about the world y axis. The hull has no fins,
            # so nothing restores it: it keeps the attitude the pulse left it at and
            # the thrust, which follows the body axis, now has a downward component.
            # That is the dive, and it is driven entirely through Newton.
            # Positive about y pitches the nose DOWN: run six used -9.0e-7 and the
            # nose went UP through 90 degrees and the hull tumbled, which is both
            # the wrong sign and about six times too much. This is sized for roughly
            # twenty degrees.
            joint_f[4] = PITCH_PULSE
        link.control.joint_f.assign(joint_f)
        mark = time.time()
        link.step()
        solver_seconds += time.time() - mark
        if step % 4 == 0:
            # Every fourth step, not once a frame. The instantaneous wrench on a
            # body this small fluctuates hard -- run seven's per-frame samples of
            # |F_fluid| / (T - m a) ranged from 0.14 to 1.51 about a mean of 0.885
            # -- and one sample every 136 steps is not a measurement of a mean.
            # `cases.run_underwater` averages hundreds of samples for the same
            # reason.
            axial.append(float(world.wrench(0)[0][0]))
        if step == 0:
            emit("solid_cells", int(world.solid_cells(0)))
            emit("voxel_volume_m3", world.solid_cells(0) * world.dx ** 3)

        if (step + 1) % stride == 0:
            wp.synchronize()
            position, quat = body_pose()
            # `body_qd` is **linear first**, which Newton's own docstring states
            # and `isaac.py` records as checked by dropping a body and reading which
            # three components moved. This read was `[3:6]` first time round, which
            # would have reported the angular velocity as the swimming speed and put
            # a plausible-looking wrong number in every row of the table below.
            velocity = np.asarray(link.state.body_qd.numpy()[0][:3], dtype=float)
            spin = np.asarray(link.state.body_qd.numpy()[0][3:6], dtype=float)
            force, torque = world.wrench(0)
            # The water around the hull, at every other node: what the pictures are drawn from.
            u = world.fields()["u"]
            axes = [world.node_coordinates(n) for n in range(3)]
            low = position - np.array([9.0, 2.5, 3.2]) * diameter
            high = position + np.array([3.5, 2.5, 2.5]) * diameter
            first = [max(int(np.searchsorted(axes[n], low[n])), 0) for n in range(3)]
            # One shape for every frame, whatever the rounding at its edges.
            count = [int(round((high[n] - low[n]) / world.dx)) // 2 for n in range(3)]
            nose = rotate(quat, np.array([1.0, 0.0, 0.0]))
            kept["u"].append((first, (u[first[0]:first[0] + 2 * count[0]:2,
                                      first[1]:first[1] + 2 * count[1]:2,
                                      first[2]:first[2] + 2 * count[2]:2] * 1e3).astype(np.float16)))
            kept["pos"].append(position)
            kept["quat"].append(quat)
            kept["speed"].append(float(np.linalg.norm(velocity)))
            kept["vel"].append(velocity)
            kept["t"].append((step + 1) * float(world.dt))
            kept["pitch"].append(float(joint_f[4]))
            trace.append({
                "step": step + 1,
                "t": round((step + 1) * float(world.dt), 4),
                "pos": [round(float(v), 5) for v in position],
                "speed": round(float(np.linalg.norm(velocity)), 6),
                "u_x": round(float(velocity[0]), 6),
                "u_z": round(float(velocity[2]), 6),
                "nose_z": round(float(nose[2]), 4),
                "pitch_rate": round(float(spin[1]), 5),
                "fluid_fx": float(force[0]),
                "solid_cells": int(world.solid_cells(0)),
            })
    emit("trace", trace)
    emit("solver_seconds", round(solver_seconds, 1))
    if solver_seconds > 0:
        emit("solver_mlups",
             round(total * float(world.nodes) / solver_seconds / 1e6, 1))
    emit("window_shifts", int(world.shifts))
    # How much the voxelised volume moved about as the hull swam. This is the
    # residual the calibration above cannot remove: the lattice re-voxelises the
    # body at every new pose, and a cell gained or lost is 1.25e-10 m3 of displaced
    # water, which is 1.2e-6 N of buoyancy -- about a fifth of the thrust, per cell.
    cells = [row["solid_cells"] for row in trace]
    if cells:
        emit("solid_cells_range", [int(min(cells)), int(max(cells))])
        swing = (max(cells) - min(cells)) * world.dx ** 3 * water.rho * 9.81
        emit("buoyancy_swing_N", float(swing))
        emit("buoyancy_swing_over_thrust", round(float(swing / thrust), 3))

    # -- the numbers ---------------------------------------------------------------
    #
    # Measured over the stretch just before the dive, where the body is at terminal
    # speed and still swimming straight.
    cruise = [row for row in trace
              if 0.45 * dive_start <= row["step"] <= dive_start]
    if cruise:
        speed = float(np.mean([row["speed"] for row in cruise]))
        lo = int(len(axial) * 0.45 * dive_start / max(total, 1))
        hi = max(lo + 1, int(len(axial) * dive_start / max(total, 1)))
        fluid_fx = float(np.mean(axial[lo:hi])) if axial else 0.0
        emit("axial_samples", len(axial[lo:hi]))
        emit("axial_stddev_N", float(np.std(axial[lo:hi])) if axial else 0.0)
        emit("cruise_speed_mps", round(speed, 6))
        emit("cruise_reynolds", round(speed * diameter / water.nu, 2))
        emit("cd_from_thrust", round(2.0 * thrust
                                     / (water.rho * speed * speed * area), 4))
        emit("fluid_axial_force_N", fluid_fx)
        # The cross-check. At terminal speed the fluid must be pushing back with
        # exactly the thrust, and these two numbers come from different routes: one
        # from the body's kinematics through Newton, one from the populations
        # crossing the boundary links. A one-way coupling flies the submarine and
        # fails this.
        emit("thrust_over_fluid_force", round(abs(fluid_fx) / thrust, 4))
        emit("cd_from_fluid_wrench",
             round(2.0 * abs(fluid_fx) / (water.rho * speed * speed * area), 4))
    dived = [row for row in trace if row["step"] > dive_stop]
    if dived:
        emit("descent_rate_mps", round(float(np.mean(
            [row["u_z"] for row in dived])), 6))
        emit("final_nose_z", dived[-1]["nose_z"])
        emit("depth_change_m", round(dived[-1]["pos"][2] - trace[0]["pos"][2], 5))

    return {"u_mm_s": np.asarray([field for _, field in kept["u"]]),
            "low": np.asarray([[axes[n][first[n]] for n in range(3)] for first, _ in kept["u"]]),
            "pitch_of_u": world.dx * 2.0,
            **{k: np.asarray(kept[k]) for k in ("pos", "quat", "speed", "vel", "t", "pitch")},
            "radius": radius, "half_height": half_height, "start": start_pos,
            "thrust": thrust}
