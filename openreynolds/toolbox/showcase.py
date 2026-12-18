#!/usr/bin/env python3
"""Pictures made to be shown, not just to be checked.

Everything else in this toolbox draws to answer a question -- is the mesh fit, did the
residuals fall, where is the wake -- and it draws accordingly: white background, default
colours, a scalar bar across the middle. That is right for a working render and wrong for
the one picture that ends up in a report, a post, or a case study. A study can be
excellent and still leave nothing anybody would look at twice.

So this is the other end. Same data, same case, no new solve: dark ground, lit surfaces,
a colour map chosen per quantity rather than per habit, and the three views that actually
show a flow --

- **vortices**    Q-criterion isosurface, coloured by speed. The one that reads as "this
                  is fluid dynamics" to somebody who does not read contour plots: tip
                  vortices off a propeller, the horseshoe round a sail, the shed street
                  behind a bluff body.
- **streamlines** tubes seeded upstream and integrated through the field, coloured by
                  speed. Shows where the flow goes, which a slice cannot.
- **surface**     the body itself under a surface field -- its pressure by default,
                  which is what a person recognises as the thing they uploaded, or its
                  wall shear under `--surface-field wallShearStress`, which is where the
                  skin friction is and the picture a drag number should be read beside.
- **slice**       a cut plane, styled the same way, for when the interior is the point.
- **section**     both at once: the body under a surface field, cut by one plane through
                  the flow around it. `surface` shows what the flow did to the object and
                  nothing about the flow; `slice` shows the flow and hides the object in
                  it. This is the one a 3D run was worth doing for, and it is viewed
                  off-axis on purpose -- face-on, the body sits in its own section and
                  the picture is a 2D one again.

and two ways to make them move, both of which work on a **steady** solution, because most
studies are steady and a still picture of a steady field is where the story usually stops:

- `--orbit N`     N frames of the camera swinging around the subject. The flow is fixed;
                  the eye moves. This is what makes a 3D result legible as 3D.
- `--sweep N`     N frames of a slice plane travelling through the domain.
- `--flythrough N`  the same N frames of a scene, on a camera path rather than a circle,
                  behind a title card. An orbit is one shot at one distance from one
                  height: it reads as a turntable. This establishes the subject wide and
                  high, descends and closes on it, passes it, and climbs back out, with
                  the timing eased so the camera starts and stops at rest. The path is
                  `flight_path`, which is a list of camera stations and nothing else, so
                  what the camera does is readable and checkable without rendering a
                  frame.

There is no soundtrack, and `--flythrough` does not offer one. The image carries no
audio beyond the encoder imageio bundles, nothing in a finished case is a sound, and
the one thing here that does write a `.wav` -- `acoustics.py`, from a real pressure
history -- is a measurement rather than a score. Adding a dependency to generate music
is the wrong trade for a repository whose rendering stack is deliberately this small,
and a synthesised drone over a flow field would be invented content in a file whose
whole point is that the picture carries the data. So: camera path and titles, no audio.

Frames land in `<out>/<name>_frames/` with a `frames.json` beside them, which is the
contract `openreynolds video` and the harness's `Gallery` already read -- so the encoding
happens on the user's machine, where there is an encoder, and this image stays free of
one. Nothing here imports imageio or shells out to ffmpeg.

    python3 showcase.py /work/case --scene vortices
    python3 showcase.py /work/case --scene vortices --orbit 72 --fps 20
    python3 showcase.py /work/case --scene streamlines --seed-plane inlet
    python3 showcase.py /work/case --scene surface --patch hull
    python3 showcase.py /work/case --scene surface --surface-field wallShearStress
    python3 showcase.py /work/case --scene section --flythrough 160 --fps 24
    python3 showcase.py /work/case --all            # one of each, plus an orbit

It degrades rather than fails: a scene that cannot be built says why and the others still
run, because half a gallery is worth more than a traceback.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pyvista as pv

pv.OFF_SCREEN = True


def plain_text() -> None:
    """Labels drawn with FreeType, never MathText: a `|U|` colour bar sent there starts
    VTK's embedded interpreter, which takes over `sys.stdout` for the rest of the run.
    See `results.plain_text`."""
    import vtkmodules.vtkRenderingFreeType  # noqa: F401  (registers the text renderer)
    from vtkmodules.vtkRenderingCore import vtkTextRenderer

    renderer = vtkTextRenderer.GetInstance()
    if renderer is not None:
        renderer.SetDefaultBackend(vtkTextRenderer.FreeType)


plain_text()

BACKGROUND = "#0b0e12"
"""Near-black with a little blue in it. A pure black ground makes an isosurface look
cut out; this one lets the edges sit."""

MAPS = {
    "speed": "turbo",
    "p": "coolwarm",
    "T": "inferno",
    "vorticity": "plasma",
    "wallShearStress": "magma",
}
"""Colour map per quantity rather than one default everywhere. Speed reads best on a
full-range map, pressure wants a diverging one because it has a meaningful zero, and
temperature reads as heat on inferno to anybody who has seen a thermal camera. A wall
shear *magnitude* cannot be negative, so it gets a sequential map: a diverging one
would centre the picture on a value the quantity never takes."""

BARS = {
    "p": "pressure  p/rho  m2/s2",
    "wallShearStress": "wall shear  |tau|/rho  m2/s2",
}
"""What the bar under a surface field says. OpenFOAM's incompressible `p` and
`wallShearStress` are both divided by density, which a reader has to know and cannot
see in the picture. A field not named here is labelled with its own name."""

WINDOW = (1600, 1000)
FRAME_WINDOW = (1100, 720)
"""Frames are smaller than stills: an orbit is sixty of them and they become one file."""


# -- reading the case ------------------------------------------------------------------


def open_case(case: Path, time: float | None):
    """The case at one time, plus what times it has. Reconstructed data only.

    A decomposed case that has not been reconstructed reports a single time of zero, so
    a picture drawn from it is the initial condition with a confident label on it -- the
    same trap `web_mesh.py` had. If that is what we find and `processor0` exists, say so
    rather than drawing it."""
    foam = case / f"{case.name}.foam"
    if not foam.exists():
        foam.write_text("")
    reader = pv.OpenFOAMReader(str(foam))
    reader.cell_to_point_creation = True
    times = [float(t) for t in reader.time_values]
    if (case / "processor0").is_dir() and (not times or times == [0.0]):
        raise SystemExit(
            "this case is decomposed and not reconstructed: the only time available is 0, "
            "which is the initial condition. Run reconstructPar first."
        )
    chosen = times[-1] if times else 0.0
    if time is not None and times:
        chosen = min(times, key=lambda t: abs(t - time))
    if times:
        reader.set_active_time_value(chosen)
    return reader, reader.read(), chosen, times


def internal(block):
    """The internalMesh, whatever nesting this case produced."""
    if isinstance(block, pv.MultiBlock):
        keys = block.keys() or []
        if "internalMesh" in keys:
            return block["internalMesh"]
        for item in block:
            if item is None:
                continue
            found = internal(item)
            if found is not None:
                return found
        return None
    return block


def patches(block) -> dict:
    """`{patch name: surface}` for every boundary patch the reader exposed."""
    out: dict = {}

    def walk(node, name=""):
        if isinstance(node, pv.MultiBlock):
            for key in node.keys() or []:
                try:
                    walk(node[key], key)
                except (KeyError, TypeError):
                    continue
        elif node is not None and getattr(node, "n_cells", 0):
            out.setdefault(name, node)

    if isinstance(block, pv.MultiBlock) and "boundary" in (block.keys() or []):
        walk(block["boundary"])
    return out


def _merge_patches(pool: dict):
    """Several patches as one surface, so a body split into parts is still a body.

    Welded afterwards, which is not tidiness. Each patch carries its own copy of the
    points along its border with the next one, so an unwelded merge of the OpenFOAM
    motorBike's 67 patches reports 146,099 open edges on a surface that is in fact
    closed -- 75 open edges once the duplicates are fused. Smooth shading then has no
    shared point to average a normal across, so it shades each patch as an island and
    the body renders faceted along every border."""
    surfaces = list(pool.values())
    merged = surfaces[0].copy()
    if len(surfaces) > 1:
        merged = merged.merge(surfaces[1:], merge_points=False)
    try:
        return merged.clean(tolerance=1e-6)
    except Exception:  # noqa: BLE001 - a surface that will not clean is still drawable
        return merged


def _common_name(names) -> str:
    """What the parts of one body are all called, if they agree on a prefix."""
    shortest = min(names, key=len)
    for cut in range(len(shortest), 2, -1):
        head = shortest[:cut]
        if all(n.startswith(head) for n in names):
            return head.rstrip("_-.: ")
    return ""


def body_patch(block, wanted: str | None):
    """The thing the study is about, as one surface.

    Named if named -- exactly, or as a prefix, so `--patch motorBike` takes every
    `motorBike_*` part.

    Otherwise every patch that is not obviously part of the domain box, **merged**. The
    earlier rule took the *smallest* such patch, on the reasoning that the object is
    small and the tunnel is large. That holds only when the object arrives as one patch,
    and a body that came from CAD does not: the OpenFOAM motorBike is 67 patches, and the
    smallest of them is a six-cell instrument dial. So `surface` drew a dial under its
    pressure field, and `vortices` framed its camera on one -- silently, because a
    six-cell patch is a perfectly valid surface. Merging is a no-op when there is one
    candidate and the fix when there are sixty-seven."""
    found = patches(block)
    if not found:
        return None, ""
    if wanted:
        for name, surface in found.items():
            if name.lower() == wanted.lower():
                return surface, name
        group = {n: s for n, s in found.items() if n.lower().startswith(wanted.lower())}
        if group:
            return _merge_patches(group), f"{wanted}* ({len(group)} patches)"
        raise SystemExit(f"no patch called {wanted!r}; this case has: {', '.join(sorted(found))}")
    box = ("inlet", "outlet", "top", "bottom", "side", "front", "back", "wall",
           "frontandback", "symmetry", "farfield", "atmosphere", "upperwall", "lowerwall")
    candidates = {n: s for n, s in found.items()
                  if not any(word in n.lower() for word in box)}
    pool = candidates or found
    if len(pool) == 1:
        name = next(iter(pool))
        return pool[name], name
    shared = _common_name(list(pool))
    return _merge_patches(pool), (f"{shared}* ({len(pool)} patches)" if shared
                                  else f"{len(pool)} patches")


def surface_scalars(surface, field: str):
    """`(surface, array name)` for colouring a patch by `field`; the name is `""` if
    the patch does not carry it.

    Two things the hard-coded `p` never had to do. A patch may carry the field on its
    faces rather than its points, which shades flat per face rather than across it. And
    a wall map of a *vector* field -- `wallShearStress`, the one a study wants beside
    pressure, and which until now this file could only read as a line along a patch --
    has no single number per point until the magnitude is taken. It is taken here, and
    the array is named `|wallShearStress|` so the picture says which number it is.
    """
    if field and field not in surface.point_data and field in surface.cell_data:
        surface = surface.cell_data_to_point_data()
    if not field or field not in surface.point_data:
        return surface, ""
    values = np.asarray(surface.point_data[field])
    if values.ndim > 1 and values.shape[1] > 1:
        name = f"|{field}|"
        surface[name] = np.linalg.norm(values, axis=1)
        return surface, name
    return surface, field


def speed_of(mesh):
    """`|U|` as a point array, added if it is not there. Returns the array name."""
    for key in ("U", "u"):
        if key in mesh.point_data:
            data = np.asarray(mesh.point_data[key])
            if data.ndim > 1 and data.shape[1] >= 3:
                mesh["speed"] = np.linalg.norm(data[:, :3], axis=1)
                return "speed"
    for key in ("U", "u"):
        if key in mesh.cell_data:
            mesh = mesh.cell_data_to_point_data()
            return speed_of(mesh)
    return ""


# -- the look --------------------------------------------------------------------------


def stage(size=WINDOW) -> pv.Plotter:
    """A plotter dressed for showing rather than for checking."""
    plotter = pv.Plotter(off_screen=True, window_size=list(size), lighting="three lights")
    plotter.set_background(BACKGROUND)
    plotter.enable_anti_aliasing("ssaa")
    return plotter


BAR_FULL = (0.31, 0.38)
BAR_LEFT = (0.07, 0.38)
BAR_RIGHT = (0.55, 0.38)
"""Where a colour bar sits along the bottom. One quantity takes the middle; a scene that
shows two gives them one each, because two bars in the same place is one bar with the
wrong numbers under it."""


_BAR_KEYS: dict[str, str] = {}


def _bar_key(scalars: str) -> str:
    """A blank-looking bar title that is nevertheless unique per quantity.

    VTK keys scalar bars by their title, so two bars titled `" "` are one bar: a scene
    drawing two quantities got a single bar showing the first one's range, sitting under
    both labels. The title still has to *look* empty -- see the note below on why -- so
    the quantities are told apart by how much whitespace they get. Assigned in order of
    first use rather than hashed, because `hash` on a string is salted per process and a
    frame sequence must not depend on which process drew it."""
    if scalars not in _BAR_KEYS:
        _BAR_KEYS[scalars] = " " * (len(_BAR_KEYS) + 1)
    return _BAR_KEYS[scalars]


def coloured(plotter, mesh, scalars: str | None, cmap: str, bar: str = "",
             bar_at=BAR_FULL, **kw):
    """Add a mesh coloured by a named array, with its colour bar made in the same call.

    Both halves of this are the fix for one bug. A streamtube inherits every array the
    field had, and its *active* scalars are whichever OpenFOAM left active -- `p` here --
    so the array has to be named and made active explicitly. And the bar has to be built
    by the same `add_mesh` that owns the colours: added separately it binds to whatever
    mapper it likes, which produced a picture correctly coloured by speed under a bar
    labelled "speed m/s" reading -20.3 to 10.9, for a flow whose fastest point is 3.27.
    A speed cannot be negative, which is the only reason anyone noticed.
    """
    if not (scalars and scalars in mesh.point_data):
        return plotter.add_mesh(mesh, show_scalar_bar=False, **kw)
    # Strip every other array off first. Naming the scalars and setting them active was
    # not enough: a streamtube arrives carrying U, k, nut, omega, p, yPlus, Vorticity and
    # more, and the colour bar kept binding to `p` -- the picture was coloured correctly
    # by speed and captioned "speed m/s" over a bar reading -20.3 to 10.9, for a flow
    # whose fastest point is 3.27 m/s. With one array present there is nothing else for
    # anything to bind to.
    values = np.asarray(mesh.point_data[scalars]).copy()
    mesh.clear_data()
    mesh[scalars] = values
    mesh.set_active_scalars(scalars)
    if not bar:
        return plotter.add_mesh(mesh, scalars=scalars, cmap=cmap,
                                show_scalar_bar=False, **kw)
    bar_x, bar_w = bar_at
    kw.setdefault("clim", [float(np.nanmin(values)), float(np.nanmax(values))])
    actor = plotter.add_mesh(
        mesh, scalars=scalars, cmap=cmap, show_scalar_bar=True,
        scalar_bar_args=dict(
            title=_bar_key(scalars),
            vertical=False, position_x=bar_x, position_y=0.045,
            width=bar_w, height=0.030, label_font_size=12,
            color="#dfe6ec", n_labels=5, fmt="%.3g",
        ), **kw)
    # The bar carries no title of its own: VTK lays a horizontal bar's title across its
    # own tick labels at these proportions. The quantity is named just above instead.
    plotter.add_text(bar, position=(bar_x, 0.088), viewport=True,
                     font_size=10, color="#8fa0ad")
    return actor


def caption(plotter, text: str, sub: str = "") -> None:
    plotter.add_text(text, position=(0.032, 0.925), viewport=True,
                     font_size=15, color="#f2f6f9")
    if sub:
        plotter.add_text(sub, position=(0.032, 0.888), viewport=True,
                         font_size=10, color="#8fa0ad")


def save(plotter: pv.Plotter, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    plotter.screenshot(str(out))
    plotter.close()
    return out


# -- the scenes ------------------------------------------------------------------------


RESAMPLE_BUDGET = 6_000_000
"""Points in the uniform grid a field is resampled onto before it is contoured.

This changes how the field is *drawn*, not what is in it. Marching cubes on a coarse
unstructured mesh produces facets the size of the cells -- a propeller's tip vortex came
out as a handful of chunky polygons, which reads as a broken renderer rather than as a
coarse solve. Interpolating the same field onto a fine regular lattice first and
contouring that gives a smooth surface of the same data.

It adds no information and it is not allowed to pretend otherwise: a resampled figure
says so in its caption. What it removes is an artefact of the *discretisation of the
picture*, which is not physics and should not be in the picture."""


def refined(mesh, budget: int = RESAMPLE_BUDGET):
    """The field on a uniform grid whose spacing follows the domain's own proportions.

    One spacing for all three axes, chosen so the whole box lands near `budget` points.
    A fixed count per axis would give a propeller -- 43 mm x 254 mm x 12 mm -- a lattice
    twenty times finer across the blade than along it."""
    lo = np.array(mesh.bounds[::2]); hi = np.array(mesh.bounds[1::2])
    span = np.maximum(hi - lo, 1e-12)
    step = float((span.prod() / max(budget, 1)) ** (1.0 / 3.0))
    dims = np.maximum(2, (span / step).astype(int) + 1)
    grid = pv.ImageData(dimensions=tuple(int(d) for d in dims),
                        spacing=(step, step, step), origin=tuple(lo))
    return grid.sample(mesh), int(np.prod(dims))


def smoothed(surface, iterations: int = 24):
    """Taubin smoothing: takes the stair-steps off an isosurface without shrinking it.

    Laplacian smoothing would also work and would slowly deflate the structure, which on
    a vortex core is exactly the dimension being looked at."""
    if surface.n_points == 0 or iterations <= 0:
        return surface
    try:
        return surface.smooth_taubin(n_iter=iterations, pass_band=0.05)
    except Exception:  # noqa: BLE001 - an older VTK; the unsmoothed surface is still true
        return surface


def q_field(mesh):
    """Q-criterion as a point array, or None if the velocity gradient cannot be had."""
    name = "U" if "U" in mesh.point_data else ("u" if "u" in mesh.point_data else "")
    if not name:
        return None
    try:
        derived = mesh.compute_derivative(scalars=name, qcriterion=True)
    except Exception:  # noqa: BLE001 - an older VTK, or a mesh it will not differentiate
        return None
    key = next((k for k in derived.point_data.keys() if "qcrit" in k.lower()), "")
    if not key:
        return None
    mesh["Q"] = np.asarray(derived.point_data[key])
    return mesh


def q_level(mesh, fraction: float) -> float:
    """Where to put the isosurface.

    A Q-criterion level has no natural value -- it is a threshold on a quantity whose
    scale is set by the flow -- so it is chosen as a high percentile of the positive
    values in this field. Too low and the whole domain fills with noise; too high and
    the picture is empty. The percentile is the knob worth exposing, not the raw level."""
    q = np.asarray(mesh["Q"])
    positive = q[q > 0]
    if positive.size == 0:
        return 0.0
    return float(np.percentile(positive, fraction))


def add_body(plotter, context) -> None:
    """The object, in the picture, behind whatever the scene is about.

    A Q-criterion isosurface floating in black space is not a picture of anything: the
    structures only mean something next to the thing that shed them, and without a body
    the camera has nothing sensible to frame on either."""
    if context is None:
        return
    # Stripped of its arrays before it goes in. The hull arrives carrying `p`, and even
    # added with a flat colour and no bar of its own it was what the scene's colour bar
    # bound to -- so a streamline picture coloured by speed carried a bar showing the
    # hull's pressure range. It is drawn as a solid object; it needs no data at all.
    body = context.copy()
    body.clear_data()
    plotter.add_mesh(body, color="#5a6672", smooth_shading=True,
                     specular=0.12, specular_power=8, show_scalar_bar=False)


def scene_vortices(mesh, out: Path, title: str, percentile: float = 99.0,
                   frames: int = 0, fps: float = 20.0, sweep: int = 0,
                   context=None, refine: int = 0, smooth: int = 24,
                   fly: int = 0, card: tuple[str, str] = ("", "")) -> list[Path]:
    """Q-criterion isosurface, coloured by speed, with the body behind it."""
    note = ""
    if q_field(mesh) is None:
        print("  vortices: no velocity gradient available in this case")
        return []
    # The threshold comes from the ORIGINAL cells and the resampling only changes how
    # the surface at that threshold is drawn. Taking the percentile on the resampled
    # field instead moves the threshold: the uniform grid fills the far field with
    # points where Q is ~0, which drags the distribution down -- on the propeller the
    # 96th percentile fell from 7,170 to 37.6 and the isosurface grew until it swallowed
    # the camera. Same number, smoother picture, is the whole point.
    level = q_level(mesh, percentile)
    if refine:
        mesh, points = refined(mesh, refine)
        if q_field(mesh) is None:
            print("  vortices: the resampled grid carries no velocity to differentiate")
            return []
        note = f"; field resampled to a {points:,}-point uniform grid for rendering"
    if level <= 0:
        print("  vortices: no positive Q anywhere -- nothing is rotating in this field")
        return []
    surface = smoothed(mesh.contour(isosurfaces=[level], scalars="Q"), smooth)
    if surface.n_points == 0:
        print(f"  vortices: the isosurface at Q={level:.4g} is empty; try a lower --percentile")
        return []
    speed = speed_of(mesh)
    if speed:
        surface = surface.sample(mesh)

    def draw(plotter):
        add_body(plotter, context)
        coloured(plotter, surface, speed, MAPS["speed"], bar="speed  m/s",
                 smooth_shading=True, specular=0.35, specular_power=18,
                 **({} if speed else {"color": "#7fd4ff"}))
        caption(plotter, title, f"Q-criterion isosurface at the {percentile:g}th percentile"
                                f" of positive Q  (Q = {level:.3g} s^-2){note}")

    # Framed on the body, not the isosurface: at a high percentile the surface is a few
    # scattered fragments and framing on those points the camera at empty space.
    return _still_or_frames(draw, context if context is not None else surface,
                            out, "vortices", frames, fps, sweep, mesh,
                            fly=fly, card=card)


def scene_streamlines(mesh, out: Path, title: str, count: int = 900,
                      frames: int = 0, fps: float = 20.0, context=None,
                      fly: int = 0, card: tuple[str, str] = ("", "")) -> list[Path]:
    """Streamtubes seeded across the inflow, coloured by speed."""
    speed = speed_of(mesh)
    vectors = "U" if "U" in mesh.point_data else ("u" if "u" in mesh.point_data else "")
    if not vectors:
        print("  streamlines: no velocity field on the points")
        return []
    lo, hi = np.array(mesh.bounds[::2]), np.array(mesh.bounds[1::2])
    span = hi - lo
    # Seed on a disc a little inside the inlet face, sized to the cross-section: seeding
    # on the face itself puts half the seeds in the boundary cell and they go nowhere.
    centre = (lo + hi) / 2.0
    centre[0] = lo[0] + 0.04 * span[0]
    # Seeded to the size of the BODY, not the domain. A disc spanning the whole
    # cross-section puts most of its seeds in undisturbed freestream, and they integrate
    # into a solid curtain of straight parallel tubes at one colour -- 1200 of them
    # filling the frame and hiding the hull behind them. What is worth seeing is the
    # flow that goes near the thing, so the disc is a little wider than the thing.
    if context is not None:
        blo = np.array(context.bounds[::2]); bhi = np.array(context.bounds[1::2])
        radius = 1.7 * 0.5 * max(float((bhi - blo)[1]), float((bhi - blo)[2]))
        centre[1], centre[2] = ((blo + bhi) / 2.0)[1], ((blo + bhi) / 2.0)[2]
    else:
        radius = 0.42 * max(span[1], span[2])
    common = dict(vectors=vectors, source_center=tuple(centre),
                  source_radius=float(radius),
                  n_points=count, integration_direction="forward")
    reach = float(4.0 * span[0])
    lines = None
    # pyvista renamed this between versions -- `max_time` up to 0.47, `max_length` from
    # 0.48, and the old name raises rather than warning. The image's pyvista is not this
    # script's to choose, so try the current name and fall back to the old one.
    for key in ("max_length", "max_time"):
        try:
            lines = mesh.streamlines(**common, **{key: reach})
            break
        except TypeError:
            continue
        except Exception as exc:  # noqa: BLE001
            if "deprecat" in str(exc).lower():
                continue
            print(f"  streamlines: could not integrate ({type(exc).__name__}: {exc})")
            return []
    if lines is None:
        print("  streamlines: this pyvista accepts neither max_length nor max_time")
        return []
    if lines.n_points == 0:
        print("  streamlines: nothing integrated -- the seeds may be outside the mesh")
        return []
    tubes = lines.tube(radius=float(0.0016 * max(span)))

    def draw(plotter):
        add_body(plotter, context)
        coloured(plotter, tubes, speed, MAPS["speed"], bar="speed  m/s",
                 smooth_shading=True)
        caption(plotter, title, f"{count} streamlines seeded across the inflow")

    return _still_or_frames(draw, context if context is not None else tubes,
                            out, "streamlines", frames, fps, 0, mesh,
                            fly=fly, card=card)


def scene_surface(block, out: Path, title: str, patch: str | None,
                  frames: int = 0, fps: float = 20.0,
                  surface_field: str = "p",
                  fly: int = 0, card: tuple[str, str] = ("", "")) -> list[Path]:
    """The body under a surface field -- its pressure by default, or its wall shear.

    The field was `p`, written in three places and settable from nowhere, on a script
    whose own `--surface-field` already existed for `--scene section`. So a study that
    wanted the wall shear map could get the number along one line of a patch out of
    `reattach.py` and no picture of it anywhere. Same flag, same default, so every
    existing call draws exactly the picture it drew.
    """
    surface, name = body_patch(block, patch)
    if surface is None:
        print("  surface: this case exposes no boundary patches")
        return []
    surface, field = surface_scalars(surface, surface_field)
    if not field:
        print(f"  surface: patch '{name}' carries no {surface_field!r}; drawing it plain")

    def draw(plotter):
        coloured(plotter, surface, field, MAPS.get(surface_field, "viridis"),
                 bar=BARS.get(surface_field, field) if field else "",
                 smooth_shading=True, specular=0.4, specular_power=25,
                 **({} if field else {"color": "#c3ccd6"}))
        caption(plotter, title, f"patch '{name}', {surface.n_cells:,} faces")

    return _still_or_frames(draw, surface, out, "surface", frames, fps, 0, None,
                            fly=fly, card=card)


def _around(bounds, pad: float):
    """A box around the body: `pad` body-lengths of room, and more of it downstream
    because the wake is the half worth seeing."""
    lo = np.array(bounds[::2], dtype=float)
    hi = np.array(bounds[1::2], dtype=float)
    length = float(np.max(hi - lo))
    out = []
    for i in range(3):
        back = pad * (2.0 if i == 0 else 1.0)
        out += [lo[i] - pad * length, hi[i] + back * length]
    return out


def _trimmed(values, low: float = 1.0, high: float = 99.0):
    """Limits that ignore the outliers. A stagnation point and one bad cell set a range
    that leaves everything else the same colour."""
    finite = np.asarray(values)[np.isfinite(values)]
    if finite.size == 0:
        return None
    return [float(np.percentile(finite, low)), float(np.percentile(finite, high))]


def scene_section(block, mesh, out: Path, title: str, *, patch: str | None = None,
                  surface_field: str = "p", field: str = "speed", normal: str = "y",
                  cmap: str = "", surface_cmap: str = "", pad: float = 0.45,
                  frames: int = 0, fps: float = 20.0,
                  fly: int = 0, card: tuple[str, str] = ("", "")) -> list[Path]:
    """The body under a surface field, cut by one plane through the flow around it.

    The two scenes either side of this one each answer half a question. `surface` shows
    what the flow did *to* the object and nothing about the flow; `slice` shows the flow
    and hides the object in it, so a room or a car arrives as a coloured rectangle. Put
    together they are the picture a 3D run was worth doing for -- and a study that can
    only produce the cut plane has spent a 3D solve to draw something a 2D one would
    have drawn.

    Deliberately *not* viewed down the plane normal. Face-on, the body sits exactly in
    its own section and the result looks like the 2D picture again; the camera is set
    off-axis so the surface field reads as a surface and the plane reads as a plane.
    """
    body, name = body_patch(block, patch)
    if body is None:
        print("  section: this case exposes no boundary patches, so there is no body to cut")
        return []
    speed = speed_of(mesh)
    scalars = speed if field in ("speed", "U", "u") else field
    if scalars not in mesh.point_data:
        print(f"  section: no field called {field!r}; this case has "
              f"{', '.join(sorted(mesh.point_data.keys()))}")
        return []

    axis = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[normal]
    cut = mesh.slice(normal=axis, origin=mesh.center)
    if cut.n_points == 0:
        print(f"  section: the {normal}-normal cut through the centre is empty")
        return []
    # Clipped to a box around the body, because an external-aero domain is tens of body
    # lengths across and an unclipped cut plane is a wall of freestream behind the
    # subject -- the plane stops being the flow around the object and becomes a backdrop.
    cut = cut.clip_box(_around(body.bounds, pad), invert=False)
    if cut.n_points == 0:
        print("  section: nothing left of the cut after clipping to the body")
        return []

    # Through the same helper as `surface`, so `--surface-field wallShearStress` means
    # the same thing in both scenes and a vector field is reduced in one place.
    body, body_scalars = surface_scalars(body, surface_field)
    if not body_scalars:
        print(f"  section: patch '{name}' carries no {surface_field!r}; "
              "drawing it plain and colouring only the cut")

    flow_map = cmap or MAPS.get(field, MAPS["speed"])
    body_map = surface_cmap or MAPS.get(surface_field, MAPS["p"])

    body_clim = _trimmed(body.point_data[body_scalars]) if body_scalars else None
    flow_clim = _trimmed(cut.point_data[scalars])
    # A speed cannot be negative and zero is a real value on it, so the scale starts
    # there. Trimming the bottom instead sets the floor at the freestream's own lower
    # percentile, and then everything that is not a wake is one flat colour -- which is
    # most of the plane.
    if flow_clim and scalars == speed:
        flow_clim[0] = 0.0

    def draw(plotter):
        coloured(plotter, body, body_scalars or None, body_map,
                 # `body_scalars` rather than `surface_field`: for a vector field they
                 # differ, and the bar has to name the number that was drawn.
                 bar=body_scalars, bar_at=BAR_LEFT,
                 smooth_shading=True, specular=0.35, specular_power=22,
                 **({"clim": body_clim} if body_clim else {}),
                 **({} if body_scalars else {"color": "#5a6672"}))
        coloured(plotter, cut, scalars, flow_map, bar=scalars, bar_at=BAR_RIGHT,
                 **({"clim": flow_clim} if flow_clim else {}))
        caption(plotter, title,
                f"'{name}' under {surface_field}, cut on the {normal}-normal plane")

    # Framed on the body rather than the cut: the plane spans the whole tunnel and
    # framing on it puts the subject in the middle distance.
    return _still_or_frames(draw, body, out, f"section_{scalars}", frames, fps, 0, None,
                            fly=fly, card=card)


def scene_slice(mesh, out: Path, title: str, field: str, normal: str,
                frames: int = 0, fps: float = 20.0, sweep: int = 0,
                fly: int = 0, card: tuple[str, str] = ("", "")) -> list[Path]:
    """A cut plane, styled like the rest."""
    speed = speed_of(mesh)
    scalars = speed if field in ("speed", "U", "u") else field
    if scalars not in mesh.point_data:
        print(f"  slice: no field called {field!r}; this case has "
              f"{', '.join(sorted(mesh.point_data.keys()))}")
        return []
    axis = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[normal]
    cut = mesh.slice(normal=axis, origin=mesh.center)
    cmap = MAPS.get(field, MAPS["speed"])

    def draw(plotter):
        coloured(plotter, cut, scalars, cmap, bar=scalars)
        caption(plotter, title, f"{normal}-normal cut")

    return _still_or_frames(draw, cut, out, f"slice_{scalars}", frames, fps, sweep, mesh,
                            fly=fly, card=card,
                            sweep_axis=axis, sweep_scalars=scalars, sweep_cmap=cmap,
                            face_axis=axis)


# -- stills, orbits and sweeps ---------------------------------------------------------


def _camera(plotter, target, angle: float, elevation: float = 22.0, zoom: float = 1.0):
    """Put the camera at `angle` degrees around the subject, looking at its centre."""
    lo = np.array(target.bounds[::2]); hi = np.array(target.bounds[1::2])
    centre = (lo + hi) / 2.0
    radius = float(np.linalg.norm(hi - lo)) * 1.15 / max(zoom, 1e-6)
    theta, phi = math.radians(angle), math.radians(elevation)
    plotter.camera_position = [
        (centre[0] + radius * math.cos(theta) * math.cos(phi),
         centre[1] + radius * math.sin(theta) * math.cos(phi),
         centre[2] + radius * math.sin(phi)),
        tuple(centre),
        (0, 0, 1),
    ]


FLIGHT_SWING = 300.0
FLIGHT_HIGH = 42.0
FLIGHT_LOW = 14.0
FLIGHT_WIDE = 0.42
FLIGHT_CLOSE = 1.15
TITLE_SECONDS = 1.6
"""The flight, as five numbers. Everything else about it follows from the subject's own
bounding box, because that is the only scale a case hands over.

`FLIGHT_SWING` is less than a full turn on purpose: 360 degrees ends the shot on the
frame it opened with, which is the thing that makes an orbit read as a turntable rather
than as a move. `FLIGHT_HIGH` to `FLIGHT_LOW` is the descent -- a three-quarter
establishing height down to nearly the subject's own level at the pass, which is the
angle a body in a flow is recognisable from. `FLIGHT_WIDE` and `FLIGHT_CLOSE` are the
zoom at the ends and at the pass; `_camera` divides its viewing radius by the zoom, so
below one is further out. They are a ratio rather than a distance because the distance
is the subject's own diagonal, which is the only length in the picture that means
anything. `TITLE_SECONDS` is how long the card holds before anything moves."""


def flight_path(frames: int) -> list[tuple[float, float, float]]:
    """`(azimuth, elevation, zoom)` per frame: the camera path, as data.

    Separated from the rendering so that what the camera does can be checked by
    arithmetic rather than by watching a video -- the only way a motion defect in a
    sequence of a hundred and sixty renders gets caught without a person's eye on it,
    and the same reason `frames.json` exists.

    Time is eased rather than linear: `s = (1 - cos(pi*u))/2`, whose derivative is zero
    at both ends, so the camera accelerates out of the title card and settles at the
    last frame instead of stopping dead. A constant-rate move that begins and ends at
    full speed is the single thing that makes a rendered flythrough look mechanical, and
    it costs one line to fix.

    Elevation and closeness both follow `sin(pi*s)`, so they are at their extreme at the
    middle of the swing and back where they started at the end: one continuous descent
    and climb rather than a set of keyframes with joins to get wrong. Closeness is
    raised to 1.5 so the approach holds wide a little longer and the pass is quicker,
    which is where the subject is largest and the eye has least time.
    """
    if frames <= 0:
        return []
    if frames == 1:
        return [(235.0, FLIGHT_HIGH, FLIGHT_WIDE)]
    out: list[tuple[float, float, float]] = []
    for index in range(frames):
        u = index / (frames - 1)
        s = (1.0 - math.cos(math.pi * u)) / 2.0
        arc = math.sin(math.pi * s)
        out.append((
            235.0 + FLIGHT_SWING * s,
            FLIGHT_HIGH - (FLIGHT_HIGH - FLIGHT_LOW) * arc,
            FLIGHT_WIDE + (FLIGHT_CLOSE - FLIGHT_WIDE) * arc ** 1.5,
        ))
    return out


def title_card(plotter, text: str, sub: str = "") -> None:
    """The opening title, large and across the middle, instead of the corner caption.

    Centred by character count rather than by measuring the rendered string: VTK will
    not give a text actor's width before it is on screen, and a title two characters off
    centre is not a defect worth a second render pass to remove. The constant is the
    advance width of this font at this size, measured on the frames this writes."""
    plotter.add_text(text, position=(max(0.02, 0.5 - 0.0092 * len(text)), 0.53),
                     viewport=True, font_size=30, color="#f2f6f9")
    if sub:
        plotter.add_text(sub, position=(max(0.02, 0.5 - 0.0045 * len(sub)), 0.47),
                         viewport=True, font_size=13, color="#8fa0ad")


def _sidecar(directory: Path, name: str, fps: float, count: int, expected: int) -> None:
    """What the frames were rendered for, so the encoder on the other machine knows.

    Rewritten after every frame, so a directory that arrives home half-finished still
    describes the animation it was going to be."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "frames.json").write_text(json.dumps({
        "output": f"{name}.gif", "fps": fps, "frames": count, "expected": expected,
    }, indent=2) + "\n", encoding="utf-8")


def _face_on(plotter, subject, axis) -> None:
    """Look straight down a plane's normal, filling the frame with it.

    A cut plane seen from the default three-quarter angle is a parallelogram with most of
    its area foreshortened -- the tube bundle's thermal wakes read as a smear rather than
    as wakes. A slice is a flat thing and wants to be looked at flatly."""
    lo = np.array(subject.bounds[::2]); hi = np.array(subject.bounds[1::2])
    centre = (lo + hi) / 2.0
    span = hi - lo
    direction = np.array(axis, dtype=float)
    up = np.array((0.0, 0.0, 1.0) if abs(direction[2]) < 0.5 else (0.0, 1.0, 0.0))
    plotter.camera_position = [tuple(centre + direction * float(np.linalg.norm(span))),
                               tuple(centre), tuple(up)]
    plotter.enable_parallel_projection()
    # Under parallel projection the camera's distance does nothing to the zoom --
    # `parallel_scale` is the half-height of the view in world units, and leaving it
    # alone cropped the tube bundle out of its own frame. Sized so the whole plane fits
    # both ways: the across-frame extent has to be divided by the aspect ratio first,
    # or a wide plane is cut off at the sides while the height looks fine.
    across = np.array([s for s, d in zip(span, direction) if abs(d) < 0.5], dtype=float)
    if across.size >= 2:
        width, height = float(np.max(across)), float(np.min(across))
        size = plotter.window_size
        aspect = (size[0] / size[1]) if size and size[1] else 1.6
        plotter.camera.parallel_scale = 1.06 * max(height / 2.0, width / (2.0 * aspect))


def _still_or_frames(draw, subject, out: Path, name: str, frames: int, fps: float,
                     sweep: int, mesh, sweep_axis=None, sweep_scalars=None,
                     sweep_cmap=None, face_axis=None, fly: int = 0,
                     card: tuple[str, str] = ("", "")) -> list[Path]:
    if fly:
        head, sub = card
        return _flythrough(draw, subject, out, name, fly, fps,
                           head or name.replace("_", " "), sub)
    if sweep and mesh is not None and sweep_axis is not None:
        return _sweep(out, name, sweep, fps, mesh, sweep_axis, sweep_scalars, sweep_cmap)
    if frames:
        return _orbit(draw, subject, out, name, frames, fps)
    plotter = stage()
    draw(plotter)
    if face_axis is not None:
        _face_on(plotter, subject, face_axis)
    else:
        _camera(plotter, subject, 235.0)
    return [save(plotter, out / f"{name}.png")]


def _write_frame(plotter, target: Path) -> Path:
    """One frame, written whole or not at all, then closed.

    The temp name keeps the `.png` on the end -- `.frame_0007.part.png`, not
    `.frame_0007.png.part`. The second form is what this file used in all three of its
    frame loops, and pyvista validates the extension it is handed:

        ValueError: Unsupported extension .part
        Must be one of the following: ['.png', '.jpeg', '.jpg', '.bmp', '.tif', '.tiff']

    So on pyvista 0.48.4 every `--orbit` and every `--sweep` frame raised, the scene's
    own `except Exception` swallowed it, and the command printed one line and exited 1
    with an empty frames directory. Measured by running `showcase.py --scene slice
    --orbit 3` on `studies/20260906-091113-f9cf/.../cylRe100` (139,286 cells) against
    `origin/main`: three frames asked for, none written. `animate.py:761` has had the
    right form all along, which is where this one came from.

    The dotted prefix and the rename are the part that was right: a half-written PNG
    under a name the mirror matches is a frame that arrives home truncated, and a
    sequence is read by whatever is on disk when it is read."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(f".{target.stem}.part{target.suffix}")
    plotter.screenshot(str(part))
    plotter.close()
    part.replace(target)
    return target


def _flythrough(draw, subject, out: Path, name: str, frames: int, fps: float,
                title: str, sub: str = "") -> list[Path]:
    """The title card, then the flight. Written frame by frame, like the orbit.

    The card is the scene's own first frame with the caption replaced by a title across
    the middle, rather than a black slate: a hold on the opening composition reads as a
    title *of this*, and a slate reads as a file that has not loaded. It is rendered
    once and copied, because thirty identical renders of a static frame is thirty times
    the cost of one for a frame nobody can tell apart.

    One directory and one `frames.json` for card and flight together, so the encoder on
    the user's machine assembles the whole thing from the contract it already reads
    (`encode.py`, `openreynolds video`) with nothing new to learn."""
    directory = out / f"{name}_flythrough_frames"
    directory.mkdir(parents=True, exist_ok=True)
    path = flight_path(frames)
    held = max(1, int(round(TITLE_SECONDS * max(fps, 1e-6))))
    total = held + len(path)
    written: list[Path] = []

    plotter = stage(FRAME_WINDOW)
    draw(plotter)
    title_card(plotter, title, sub)
    angle, elevation, zoom = path[0]
    _camera(plotter, subject, angle, elevation, zoom)
    first = _write_frame(plotter, directory / "frame_0000.png")
    written.append(first)
    card = first.read_bytes()
    for index in range(1, held):
        target = directory / f"frame_{index:04d}.png"
        part = target.with_name(f".{target.stem}.part{target.suffix}")
        part.write_bytes(card)
        part.replace(target)
        written.append(target)
        _sidecar(directory, f"{name}_flythrough", fps, len(written), total)
    print(f"  {name} title card, {held} frames", flush=True)

    for step, (angle, elevation, zoom) in enumerate(path):
        plotter = stage(FRAME_WINDOW)
        draw(plotter)
        _camera(plotter, subject, angle, elevation, zoom)
        written.append(_write_frame(plotter,
                                    directory / f"frame_{held + step:04d}.png"))
        _sidecar(directory, f"{name}_flythrough", fps, len(written), total)
        print(f"  {name} flythrough {step + 1}/{len(path)}", flush=True)
    return written


def _orbit(draw, subject, out: Path, name: str, frames: int, fps: float) -> list[Path]:
    """The camera goes round; the flow stays still. Written frame by frame.

    A frame is written under a dotted `.part` name and moved into place, so a frame that
    exists is a frame that is whole -- the mirror can carry a half-finished animation
    home while the rest are still rendering, which is what makes a partial gif possible."""
    directory = out / f"{name}_frames"
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for index in range(frames):
        plotter = stage(FRAME_WINDOW)
        draw(plotter)
        _camera(plotter, subject, 360.0 * index / frames)
        written.append(_write_frame(plotter, directory / f"frame_{index:04d}.png"))
        _sidecar(directory, name, fps, len(written), frames)
        print(f"  {name} frame {index + 1}/{frames}", flush=True)
    return written


def _sweep(out: Path, name: str, frames: int, fps: float, mesh, axis,
           scalars, cmap) -> list[Path]:
    """A slice plane travelling through the domain, one frame per station."""
    directory = out / f"{name}_sweep_frames"
    directory.mkdir(parents=True, exist_ok=True)
    lo = np.array(mesh.bounds[::2]); hi = np.array(mesh.bounds[1::2])
    which = int(np.argmax(np.abs(np.array(axis))))
    # Inset from the faces: a plane exactly on the boundary cuts nothing.
    stations = np.linspace(lo[which] + 0.02 * (hi - lo)[which],
                           hi[which] - 0.02 * (hi - lo)[which], frames)
    written: list[Path] = []
    for index, station in enumerate(stations):
        origin = list((lo + hi) / 2.0)
        origin[which] = float(station)
        cut = mesh.slice(normal=axis, origin=origin)
        plotter = stage(FRAME_WINDOW)
        if cut.n_points:
            coloured(plotter, cut, scalars, cmap, bar=scalars,
                     clim=[float(np.nanmin(mesh[scalars])), float(np.nanmax(mesh[scalars]))])
        caption(plotter, name.replace("_", " "), f"station {station:.3g} m")
        _face_on(plotter, mesh, axis)
        written.append(_write_frame(plotter, directory / f"frame_{index:04d}.png"))
        _sidecar(directory, f"{name}_sweep", fps, len(written), frames)
        print(f"  {name} sweep {index + 1}/{frames}", flush=True)
    return written


# -- the command -----------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="defaults to <case>/renders")
    ap.add_argument("--scene", default="vortices",
                    choices=["vortices", "streamlines", "surface", "slice", "section"])
    ap.add_argument("--surface-field", default="p",
                    help="for --scene surface and --scene section: what to colour the "
                         "body by. `p` by default; `wallShearStress` is drawn as its "
                         "magnitude.")
    ap.add_argument("--cmap", default="", help="override the colour map for the flow field")
    ap.add_argument("--surface-cmap", default="", help="override it for the body")
    ap.add_argument("--all", action="store_true", help="one still of every scene, then an orbit")
    ap.add_argument("--time", type=float, default=None)
    ap.add_argument("--field", default="speed", help="for --scene slice")
    ap.add_argument("--normal", default="z", choices=["x", "y", "z"])
    ap.add_argument("--patch", default=None, help="for --scene surface")
    ap.add_argument("--percentile", type=float, default=99.0,
                    help="where the Q isosurface sits, as a percentile of positive Q")
    ap.add_argument("--seeds", type=int, default=220,
                    help="streamline seeds. A few hundred reads as flow; a few thousand reads as a curtain.")
    ap.add_argument("--orbit", type=int, default=0, metavar="N", help="N frames, camera going round")
    ap.add_argument("--sweep", type=int, default=0, metavar="N", help="N frames, plane travelling")
    ap.add_argument("--flythrough", type=int, default=0, metavar="N",
                    help="N frames on a camera path -- wide and high, down and in past "
                         "the subject, back out -- behind a title card. No audio; see "
                         "the note at the top of this file for why not.")
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--title", default="", help="what to caption the pictures with")
    ap.add_argument("--refine", type=int, default=0, metavar="POINTS",
                    help="resample the field onto a uniform grid of about this many "
                         "points before contouring. Smooths the depiction, adds no data, "
                         "and says so in the caption. 6000000 is a good starting value.")
    ap.add_argument("--smooth", type=int, default=24, metavar="N",
                    help="Taubin smoothing passes over the isosurface (0 to disable).")
    args = ap.parse_args(argv)

    _reader, block, chosen, times = open_case(args.case, args.time)
    mesh = internal(block)
    if mesh is None:
        raise SystemExit("no internalMesh in this case -- has it been meshed?")
    out = args.out or args.case / "renders"
    context, context_name = body_patch(block, args.patch)
    title = args.title or args.case.name
    sub = f"t = {chosen:g}" if times else "no written times"
    print(f"{title}: {mesh.n_cells:,} cells, {sub}"
          + (f", body patch '{context_name}'" if context is not None else ", no body patch found"),
          flush=True)

    written: list[Path] = []
    scenes = (["vortices", "streamlines", "surface", "slice", "section"]
              if args.all else [args.scene])
    for scene in scenes:
        label = f"{title}  |  {scene}"
        orbit = args.orbit if (not args.all or scene == "vortices") else 0
        fly = args.flythrough if (not args.all or scene == "vortices") else 0
        card = (title, f"{scene}, {sub}, {mesh.n_cells:,} cells")
        try:
            if scene == "vortices":
                written += scene_vortices(mesh, out, label, args.percentile, orbit,
                                          args.fps, args.sweep, context=context,
                                          refine=args.refine, smooth=args.smooth,
                                          fly=fly, card=card)
            elif scene == "streamlines":
                written += scene_streamlines(mesh, out, label, args.seeds, orbit,
                                             args.fps, context=context,
                                             fly=fly, card=card)
            elif scene == "surface":
                written += scene_surface(block, out, label, args.patch, orbit, args.fps,
                                         surface_field=args.surface_field,
                                         fly=fly, card=card)
            elif scene == "section":
                written += scene_section(block, mesh, out, label, patch=args.patch,
                                         surface_field=args.surface_field,
                                         field=args.field, normal=args.normal,
                                         cmap=args.cmap, surface_cmap=args.surface_cmap,
                                         frames=orbit, fps=args.fps,
                                         fly=fly, card=card)
            else:
                written += scene_slice(mesh, out, label, args.field, args.normal,
                                       orbit, args.fps, args.sweep,
                                       fly=fly, card=card)
        except SystemExit:
            raise
        except Exception as exc:  # noqa: BLE001 - one scene failing is not the gallery failing
            print(f"  {scene}: {type(exc).__name__}: {exc}")

    for path in written[:12]:
        print(path)
    if len(written) > 12:
        print(f"... and {len(written) - 12} more")
    return 0 if written else 1


if __name__ == "__main__":
    sys.exit(main())
