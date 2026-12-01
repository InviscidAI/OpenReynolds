"""A liquid surface from solved state, for rendering only.

    from openreynolds.live.surface_mesh import particle_surface, field_surface

    verts, faces, normals = particle_surface(world.positions(), world.spacing)

**This module computes nothing physical and is read by nothing physical.** SPH carries
positions and no surface, and a body of water drawn as one sphere per particle reads as a
heap of beads whatever the sphere size is. What a viewer recognises as liquid is a
continuous surface with a highlight running along it, so the renderer needs one.

`particle_surface` is Yu and Turk, "Reconstructing Surfaces of Particle-Based Fluids Using
Anisotropic Kernels" (ACM TOG 32(1), 2013), written from the paper:

1. **Ghosts.** A particle within a kernel of a wall is mirrored through it, one wall after
   another so that an edge and a corner are mirrored twice and three times. Without them the
   field falls off and the shape is fitted to half a neighbourhood, and the water stands
   off the glass.
2. **Shape.** Each particle's neighbourhood gives a weighted mean and a covariance. The
   centre moves 90% of the way to the mean, which is what takes the cottage cheese off a
   still surface, and the kernel becomes the covariance's ellipsoid at unchanged volume, so
   a sheet one particle thick is a sheet and not a row of beads. A particle with few
   neighbours keeps its own position and a small round kernel.
3. **Splat.** `c = sum V W`, which is 1 inside the body and 0 outside. Because it is
   normalised, the surface is one value of `c` whatever the scene: no level to tune.
4. **Solids.** The surface is the intersection of that body with the fluid side of `solid`,
   so a wet wall is exactly the wall and not a lumpy copy of it half a spacing away.
5. **Marching cubes**, with normals from the field's gradient rather than from the
   triangles.
6. **Drops.** Every particle the surface does not cover is added as a small sphere, so no
   solved water is left out of the picture. See `DROPS`.

What step 2 costs is known and is not hidden: pulling surface particles inward lowers a
flat surface by about a quarter of a spacing, and features under about two spacings go. The
remedy is more particles. Every number a demo reports is read off the particles.

`field_surface` is step 4 and 5 over a lattice's fill fraction.

Runs wherever Warp does. Nothing else is needed.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

import warp as wp

__all__ = ["field_surface", "particle_surface"]

Solid = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
"""A signed distance in metres, positive on the fluid's side, broadcasting over x, y, z."""

SHAPE_RADIUS = 3.0
KERNEL_RADIUS = 2.3
DROP_RADIUS = 1.0
"""Spacings: the neighbourhood a shape is fitted over, and a kernel's support in the bulk
and for a lone particle."""

DROP_WEIGHT = 0.10
"""A lone particle's share of the field, so that spray is spray and not lumps of surface."""

DROPS = (0.22, 0.42)
"""Radii, in spacings, of the spheres drawn for particles outside the surface: one a
particle, for good, by its index. Spray is finer than a particle and the solver cannot say
how much finer. At equal volume every drop is the same ball a spacing and a quarter across;
these hold an eighth of the particle's water on average, and nothing is measured on them."""

LEVEL = 0.36
"""Under a half by what the pull of step 2 takes off a flat surface."""

MAX_STRETCH = 2.5
"""The longest an ellipsoid's axis may be against its shortest."""


@wp.func
def _cubic(q: float) -> float:
    """The cubic spline on `q` in [0, 1], normalised for a support of 1."""
    if q >= 1.0:
        return 0.0
    if q < 0.5:
        return 2.546479089 * (6.0 * (q * q * q - q * q) + 1.0)
    k = 1.0 - q
    return 5.092958178 * k * k * k


@wp.kernel
def _shape(grid: wp.uint64, x: wp.array(dtype=wp.vec3), spacing: float, pull: float,
           centre: wp.array(dtype=wp.vec3), inverse: wp.array(dtype=wp.mat33),
           reach: wp.array(dtype=float), weight: wp.array(dtype=float)):
    i = wp.tid()
    p = x[i]
    radius = SHAPE_RADIUS * spacing
    total = float(0.0)
    count = float(0.0)
    mean = wp.vec3(0.0, 0.0, 0.0)
    for j in wp.hash_grid_query(grid, p, radius):
        r = wp.length(x[j] - p)
        if r < radius:
            q = r / radius
            w = 1.0 - q * q * q
            total += w
            count += 1.0
            mean += (x[j] - p) * w
    mean = mean / total
    spread = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for j in wp.hash_grid_query(grid, p, radius):
        r = wp.length(x[j] - p)
        if r < radius:
            q = r / radius
            d = (x[j] - p) - mean
            spread += wp.outer(d, d) * ((1.0 - q * q * q) / total)
    # How much of a body this particle is in: 0 for a lone one, 1 for a full surface.
    body = wp.smoothstep(2.0, 14.0, count)
    size = spacing * (DROP_RADIUS + (KERNEL_RADIUS - DROP_RADIUS) * body)
    u = wp.mat33()
    s = wp.vec3()
    v = wp.mat33()
    wp.svd3(spread * (1.0 / (spacing * spacing)), u, s, v)
    # The bulk's own spread is what a round kernel is; below `body` the fit is noise.
    floor = wp.max(s[0], 1.0e-6) / (MAX_STRETCH * MAX_STRETCH)
    a = wp.vec3(wp.sqrt(wp.max(s[0], floor)), wp.sqrt(wp.max(s[1], floor)),
                wp.sqrt(wp.max(s[2], floor)))
    a = a / wp.pow(a[0] * a[1] * a[2], 1.0 / 3.0)
    a = wp.vec3(1.0, 1.0, 1.0) * (1.0 - body) + a * body
    a = a * (size / wp.pow(a[0] * a[1] * a[2], 1.0 / 3.0))
    centre[i] = p + mean * (pull * body)
    inverse[i] = u * wp.diag(wp.vec3(1.0 / a[0], 1.0 / a[1], 1.0 / a[2])) * wp.transpose(u)
    reach[i] = wp.max(a[0], wp.max(a[1], a[2]))
    weight[i] = DROP_WEIGHT + (1.0 - DROP_WEIGHT) * body


@wp.kernel
def _splat(centre: wp.array(dtype=wp.vec3), inverse: wp.array(dtype=wp.mat33),
           reach: wp.array(dtype=float), weight: wp.array(dtype=float), volume: float, low: wp.vec3, pitch: float,
           field: wp.array3d(dtype=float)):
    i = wp.tid()
    p = (centre[i] - low) / pitch
    r = reach[i] / pitch
    scale = weight[i] * volume * wp.determinant(inverse[i])
    for a in range(wp.max(int(wp.ceil(p[0] - r)), 0),
                   wp.min(int(wp.floor(p[0] + r)) + 1, field.shape[0])):
        for b in range(wp.max(int(wp.ceil(p[1] - r)), 0),
                       wp.min(int(wp.floor(p[1] + r)) + 1, field.shape[1])):
            for c in range(wp.max(int(wp.ceil(p[2] - r)), 0),
                           wp.min(int(wp.floor(p[2] + r)) + 1, field.shape[2])):
                d = wp.vec3(float(a), float(b), float(c)) - p
                w = _cubic(wp.length(inverse[i] * (d * pitch)))
                if w > 0.0:
                    wp.atomic_add(field, a, b, c, scale * w)


@wp.kernel
def _relax(src: wp.array3d(dtype=float), dst: wp.array3d(dtype=float)):
    """One pass of the (1, 2, 1)/4 binomial on each axis' neighbours, edges replicated."""
    i, j, k = wp.tid()
    nx, ny, nz = src.shape[0] - 1, src.shape[1] - 1, src.shape[2] - 1
    total = (src[wp.max(i - 1, 0), j, k] + src[wp.min(i + 1, nx), j, k]
             + src[i, wp.max(j - 1, 0), k] + src[i, wp.min(j + 1, ny), k]
             + src[i, j, wp.max(k - 1, 0)] + src[i, j, wp.min(k + 1, nz)])
    dst[i, j, k] = 0.5 * src[i, j, k] + total / 12.0


@wp.kernel
def _intersect(field: wp.array3d(dtype=float), solid: wp.array3d(dtype=float),
               slope: float, blend: float):
    """`min(c - LEVEL, d * slope)`, with the crease rounded over `blend` of the field."""
    i, j, k = wp.tid()
    a = field[i, j, k] - LEVEL
    b = wp.clamp(solid[i, j, k] * slope, -0.5, 0.5)
    h = wp.max(blend - wp.abs(a - b), 0.0) / blend
    field[i, j, k] = wp.min(a, b) - 0.25 * h * h * blend


@wp.func
def _at(f: wp.array3d(dtype=float), p: wp.vec3) -> float:
    i = wp.clamp(int(wp.floor(p[0])), 0, f.shape[0] - 2)
    j = wp.clamp(int(wp.floor(p[1])), 0, f.shape[1] - 2)
    k = wp.clamp(int(wp.floor(p[2])), 0, f.shape[2] - 2)
    x = wp.clamp(p[0] - float(i), 0.0, 1.0)
    y = wp.clamp(p[1] - float(j), 0.0, 1.0)
    z = wp.clamp(p[2] - float(k), 0.0, 1.0)
    a = wp.lerp(wp.lerp(f[i, j, k], f[i + 1, j, k], x),
                wp.lerp(f[i, j + 1, k], f[i + 1, j + 1, k], x), y)
    b = wp.lerp(wp.lerp(f[i, j, k + 1], f[i + 1, j, k + 1], x),
                wp.lerp(f[i, j + 1, k + 1], f[i + 1, j + 1, k + 1], x), y)
    return wp.lerp(a, b, z)


@wp.kernel
def _normals(field: wp.array3d(dtype=float), verts: wp.array(dtype=wp.vec3),
             normals: wp.array(dtype=wp.vec3)):
    """Down the gradient, in cells. The field is 1 inside, so this points out."""
    p = verts[wp.tid()]
    dx, dy, dz = wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 1.0, 0.0), wp.vec3(0.0, 0.0, 1.0)
    g = wp.vec3(_at(field, p - dx) - _at(field, p + dx),
                _at(field, p - dy) - _at(field, p + dy),
                _at(field, p - dz) - _at(field, p + dz))
    normals[wp.tid()] = wp.normalize(g)


def _empty():
    return (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32),
            np.zeros((0, 3), np.float32))


def _ball():
    """An icosahedron divided once: 42 unit vertices, and 80 faces wound outward."""
    g = 0.5 * (1.0 + 5.0 ** 0.5)
    v = [np.roll([0.0, a, b * g], k) for k in range(3) for a in (-1, 1) for b in (-1, 1)]
    v = np.asarray(v) / np.hypot(1.0, g)
    near = np.linalg.norm(v[:, None] - v[None], axis=-1) < 1.1
    faces = [(i, j, k) for i in range(12) for j in range(i) for k in range(j)
             if near[i, j] and near[j, k] and near[i, k]]
    verts, out, mid = list(v), [], {}

    def middle(i, j):
        key = (min(i, j), max(i, j))
        if key not in mid:
            p = verts[i] + verts[j]
            mid[key] = len(verts)
            verts.append(p / np.linalg.norm(p))
        return mid[key]

    for i, j, k in faces:
        if np.dot(v[i], np.cross(v[j], v[k])) < 0.0:
            j, k = k, j
        a, b, c = middle(i, j), middle(j, k), middle(k, i)
        out += [(i, a, c), (a, j, b), (c, b, k), (a, b, c)]
    return np.asarray(verts, np.float32), np.asarray(out, np.int32)


def _add_drops(mesh, points, index, spacing: float):
    """`mesh` with a sphere at each of `points`, sized by the particle's own `index`."""
    if not len(points):
        return mesh
    verts, faces = _ball()
    # The golden ratio's multiples are as even a spread as any and the same every frame.
    size = DROPS[0] + (DROPS[1] - DROPS[0]) * np.modf(index * 0.6180339887)[0]
    balls = points[:, None] + verts[None] * (spacing * size)[:, None, None]
    base = len(mesh[0]) + len(verts) * np.arange(len(points))
    return (np.concatenate([mesh[0], balls.reshape(-1, 3).astype(np.float32)]),
            np.concatenate([mesh[1], (faces[None] + base[:, None, None]).reshape(-1, 3)
                            .astype(np.int32)]),
            np.concatenate([mesh[2], np.tile(verts, (len(points), 1))]))


@wp.kernel
def _sample(field: wp.array3d(dtype=float), at: wp.array(dtype=wp.vec3),
            got: wp.array(dtype=float)):
    got[wp.tid()] = _at(field, at[wp.tid()])


def _mesh(field, low, pitch: float, solid: Solid | None, smooth: int, slope: float,
          device, probe=None):
    """`field` (1 inside, 0 outside) to a closed mesh on the fluid's side of `solid`.

    With `probe`, points in cells, the finished field at each of them comes back too."""
    for _ in range(int(smooth)):
        other = wp.zeros_like(field)
        wp.launch(_relax, dim=field.shape, inputs=[field, other], device=device)
        field = other
    distance = np.full(field.shape, 1.0, np.float32)
    if solid is not None:
        # Only where there is water to cut: the rest of the box is most of it.
        near = np.nonzero(field.numpy() > 0.02)
        distance[near] = solid(*(np.float32(low[a] + pitch * near[a]) for a in range(3)))
    wp.launch(_intersect, dim=field.shape, device=device,
              inputs=[field, wp.array(distance, dtype=float, device=device),
                      float(slope), 0.06])
    at = None
    if probe is not None:
        held = wp.zeros(len(probe), dtype=float, device=device)
        wp.launch(_sample, dim=len(probe), device=device, inputs=[
            field, wp.array(probe.astype(np.float32), dtype=wp.vec3, device=device), held])
        at = held.numpy()
    # Warp renamed the class; 1.17, which is what Kit carries, has only the old name.
    try:
        from warp.geometry import IsoSurfaceMarchingCubes as extractor
    except ImportError:
        extractor = wp.MarchingCubes
    with wp.ScopedDevice(device):
        cubes = extractor(*field.shape)
        cubes.surface(field, 0.0)
    if cubes.indices is None or not len(cubes.indices):
        return _empty(), at
    normals = wp.zeros_like(cubes.verts)
    wp.launch(_normals, dim=len(cubes.verts), inputs=[field, cubes.verts, normals],
              device=device)
    verts = cubes.verts.numpy() * pitch + np.asarray(low, np.float32)
    faces = cubes.indices.numpy().reshape(-1, 3).astype(np.int32)
    # The winding is the extractor's convention and not something to depend on.
    a, b, c = (verts[faces[:, n]].astype(np.float64) for n in range(3))
    if np.einsum("ij,ij->", a - a[0], np.cross(b - a[0], c - a[0])) < 0.0:
        faces = faces[:, ::-1].copy()
    return (verts.astype(np.float32), faces, normals.numpy().astype(np.float32)), at


def _ghosts(points: np.ndarray, wall: Solid, spacing: float) -> np.ndarray:
    """The particles within a kernel of `wall`, mirrored through it."""
    def at(p):
        return np.asarray(wall(p[:, 0], p[:, 1], p[:, 2]), dtype=np.float64)

    distance = at(points)
    near = np.abs(distance - spacing) < 1.5 * spacing      # a hair inside the wall counts
    if not near.any():
        return points[:0]
    p, d = points[near], distance[near]
    step = 0.05 * spacing
    slope = np.stack([at(p + step * e) - at(p - step * e) for e in np.eye(3)], axis=1)
    slope /= np.maximum(np.linalg.norm(slope, axis=1, keepdims=True), 1e-12)
    # The image stands where the wall's own first layer would, however hard the solver has
    # pressed the particle against it.
    return p - 2.0 * np.maximum(d, 0.4 * spacing)[:, None] * slope


def particle_surface(positions, spacing: float, *, solid: Solid | None = None,
                     walls: Sequence[Solid] | None = None, bounds=None,
                     cells: float = 2.5, pull: float = 0.9, smooth: int = 2,
                     device: str | None = None):
    """A closed triangle mesh around `positions`. Returns `(verts, faces, normals)`.

    `positions` is `(n, 3)` in metres and `spacing` is `SphWorld.spacing`. `solid` is a
    signed distance, positive where fluid may be, and what the mesh is cut by. `walls` are the
    distances to mirror particles through, each its own face or curve; `solid` alone if it
    has no edges. `bounds`, a low and a high corner, is how far the surface reaches: beyond it
    there are only drops. `cells` is the grid cells to a spacing.

    float32 vertices in the frame of `positions`, int32 faces wound outward and float32
    unit normals pointing out of the water; all three empty when there is nothing to draw.
    """
    points = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    if not len(points):
        return _empty()
    spacing = float(spacing)
    pitch = spacing / float(cells)
    device = device or str(wp.get_preferred_device())
    low, high = points.min(axis=0), points.max(axis=0)
    if bounds is not None:
        low, high = np.maximum(low, bounds[0]), np.minimum(high, bounds[1])
    low = low - 6.0 * spacing
    dims = np.ceil(np.maximum(high + 6.0 * spacing - low, pitch) / pitch).astype(int) + 1
    own = points
    for wall in (walls if walls is not None else () if solid is None else (solid,)):
        points = np.concatenate([points, _ghosts(points, wall, spacing)])
    # Local coordinates: float32 on a metre-scale offset is a visible staircase.
    x = wp.array((points - low).astype(np.float32), dtype=wp.vec3, device=device)
    bins = np.clip((dims * pitch / (SHAPE_RADIUS * spacing)).astype(int) + 1, 1, 128)
    grid = wp.HashGrid(int(bins[0]), int(bins[1]), int(bins[2]), device=device)
    grid.build(x, SHAPE_RADIUS * spacing)
    centre = wp.zeros_like(x)
    inverse = wp.zeros(len(points), dtype=wp.mat33, device=device)
    reach = wp.zeros(len(points), dtype=float, device=device)
    weight = wp.zeros_like(reach)
    wp.launch(_shape, dim=len(points), device=device,
              inputs=[grid.id, x, spacing, float(pull), centre, inverse, reach, weight])
    field = wp.zeros(tuple(int(v) for v in dims), dtype=float, device=device)
    wp.launch(_splat, dim=len(points), device=device,
              inputs=[centre, inverse, reach, weight, spacing ** 3, wp.vec3(0.0, 0.0, 0.0),
                      pitch, field])
    # Where the splat put it and not where it is: step 2 moved a body's skin inward.
    own = centre.numpy()[:len(own)].astype(np.float64) + low
    mesh, at = _mesh(field, low, pitch, solid, smooth, 1.0 / spacing, device,
                     (own - low) / pitch)
    # Clear of the surface; or only just outside it, and not one of a body's own skin.
    loose = weight.numpy()[:len(own)] < DROP_WEIGHT + 0.6 * (1.0 - DROP_WEIGHT)
    cell = (own - low) / pitch
    beyond = ((cell < 0.0) | (cell > dims - 1.0)).any(axis=1)
    out = np.flatnonzero(beyond | (at < -0.1) | ((at < 0.0) & loose))
    if solid is not None and len(out):
        out = out[solid(own[out, 0], own[out, 1], own[out, 2]) > 0.0]
    return _add_drops(mesh, own[out], out, spacing)


def field_surface(fill, origin, dx: float, *, solid: Solid | None = None,
                  smooth: int = 3, device: str | None = None):
    """The same mesh from a lattice's fill fraction: 1 is water, 0 is air.

    `fill[0, 0, 0]` is at `origin`. The array is extended by its own edge values, so water
    that reaches the edge of the lattice is cut by `solid` and not by the array.
    """
    device = device or str(wp.get_preferred_device())
    pad = 4
    field = np.pad(np.asarray(fill, dtype=np.float32), pad, mode="edge")
    if solid is None:
        raise ValueError("field_surface needs the walls: pass solid=, the tank's distance")
    low = np.asarray(origin, dtype=np.float64) - pad * dx
    return _mesh(wp.array(field, dtype=float, device=device), low, float(dx), solid,
                 smooth, 1.0 / (2.0 * dx), device)[0]
