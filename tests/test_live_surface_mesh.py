"""`openreynolds/live/surface_mesh.py`: the surface the demos draw over solved water.

A rendering helper has no reference solution. What it has is a list of properties a mesh
must have before a path tracer can make water of it, each of which can be wrong in a way
one screenshot does not show: closed, wound outward, enclosing the water it stands for,
flush with the wall it wets, keeping a lone drop, and the same on the same input.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("warp", reason="the surface is built by Warp kernels")

from openreynolds.live.surface_mesh import field_surface, particle_surface  # noqa: E402

SPACING = 0.004
TANK = (0.040, 0.032, 0.040)


def _lattice(*size):
    axes = [np.arange(SPACING / 2, s, SPACING) for s in size]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def _volume(verts, faces):
    a, b, c = (verts[faces[:, n]].astype(np.float64) for n in range(3))
    return float(np.einsum("ij,ij->", a - a[0], np.cross(b - a[0], c - a[0])) / 6.0)


def _is_closed(faces):
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return bool((counts == 2).all())


def _tank(x, y, z):
    return np.minimum(np.minimum(np.minimum(x, TANK[0] - x), np.minimum(y, TANK[1] - y)), z)


WALLS = (lambda x, y, z: x, lambda x, y, z: TANK[0] - x, lambda x, y, z: y,
         lambda x, y, z: TANK[1] - y, lambda x, y, z: z)


@pytest.fixture(scope="module")
def ball():
    """Off centre: a signed-volume or a normal bug is easiest to hide at the origin."""
    points = _lattice(0.064, 0.064, 0.064) - 0.032
    points = points[np.linalg.norm(points, axis=1) <= 0.026] + [0.3, -0.2, 0.7]
    return points, particle_surface(points, SPACING, device="cpu")


@pytest.fixture(scope="module")
def filled():
    return particle_surface(_lattice(TANK[0], TANK[1], 0.020), SPACING, solid=_tank,
                            walls=WALLS, device="cpu")


def test_the_mesh_is_closed_and_wound_outward(ball):
    points, (verts, faces, normals) = ball
    assert verts.dtype == np.float32 and faces.dtype == np.int32
    assert normals.shape == verts.shape
    assert _is_closed(faces), "the surface has a boundary edge, so it has a hole"
    assert _volume(verts, faces) > 0.0
    outward = verts - points.mean(axis=0)
    outward /= np.linalg.norm(outward, axis=1, keepdims=True)
    assert np.einsum("ij,ij->i", outward, normals).min() > 0.8


def test_it_encloses_about_the_water_the_particles_are(ball):
    points, (verts, faces, _) = ball
    assert 0.8 < _volume(verts, faces) / (len(points) * SPACING ** 3) < 1.1


def test_a_wetted_wall_is_the_wall(filled):
    """And the corners are filled: without the mirrored particles they are notches."""
    verts, faces, _ = filled
    assert _is_closed(faces)
    assert np.allclose(verts.min(axis=0), 0.0, atol=1e-5)
    assert np.allclose(verts.max(axis=0)[:2], TANK[:2], atol=1e-5)
    assert 0.85 < _volume(verts, faces) / (TANK[0] * TANK[1] * 0.020) < 1.05
    for x in (0.0, TANK[0]):
        for y in (0.0, TANK[1]):
            near = np.hypot(verts[:, 0] - x, verts[:, 1] - y) < 0.35 * SPACING
            assert near.any(), f"the corner at {x}, {y} is not wet"


def test_a_still_surface_is_flat(filled):
    """The point of the pull and the fitted kernels: a lattice's bumps are gone."""
    verts, _, normals = filled
    middle = (np.abs(verts[:, :2] - np.array(TANK[:2]) / 2) < 0.008).all(axis=1)
    top = verts[middle & (normals[:, 2] > 0.5), 2]
    assert len(top) > 20
    assert np.ptp(top) < 0.05 * SPACING


def test_a_lone_drop_is_drawn():
    verts, faces, _ = particle_surface(np.array([[0.1, 0.2, 0.3]]), SPACING, device="cpu")
    assert _is_closed(faces)
    assert 0.02 < _volume(verts, faces) / SPACING ** 3 < 0.4
    assert np.allclose(verts.mean(axis=0), [0.1, 0.2, 0.3], atol=1e-6)


def test_every_particle_is_in_the_picture(ball):
    """The body's are inside its surface; what is flung off it is added as drops."""
    points, (verts, faces, _) = ball
    far = points.mean(axis=0) + np.array([[0.06, 0.0, 0.0], [0.0, 0.07, 0.0]])
    more, _, _ = particle_surface(np.concatenate([points, far]), SPACING, device="cpu")
    assert len(more) - 2 * 42 == len(verts), "the body itself should not have changed"


def test_it_is_deterministic(ball):
    points, held = ball
    for a, b in zip(held, particle_surface(points, SPACING, device="cpu")):
        assert np.array_equal(a, b)


def test_no_particles_is_an_empty_mesh():
    verts, faces, normals = particle_surface(np.zeros((0, 3)), SPACING, device="cpu")
    assert verts.shape == faces.shape == normals.shape == (0, 3)


def test_a_lattice_fill_fraction_meshes_against_its_tank():
    dx = 0.002
    z = (np.arange(20) + 0.5) * dx
    fill = np.broadcast_to(np.clip((0.0190 - z) / dx + 0.5, 0.0, 1.0), (20, 16, 20))
    verts, faces, _ = field_surface(fill, (0.5 * dx,) * 3, dx, solid=_tank, device="cpu")
    assert _is_closed(faces)
    assert abs(_volume(verts, faces) / (TANK[0] * TANK[1] * 0.0190) - 1.0) < 0.05
