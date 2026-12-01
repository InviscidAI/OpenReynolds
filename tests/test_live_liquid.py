"""`benchmarks/live/liquid_solve.py` and `liquid_draw.py`: what needs no GPU and no Kit."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("warp", reason="the demos run on Warp")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "live"))

import liquid_draw as ld  # noqa: E402
import liquid_solve as ls  # noqa: E402


def _volume(mesh):
    verts, faces, _ = mesh
    a = verts[faces[:, 0]]
    return sum(float(np.einsum("ij,ij->", a, np.cross(verts[faces[:, n]], verts[faces[:, n + 1]])))
               for n in range(1, faces.shape[1] - 1)) / 6.0


def test_the_drawn_shapes_are_solid_and_wound_outward():
    box = ld.rounded_box((0.02, 0.01, 0.005), 0.002)
    assert 0.9 < _volume(box) / (8 * 0.02 * 0.01 * 0.005) < 1.0
    a, b = box[0][box[1][:, 0]], box[2][box[1][:, 0]]
    assert (np.einsum("ij,ij->i", a, b) > 0).all(), "a normal points into the box"
    ball = ld.lathe([(0.01 * np.cos(t), 0.01 * np.sin(t))
                     for t in np.linspace(-np.pi / 2, np.pi / 2, 60)])
    assert _volume(ball) == pytest.approx(4 / 3 * np.pi * 0.01 ** 3, rel=0.01)
    rod = ld.tube(np.stack([np.linspace(0, 1, 5), np.zeros(5), np.zeros(5)], 1), 0.1, 64)
    assert np.allclose(np.hypot(rod[0][:, 1], rod[0][:, 2]), 0.1)


def test_the_hull_drawn_is_the_hull_the_water_is_cut_by():
    class State(ld.Boat):
        def __init__(self):
            self.state = {"cy": 0.1}

    solid, walls = State().solid(0.3)
    x, z = (g.ravel() for g in np.meshgrid(np.linspace(-0.06, 0.06, 9),
                                           np.linspace(-0.018, 0.015, 7)))
    on = walls[-1](0.3 + x, 0.1 + ls.wigley(x, z), ls.WATERLINE + z)
    assert np.abs(on).max() < 1e-9
    assert (walls[-1](0.3 + x, 0.1 + 0 * x, ls.WATERLINE + z) < 0).all()
    assert solid(np.array([0.05]), np.array([0.1]), np.array([0.01]))[0] > 0.0


def test_the_commanded_move_ends_where_it_was_told_to():
    x, v, a = ls._trapezoid(1.0, 3.5, 0.14, 0.10)
    assert (x, v, a) == (pytest.approx(0.10), 0.0, 0.0)


def test_relaxing_a_fill_takes_the_kick_out_of_it():
    """Released cold, the same fill throws its top layer; see `liquid_solve.relax`."""
    from openreynolds.live.sph import SphWorld
    from openreynolds.live.world import Domain

    def build():
        world = SphWorld(domain=Domain((0, 0, 0), (0.06, 0.06, 0.12), faces="wall"),
                         particle_radius=0.005, device="cpu", cfl=0.1)
        world.boundary_from_domain()
        world.fill_below(0.04)
        return world

    cold = build()
    for _ in range(15):
        cold.step()
    calm = build()
    ls.relax(calm, steps=40, seconds=0.0)
    for _ in range(15):
        calm.step()
    fastest = [float(np.linalg.norm(w.velocities(), axis=1).max()) for w in (cold, calm)]
    assert fastest[1] < 0.5 * fastest[0], fastest
