"""`benchmarks/tutorials/bfs_re800.py`: the case it writes is Gartling's, and the numbers
the index quotes for it are the ones in its record.

The step case is in this repository because of a number read without its scale: 6.1
channel heights taken for step heights, at twice the Reynolds number. So what is held
here is the scale -- the lengths, the inlet's mean, the viscosity -- and that the two
places the result is written down cannot drift from the file it was measured into.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TUTORIALS = ROOT / "benchmarks" / "tutorials"


@pytest.fixture(scope="module")
def bfs():
    spec = importlib.util.spec_from_file_location("bfs_re800", TUTORIALS / "bfs_re800.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_reynolds_number_is_on_the_channel_height_with_the_mean_inlet_velocity(bfs):
    """The whole case. The run this replaces was at 1600 on this length."""
    assert bfs.CHANNEL_HEIGHT == 1.0 and bfs.STEP_HEIGHT == 0.5
    assert bfs.MEAN_VELOCITY * bfs.CHANNEL_HEIGHT / bfs.VISCOSITY == pytest.approx(800.0)
    assert bfs.VISCOSITY == pytest.approx(0.00125)


def test_the_inlet_parabola_has_a_mean_of_one_over_the_opening_and_a_peak_of_1_5(bfs):
    count = 20000
    width = 0.5 / count
    mean = sum(bfs.inlet_velocity((i + 0.5) * width) for i in range(count)) * width / 0.5
    assert mean == pytest.approx(1.0, rel=1e-8)
    assert bfs.inlet_velocity(0.25) == pytest.approx(1.5)
    # Nothing comes in through the step face, and the wall at the top is a wall.
    assert bfs.inlet_velocity(-0.25) == 0.0 and bfs.inlet_velocity(0.5) == 0.0


def test_the_written_case_is_the_geometry_and_the_fluid_the_docstring_states(bfs, tmp_path):
    nx, ny = bfs.write(tmp_path / "case", cells=20, iterations=10)
    assert (nx, ny) == (600, 20), "square cells: thirty channel heights by one"

    mesh = (tmp_path / "case" / "system" / "blockMeshDict").read_text()
    vertices = mesh[mesh.index("vertices ("):mesh.index("blocks (")]
    points = {tuple(float(v) for v in triple.split())
              for triple in re.findall(r"\(([-\d.]+ [-\d.]+ [-\d.]+)\)", vertices)}
    assert len(points) == 12
    assert {p[0] for p in points} == {0.0, 30.0}
    assert {p[1] for p in points} == {-0.5, 0.0, 0.5}
    # Two blocks of ten, so the step corner is on a cell face.
    assert mesh.count("(600 10 1)") == 2
    # The inlet is the upper half of the left boundary and the step is the lower half.
    assert "inlet { type patch; faces ((3 7 11 9)); }" in mesh
    assert "step { type wall; faces ((0 4 7 3)); }" in mesh

    velocity = (tmp_path / "case" / "0" / "U").read_text()
    assert "24*pos().y()*(0.5-pos().y())" in velocity
    assert "nu 0.00125;" in (tmp_path / "case" / "constant" / "transportProperties").read_text()
    assert "simulationType laminar;" in (
        tmp_path / "case" / "constant" / "turbulenceProperties").read_text()


@pytest.mark.parametrize("cells", [0, 2, 21])
def test_a_grid_that_cannot_put_the_step_corner_on_a_face_is_refused(bfs, cells):
    with pytest.raises(ValueError, match="even"):
        bfs.grid(cells)


def test_the_three_positions_are_read_off_the_right_sign_changes(bfs):
    """The corner eddy's separation is on the lower wall's list and is not an answer."""
    lower = [{"x": 0.08, "kind": "separation"}, {"x": 6.05, "kind": "reattachment"}]
    upper = [{"x": 4.81, "kind": "separation"}, {"x": 10.47, "kind": "reattachment"}]
    assert bfs.positions(lower, upper) == {
        "lower_reattachment": 6.05, "upper_separation": 4.81, "upper_reattachment": 10.47}


def test_a_wall_with_a_second_bubble_is_refused_rather_than_read(bfs):
    """The unconverged run had sign changes at 0.21, 6.42, 7.57 and 9.70 on the lower
    wall, and two scripts picked different ones. This one picks none."""
    lower = [{"x": 0.21, "kind": "separation"}, {"x": 6.42, "kind": "reattachment"},
             {"x": 7.57, "kind": "separation"}, {"x": 9.70, "kind": "reattachment"}]
    upper = [{"x": 4.81, "kind": "separation"}, {"x": 10.47, "kind": "reattachment"}]
    with pytest.raises(SystemExit, match="not converged"):
        bfs.positions(lower, upper)


def test_richardson_recovers_a_known_limit_and_its_order(bfs):
    exact, constant = 6.1, -1.7
    coarse, medium, fine = (exact + constant * h ** 2 for h in (0.05, 0.025, 0.0125))
    limit, order = bfs.richardson(coarse, medium, fine)
    assert limit == pytest.approx(exact, rel=1e-12)
    assert order == pytest.approx(2.0)


def test_richardson_refuses_numbers_that_are_not_converging(bfs):
    with pytest.raises(ValueError, match="not converging"):
        bfs.richardson(5.9, 6.2, 6.0)


# -- the record, and the two places it is quoted ----------------------------------------


def test_the_record_is_three_grids_refined_by_two_and_each_converged(bfs, tmp_path):
    data = bfs.record()
    cells = sorted(g["cells"] for g in data["grids"])
    assert len(cells) >= 3 and all(b == 2 * a for a, b in zip(cells, cells[1:]))
    bfs.write(tmp_path / "case", cells=20, iterations=10)
    solution = (tmp_path / "case" / "system" / "fvSolution").read_text()
    control = re.search(r"residualControl \{ p ([\d.e+-]+); U ([\d.e+-]+); \}", solution)
    p_stop, u_stop = float(control.group(1)), float(control.group(2))
    for g in data["grids"]:
        # The residuals `write` tells the solver to stop on, and it stopped on them.
        assert g["p_residual"] <= p_stop and g["u_residual"] <= u_stop, (
            f"the {g['cells']}-cell grid is recorded unconverged")
        assert g["stopped"] == "on its residuals (p {}, U {})".format(*control.groups())
        assert g["lower_reattachment"] < g["upper_reattachment"]
        assert g["upper_separation"] < g["upper_reattachment"]


def test_the_table_prints_the_record_and_a_limit_from_it(bfs):
    text = bfs.table()
    finest = max(bfs.record()["grids"], key=lambda g: g["cells"])
    assert f"{finest['lower_reattachment']:.3f}" in text
    assert "observed order" in text and "step heights" in text


@pytest.mark.parametrize("document", ["tutorials/README.md", "README.md"])
def test_the_index_quotes_the_finest_grid_as_the_record_has_it(bfs, document):
    """A reference value that drifts from the one the record holds is a second opinion
    about the answer (`test_benchmarks_index.py`). The same goes for a result."""
    text = (ROOT / "benchmarks" / document).read_text(encoding="utf-8")
    finest = max(bfs.record()["grids"], key=lambda g: g["cells"])
    for key in ("lower_reattachment", "upper_separation", "upper_reattachment"):
        assert f"{finest[key]:.2f}" in text, (
            f"benchmarks/{document} does not quote {key} = {finest[key]:.2f}")
    assert "bfs_re800.py" in text


def test_the_index_quotes_the_limits_and_orders_the_table_computes(bfs):
    """The Richardson limits and observed orders in the account are typed in; they are held
    to what `table` prints from the record, as the finest grid is."""
    text = (TUTORIALS / "README.md").read_text(encoding="utf-8")
    text = text[text.index("cells across the channel     cells"):
                text.index("Gartling (1990), as others quote him")]
    limits = re.search(r"^Richardson limit of the three\s+(.+)$", text, re.M).group(1).split()
    orders = re.search(r"^order observed\s+(.+)$", text, re.M).group(1).split()
    printed = re.findall(r"limit ([\d.]+) \([^)]*\), observed order ([\d.]+)", bfs.table())
    assert len(printed) == 3
    assert limits == [limit for limit, _ in printed]
    assert orders == [order for _, order in printed]
    for grid in bfs.record()["grids"]:
        row = re.search(rf"^\s+{grid['cells']}\s+[\d,]+\s+(.+)$", text, re.M).group(1).split()
        assert row == [f"{grid[key]:.3f}" for key, _ in bfs.QUANTITIES]
