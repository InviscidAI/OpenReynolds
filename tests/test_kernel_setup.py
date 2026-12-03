"""What the kernel driver loads before the first cell.

On macOS, gmsh's own OpenCASCADE and the one in OCP 8's wheel do not survive being
loaded build123d-first: a gmsh boolean after `import build123d` kills the process. The
prep recipe imports build123d in one cell and gmsh in a later one, so in a session on
the native backend that was the kernel dying on the mesh step of a part it had just
built. Measured on 2026-12-03 with build123d 0.13.0, cadquery-ocp-novtk 8.0.1.1.0 and
gmsh 4.15.2: the boolean cell never answered, and neither did any cell after it.

Loaded gmsh-first both work, so the driver's silent setup imports gmsh on darwin before
any cell can import anything else.
"""
from __future__ import annotations

import sys
import types

import pytest
from conftest import needs_a_kernel

from openreynolds.backend import kernel as kernel_mod


def _driver_scope() -> dict:
    """The driver as the workspace runs it, loaded here without starting anything."""
    scope: dict = {"__name__": "driver", "__file__": __file__}
    exec(compile(kernel_mod._DRIVER, "driver.py", "exec"), scope)
    return scope


class _Client:
    def start_channels(self):
        pass

    def wait_for_ready(self, timeout):
        pass


class _Manager:
    def client(self):
        return _Client()


def _setup_cells(platform: str) -> tuple[list[str], dict]:
    """What `Driver.connect` runs silently on `platform`, and the driver's own names."""
    scope = _driver_scope()
    scope["sys"] = types.SimpleNamespace(platform=platform)
    driver = scope["Driver"]()
    driver.km = _Manager()
    ran: list[str] = []
    driver.silent = ran.append
    driver.connect()
    return ran, scope


def test_gmsh_is_loaded_before_the_first_cell_on_macos():
    ran, scope = _setup_cells("darwin")
    assert ran == ["%matplotlib inline", scope["GMSH_FIRST"]]
    assert "__import__('gmsh')" in scope["GMSH_FIRST"]


def test_no_other_platform_pays_for_the_import():
    """Linux and the image load the two in either order, and gmsh takes its time."""
    ran, _ = _setup_cells("linux")
    assert ran == ["%matplotlib inline"]


def test_the_setup_is_quiet_without_gmsh_and_leaves_no_name_behind(monkeypatch):
    """A workspace without gmsh still runs cells, and the session's namespace is the
    desk's: a `gmsh` it did not import would be a binding the cell log cannot explain."""
    code = _driver_scope()["GMSH_FIRST"]

    monkeypatch.setitem(sys.modules, "gmsh", None)  # `import gmsh` raises ImportError
    absent: dict = {}
    exec(code, absent)
    assert set(absent) == {"__builtins__"}

    monkeypatch.setitem(sys.modules, "gmsh", types.ModuleType("gmsh"))
    present: dict = {}
    exec(code, present)
    assert set(present) == {"__builtins__"}


@needs_a_kernel
def test_a_gmsh_boolean_answers_in_a_session_that_built_a_part_first(tmp_path):
    """The session the recipe produces, cell by cell, on whatever machine this is."""
    from openreynolds.backend.local import LocalBackend

    desk = LocalBackend(root=tmp_path / "work", bashrc="")
    try:
        desk.exec("mkdir -p case")
        desk.kernel_start(f"{desk.workspace_root}/case")
        have = desk.kernel_run(
            "import importlib.util as u\n"
            "print(all(u.find_spec(n) for n in ('build123d', 'gmsh')))", 60)
        if have.stdout.strip() != "True":
            pytest.skip("build123d and gmsh are not both in this workspace's python3")

        built = desk.kernel_run(
            "import build123d\n"
            "part = build123d.Box(1, 1, 1) - build123d.Cylinder(0.2, 1)\n"
            "print(round(part.volume, 3))", 120)
        assert built.ok and built.stdout.strip() == "0.874", built.error

        cut = desk.kernel_run(
            "import gmsh\n"
            "gmsh.initialize(interruptible=False)\n"
            "gmsh.option.setNumber('General.Terminal', 0)\n"
            "a = gmsh.model.occ.addDisk(0, 0, 0, 0.1, 0.1)\n"
            "b = gmsh.model.occ.addDisk(0, 0, 0, 0.03, 0.03)\n"
            "gmsh.model.occ.cut([(2, a)], [(2, b)])\n"
            "gmsh.model.occ.synchronize()\n"
            "print(len(gmsh.model.getEntities(2)), 'surface')\n"
            "gmsh.finalize()", 60)
        assert not cut.still_running, "the kernel died on the boolean: the cell never answered"
        assert cut.ok and cut.stdout.strip() == "1 surface", cut.error

        kept = desk.kernel_run("print(round(part.volume, 3))", 60)
        assert kept.ok and kept.stdout.strip() == "0.874", "the part outlived the mesh step"
    finally:
        desk.close()
