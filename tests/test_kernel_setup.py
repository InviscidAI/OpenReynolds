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
    assert ran == ["%matplotlib inline", scope["GMSH_FIRST"], scope["OCP_OLD_NAMES"]]
    assert "__import__('gmsh')" in scope["GMSH_FIRST"]


def test_no_other_platform_pays_for_the_import():
    """Linux and the image load the two in either order, and gmsh takes its time."""
    ran, scope = _setup_cells("linux")
    assert ran == ["%matplotlib inline", scope["OCP_OLD_NAMES"]]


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


# -- the OCP 7.x names (#332) --------------------------------------------------
#
# The image has OCP 8, where `TopoDS.Solid_s` and `TopTools_ListOfShape` are gone, and
# an agent writes them from memory anyway. A stand-in OCP 8, shaped like the wheel so
# this runs on a machine with OCP 7 or none: an `OCP.OCP` holding everything (the
# wheel's extension module), an `OCP/__init__` that star-imports it, and thin packages
# that re-export one submodule each. Its `TopoDS` has only the bare downcasts and its
# `TopTools` no typedefs. Each check runs in a fresh interpreter, because the hook goes
# on `sys.meta_path` and stays there.

_SUBMODULES = ("TopoDS", "TopTools", "TColgp", "TColStd", "collections", "Bnd")
_FAKE_OCP = {
    "OCP/__init__.py": "from OCP.OCP import *\n",
    "OCP/OCP/__init__.py": "from . import " + ", ".join(_SUBMODULES) + "\n",
    "OCP/OCP/TopoDS.py": (
        "class TopoDS:\n"
        + "".join(f"    {k} = staticmethod(lambda s: ('{k}', s))\n"
                  for k in ("Edge", "Face", "Wire", "Vertex", "Shell", "Solid",
                            "Compound", "CompSolid"))
    ),
    "OCP/OCP/TopTools.py": "class TopTools_ShapeMapHasher: pass\n",
    "OCP/OCP/TColgp.py": "",
    # OCP 8's Bnd_Box: Get() can't convert its return value (#345).
    "OCP/OCP/Bnd.py": (
        "class _P:\n"
        "    def __init__(self, *v): self.v = v\n"
        "    def X(self): return self.v[0]\n"
        "    def Y(self): return self.v[1]\n"
        "    def Z(self): return self.v[2]\n"
        "class Bnd_Box:\n"
        "    def __init__(self): self.c = None\n"
        "    def Update(self, *c): self.c = c\n"
        "    def CornerMin(self): return _P(*self.c[:3])\n"
        "    def CornerMax(self): return _P(*self.c[3:])\n"
        "    def Get(self):\n"
        "        raise TypeError('Unable to convert function return value to a Python type')\n"
        "class Bnd_Box2d:\n"
        "    def __init__(self): self.c = None\n"
        "    def Update(self, *c): self.c = c\n"
        "    def IsVoid(self): return self.c is None\n"
        "    def GetXMin(self): return self.c[0]\n"
        "    def GetYMin(self): return self.c[1]\n"
        "    def GetXMax(self): return self.c[2]\n"
        "    def GetYMax(self): return self.c[3]\n"
        "    def Get(self):\n"
        "        raise TypeError('Unable to convert function return value to a Python type')\n"
    ),
    "OCP/OCP/TColStd.py": "",
    "OCP/OCP/collections.py": (
        "class List_TopoDS_Shape(list): pass\n"
        "class IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher(dict): pass\n"
        "class IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher(dict): pass\n"
        "class HArray1_gp_Pnt(list): pass\n"
        "class Array1_double(list): pass\n"
    ),
    **{f"OCP/{name}/__init__.py": f"from ..OCP.{name} import *\n" for name in _SUBMODULES},
}


def _in_a_fresh_python(tmp_path, cells: list[str]) -> str:
    import subprocess

    for rel, text in _FAKE_OCP.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    script = tmp_path / "session.py"
    script.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(tmp_path)!r})\n"
        + "".join(f"exec({cell!r}, globals())\n" for cell in cells),
        encoding="utf-8",
    )
    done = subprocess.run([sys.executable, "-I", str(script)], capture_output=True,
                          text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


# Every way an agent reaches the names; three of them never import the `OCP.TopoDS`
# or `OCP.TopTools` package, so a hook on those alone would miss them.
_FORMS = {
    "from OCP.TopoDS import TopoDS\nprint(TopoDS.Solid_s('s'))": "('Solid', 's')",
    "import OCP.TopoDS\nprint(OCP.TopoDS.TopoDS.Edge_s('e'))": "('Edge', 'e')",
    "import OCP\nprint(OCP.TopoDS.TopoDS.CompSolid_s('c'),"
    " OCP.TopTools.TopTools_ListOfShape.__name__)": "('CompSolid', 'c') List_TopoDS_Shape",
    "from OCP.OCP.TopoDS import TopoDS\nprint(TopoDS.Face_s('f'))": "('Face', 'f')",
    "from OCP.TopTools import *\nprint(TopTools_IndexedMapOfShape.__name__)":
        "IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher",
    "from OCP.Bnd import Bnd_Box\nb = Bnd_Box()\nb.Update(-1.0, -2.0, -3.0, 4.0, 5.0, 6.0)\nprint(b.Get())":
        "(-1.0, -2.0, -3.0, 4.0, 5.0, 6.0)",
    "from OCP.Bnd import Bnd_Box2d\nb = Bnd_Box2d()\nb.Update(-1.0, -2.0, 3.0, 4.0)\nprint(b.Get())":
        "(-1.0, -2.0, 3.0, 4.0)",
    "from OCP.TColgp import TColgp_HArray1OfPnt\nfrom OCP.TColStd import "
    "TColStd_Array1OfReal\nimport OCP.collections as c\n"
    "print(TColgp_HArray1OfPnt is c.HArray1_gp_Pnt, TColStd_Array1OfReal is c.Array1_double)":
        "True True",
}


@pytest.mark.parametrize("cell", list(_FORMS))
def test_each_way_of_reaching_a_7x_name_works_after_the_setup(tmp_path, cell):
    setup = _driver_scope()["OCP_OLD_NAMES"]
    assert _in_a_fresh_python(tmp_path, [setup, cell]) == _FORMS[cell]


@pytest.mark.parametrize("cell", list(_FORMS))
def test_without_the_setup_the_stand_in_fails_like_ocp_8(tmp_path, cell):
    """Guard on the test above: the stand-in really lacks the 7.x names."""
    missing = "TypeError: Unable to convert" if "OCP.Bnd" in cell else "AttributeError|ImportError|NameError"
    with pytest.raises(AssertionError, match=missing):
        _in_a_fresh_python(tmp_path, [cell])


def test_the_aliases_reach_an_ocp_loaded_before_the_setup(tmp_path):
    """A kernel restart is a new process, so the setup always runs before OCP loads in
    practice; this covers OCP loaded first anyway, e.g. by an IPython startup file."""
    setup = _driver_scope()["OCP_OLD_NAMES"]
    out = _in_a_fresh_python(tmp_path, [
        "import OCP.TopoDS, OCP.TopTools, OCP.Bnd\nbox = OCP.Bnd.Bnd_Box()\nbox.Update(0.0, 0.0, 0.0, 1.0, 2.0, 3.0)",
        setup,
        "from OCP.TopoDS import TopoDS\nfrom OCP.TopTools import TopTools_ListOfShape\n"
        "print(TopoDS.Face_s('f'), TopTools_ListOfShape.__name__, box.Get())",
    ])
    assert out == "('Face', 'f') List_TopoDS_Shape (0.0, 0.0, 0.0, 1.0, 2.0, 3.0)"


def test_a_name_that_never_existed_still_fails_and_the_setup_binds_nothing(tmp_path):
    setup = _driver_scope()["OCP_OLD_NAMES"]
    out = _in_a_fresh_python(tmp_path, [
        "before = set(globals())",
        setup,
        "print(sorted(set(globals()) - before - {'before'}))\n"
        "import OCP.TopTools\n"
        "try:\n    OCP.TopTools.TopTools_NoSuchThing\nexcept AttributeError:\n"
        "    print('AttributeError')\n",
    ])
    assert out.splitlines() == ["[]", "AttributeError"]


def test_the_aliases_are_the_names_the_brief_lists():
    """`b123d_api` documents the renames; the kernel must alias the same ones."""
    from openreynolds.toolbox import b123d_api as api

    assert set(kernel_mod.OCP_OLD_DOWNCASTS) == set(api.DOWNCASTS)
    aliased = {(module, old, new) for module, names in kernel_mod.OCP_OLD_TYPEDEFS.items()
               for old, new in names.items()}
    assert aliased == {(gone_module, gone, write)
                       for write, module, gone, gone_module, _ in api.OCP_RENAMED
                       if module == "OCP.collections"}


@pytest.mark.parametrize("name, corners", [("Bnd_Box", "0.0, 0.0, 0.0, 1.0, 1.0, 1.0"),
                                           ("Bnd_Box2d", "0.0, 0.0, 1.0, 1.0")])
def test_a_bnd_box_get_that_works_is_left_alone(tmp_path, monkeypatch, name, corners):
    """On an OCP whose Get converts its value again, the binding's own Get stays."""
    setup = _driver_scope()["OCP_OLD_NAMES"]
    working = _FAKE_OCP["OCP/OCP/Bnd.py"].replace(
        "        raise TypeError('Unable to convert function return value to a Python type')\n",
        "        return 'own'\n")
    assert working != _FAKE_OCP["OCP/OCP/Bnd.py"]
    monkeypatch.setitem(_FAKE_OCP, "OCP/OCP/Bnd.py", working)
    out = _in_a_fresh_python(tmp_path, [setup, f"from OCP.Bnd import {name}\nb = {name}()\n"
                                               f"b.Update({corners})\nprint(b.Get())"])
    assert out == "own"


def test_a_bnd_probe_that_fails_otherwise_still_leaves_the_other_aliases(tmp_path, monkeypatch):
    """A Get that fails in some way the probe doesn't expect costs only the box."""
    setup = _driver_scope()["OCP_OLD_NAMES"]
    monkeypatch.setitem(_FAKE_OCP, "OCP/OCP/Bnd.py", "class Bnd_Box:\n    def __init__(self): raise RuntimeError('no')\n")
    out = _in_a_fresh_python(tmp_path, [setup, "from OCP.TopTools import TopTools_ListOfShape\n"
                                               "print(TopTools_ListOfShape.__name__)"])
    assert out == "List_TopoDS_Shape"


def test_an_empty_bnd_box2d_still_raises(tmp_path):
    """Its GetXMin and the rest answer +-1.8e308 on an empty box; 7.x's Get raised,
    and so does the replacement (OCCT's Standard_ConstructionError; the stand-in has
    no OCP.Standard, so ValueError here)."""
    setup = _driver_scope()["OCP_OLD_NAMES"]
    out = _in_a_fresh_python(tmp_path, [setup, "from OCP.Bnd import Bnd_Box2d\ntry:\n    Bnd_Box2d().Get()\n"
                                               "except Exception as e:\n    print(type(e).__name__)"])
    assert out == "ValueError"
