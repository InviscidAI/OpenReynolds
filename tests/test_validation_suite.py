"""Every validation case can be regraded from the data committed beside it.

The site publishes these numbers. A grade that cannot be recomputed from `out/` and
`reference/` is a number typed into a file, so this regrades each case and compares.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SUITE = Path(__file__).resolve().parents[1] / "benchmarks" / "validation"
CASES = sorted(p.parent for p in (SUITE / "cases").glob("*/result.json"))

KINDS = {"experiment", "correlation", "simulation", "exact"}


@pytest.mark.parametrize("case", CASES, ids=lambda p: p.name)
def test_a_case_names_the_paper_and_where_its_numbers_were_read(case):
    c = json.loads((case / "case.json").read_text(encoding="utf-8"))
    assert c["slug"] == case.name
    assert c["kind"] in KINDS
    for k in ("authors", "year", "title", "journal"):
        assert c["paper"][k], f"paper.{k}"
    for k in ("url", "how", "retrieved"):
        assert c["reference"][k], f"reference.{k}"
    assert isinstance(c["reference"]["primary_read"], bool)
    assert list((case / "reference").glob("*.csv")), "no reference data committed"
    assert (case / "fig.png").is_file()


@pytest.mark.parametrize("case", CASES, ids=lambda p: p.name)
def test_the_published_grade_is_what_the_committed_data_gives(case, tmp_path):
    pytest.importorskip("numpy")
    pytest.importorskip("matplotlib")
    work = tmp_path / case.name
    shutil.copytree(case, work)
    before = json.loads((work / "result.json").read_text(encoding="utf-8"))
    (work / "result.json").unlink()
    env = dict(os.environ, PYTHONPATH=str(SUITE), PYTHONUTF8="1", MPLBACKEND="Agg")
    r = subprocess.run([sys.executable, "grade.py"], cwd=work, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    after = json.loads((work / "result.json").read_text(encoding="utf-8"))
    assert [m["name"] for m in after["metrics"]] == [m["name"] for m in before["metrics"]]
    for a, b in zip(after["metrics"], before["metrics"]):
        for k in ("ours", "ref", "rms", "error_pct", "rms_pct"):
            if b.get(k) is not None:
                assert a[k] == pytest.approx(b[k], rel=1e-3, abs=0.02 if k.endswith("pct") else 1e-9), (a["name"], k)
    assert json.loads((work / "result.json").read_text(encoding="utf-8"))["run"].get("rc", 0) == 0


def test_no_two_cases_share_a_slug_or_a_claim_to_the_same_experiment_and_quantity():
    seen = {}
    for case in CASES:
        c = json.loads((case / "case.json").read_text(encoding="utf-8"))
        key = (c["paper"]["authors"], c["paper"]["title"], c["title"])
        assert key not in seen, f"{case.name} duplicates {seen.get(key)}"
        seen[key] = case.name


def test_every_document_says_what_the_results_say():
    """The README, AGENTS.md and the suite's own list, against a fresh write of each."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("validation_summarise", SUITE / "summarise.py")
    summarise = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(summarise)
    for path, text in summarise.documents(summarise.load()).items():
        assert path.read_text(encoding="utf-8") == text, f"{path.name}: run benchmarks/validation/summarise.py"


@pytest.mark.parametrize("case", CASES, ids=lambda p: p.name)
def test_a_result_holds_no_nan(case):
    assert "NaN" not in (case / "result.json").read_text(encoding="utf-8")
