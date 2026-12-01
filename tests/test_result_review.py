"""The independent reviewers of a solved answer: what reaches them, and what their word does."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from conftest import install_model as install, message, text_block, tool_block

from openreynolds import result_review as rr
from openreynolds.backend.base import ExecResult
from openreynolds.cad.review import Review, Problem
from openreynolds.config import Config
from openreynolds.llm import ToolUseBlock, Turn
from openreynolds.loop import Loop
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "openreynolds" / "toolbox"))
import case_evidence  # noqa: E402


def verdict(word, *problems, confidence="sure"):
    return Review(verdict=word, confidence=confidence,
                  problems=[Problem(what=p, seen_in="system/controlDict", why_it_matters="", severity="blocking")
                            for p in problems])


class FakePanel:
    def __init__(self, *rounds, solved=True):
        self.rounds, self.solved = list(rounds), solved
        self.asked, self.closed, self.collected = [], [], 0

    def collect(self):
        self.collected += 1
        return {"cases": ["."], "text": "FILES"} if self.solved else {"cases": []}

    def review(self, request, answer, evidence, prior=None):
        self.asked.append((request, answer, evidence, dict(prior or {})))
        out = self.rounds.pop(0)
        for role, r in out.items():
            r.round = prior[role].round + 1 if prior else 1
        return out

    def close(self, text):
        self.closed.append(text)


@pytest.fixture
def loop(ctx, store, view):
    return Loop(Config(llm_api_key="k", model="claude-opus-5"), ctx, store, view)


def run(loop, panel, *answers):
    loop.panel = panel
    install(loop, [message([tool_block("bash", {"command": "simpleFoam"}, "t1")], stop_reason="tool_use")]
            + [message([text_block(a)]) for a in answers])
    loop.say("drag of a cylinder at Re 100")
    return loop.run()


def test_a_pass_ends_the_turn_and_is_written_down(loop):
    panel = FakePanel({"numerics": verdict("pass"), "physics": verdict("pass")})
    run(loop, panel, "Cd is 1.39")
    request, answer, evidence, prior = panel.asked[0]
    assert answer == "Cd is 1.39" and evidence == "FILES" and prior == {}
    assert any("drag of a cylinder" in w for w in request)
    assert "independent review (numerics): pass" in panel.closed[0]


def test_a_confident_fail_goes_back_to_the_agent_once_and_is_reviewed_again(loop):
    panel = FakePanel({"numerics": verdict("fail", "one mesh"), "physics": verdict("pass")},
                      {"numerics": verdict("pass"), "physics": verdict("pass")})
    run(loop, panel, "Cd is 1.39", "Cd is 1.41 +- 0.02, three meshes")
    assert "one mesh" in str(loop.messages)
    assert panel.asked[1][1].startswith("Cd is 1.41") and panel.asked[1][3]["numerics"].problems
    assert len(panel.closed) == 1 and "pass" in panel.closed[0]


def test_after_the_last_round_the_answer_stands_and_the_person_is_told_what_is_open(loop):
    panel = FakePanel(*[{"numerics": verdict("fail", "one mesh"), "physics": verdict("pass")} for _ in range(2)])
    response = run(loop, panel, "Cd is 1.39", "I will not")
    assert response.text == "I will not"
    assert "FAIL" in panel.closed[0] and "treat the result as unconfirmed" in panel.closed[0]


@pytest.mark.parametrize("review", [verdict("fail", "maybe", confidence="unsure"), verdict("fail")])
def test_what_the_reviewer_would_not_bet_on_does_not_send_it_back(loop, review):
    panel = FakePanel({"numerics": review, "physics": verdict("pass")})
    run(loop, panel, "Cd is 1.39")
    assert len(panel.asked) == 1 and panel.closed


def test_a_review_that_could_not_be_done_is_not_a_pass(loop):
    panel = FakePanel({"numerics": Review(error="no model"), "physics": verdict("pass")})
    run(loop, panel, "Cd is 1.39")
    assert "independent review (numerics): NOT DONE, no model" in panel.closed[0]


def test_nothing_solved_is_not_reviewed_and_nothing_run_is_not_even_looked_at(loop):
    panel = FakePanel(solved=False)
    run(loop, panel, "here is the plan")
    assert panel.collected == 1 and not panel.asked
    install(loop, [message([text_block("hello")])])
    loop.say("hi")
    loop.run()
    assert panel.collected == 1


def test_an_answer_given_while_a_job_was_listed_is_what_is_reviewed(loop, store):
    panel = FakePanel({"numerics": verdict("pass"), "physics": verdict("pass")})
    store.record_job("j1", "simpleFoam", None)
    run(loop, panel, "Cd is 1.39")
    store.update_job("j1", status="exited")
    install(loop, [message([text_block("late notice, nothing changes")])])
    loop.say("job j1 exited")
    loop.run()
    assert "Cd is 1.39" in panel.asked[0][1] and "late notice" in panel.asked[0][1]


def test_a_running_job_is_not_an_answer_yet(loop, store):
    panel = FakePanel()
    store.record_job("j1", "simpleFoam", None)
    run(loop, panel, "launched, will report")
    assert panel.collected == 0


def test_a_fix_that_runs_in_the_background_is_still_round_two(loop, store):
    fail = {"numerics": verdict("fail", "one mesh"), "physics": verdict("pass")}
    panel = FakePanel(fail, {"numerics": verdict("fail", "one mesh"), "physics": verdict("pass")})
    loop.panel = panel
    install(loop, [message([tool_block("bash", {"command": "simpleFoam"}, "t1")], stop_reason="tool_use"),
                   message([text_block("Cd 1.39")]),
                   message([tool_block("bash", {"command": "x"}, "t2")], stop_reason="tool_use"),
                   message([text_block("running the finer mesh")]), message([text_block("Cd 1.41")])])
    real = loop._run_tool

    def runs(block):
        if block.id == "t2":
            store.record_job("j2", "simpleFoam", None)
        return real(block)

    loop._run_tool = runs
    loop.say("drag")
    loop.run()
    assert len(panel.asked) == 1
    store.update_job("j2", status="finished")
    loop.say("done")
    loop.run()
    assert len(panel.asked) == 2 and panel.closed and "round 2" in panel.closed[0]


def test_a_broken_review_never_ends_the_turn(loop):
    class Broken(FakePanel):
        def collect(self):
            raise RuntimeError("no toolbox")

    assert run(loop, Broken(), "Cd is 1.39").text == "Cd is 1.39"


# -- the real panel, over a scripted provider and a fake workspace


class Scripted:
    def __init__(self, payload):
        self.payload, self.requests = payload, []

    def stream(self, **kw):
        self.requests.append(kw)
        return Turn(content=[ToolUseBlock(id="v", name="verdict", input=self.payload)], stop_reason="tool_use")


def test_each_reviewer_gets_a_fresh_thread_its_own_brief_and_no_picture(backend, monkeypatch):
    made = []

    def make(cfg, **kw):
        made.append(Scripted({"verdict": "pass", "confidence": "sure"}))
        return made[-1]

    monkeypatch.setattr("openreynolds.cad.review.make_provider", make)
    panel = rr.Panel(Config(llm_api_key="k", model="claude-opus-5"), backend, "/work/study")
    out = panel.review(["drag of a cylinder"], "Cd is 1.39", "THE FILES")
    assert {r.verdict for r in out.values()} == {"pass"} and set(out) == {"numerics", "physics"}
    systems = {p.requests[0]["system"] for p in made}
    assert len(systems) == 2
    for p in made:
        content = p.requests[0]["messages"][0]["content"]
        assert [c["type"] for c in content] == ["text"]
        assert "THE FILES" in content[0]["text"] and "> drag of a cylinder" in content[0]["text"]


def test_the_evidence_comes_back_through_a_file_and_an_empty_study_is_empty(backend):
    panel = rr.Panel(Config(llm_api_key="k", model="claude-opus-5"), backend, "/work/study", make=lambda *a, **k: None)
    backend.exec_result = ExecResult(3, "", False, None)
    assert panel.collect() == {"cases": []}
    backend.exec_result = ExecResult(0, "", False, None)
    backend.files["/work/study/.evidence.json"] = json.dumps({"cases": ["a"], "text": "x" * 80_000}).encode()
    assert len(panel.collect()["text"]) == 80_000
    backend.exec_result = ExecResult(1, "Traceback", False, None)
    with pytest.raises(RuntimeError):
        panel.collect()


# -- the evidence page


def a_case(root: Path, name="fine", solved=True) -> Path:
    c = root / name
    for d in ("system", "constant", "0", *(["200"] if solved else [])):
        (c / d).mkdir(parents=True)
    (c / "system" / "controlDict").write_text("/* banner */\nFoamFile { object controlDict; }\napplication simpleFoam; // x\n")
    (c / "constant" / "transportProperties").write_text("nu 1e-05;\n")
    (c / "0" / "U").write_text("internalField nonuniform List<vector>\n2\n(\n(1 0 0)\n(1 0 0)\n)\n;\n"
                               "boundaryField { inlet { type fixedValue; value uniform (10 0 0); } }\n")
    (c / "log.simpleFoam").write_text("Time = 200\nsmoothSolver:  Solving for Ux, Initial residual = 1e-06\nEnd\n")
    pp = c / "postProcessing" / "forces" / "0"
    pp.mkdir(parents=True)
    (pp / "coefficient.dat").write_text("# Time Cd\n" + "".join(f"{i} {1 + i / 100}\n" for i in range(100)))
    return c


def test_the_page_holds_the_files_and_what_code_settles(tmp_path):
    a_case(tmp_path)
    a_case(tmp_path, "unsolved", solved=False)
    found = case_evidence.collect(tmp_path)
    text = found["text"]
    assert found["cases"] == ["fine"]
    for bit in ("application simpleFoam;", "nu 1e-05;", "(10 0 0)", "(values left out)", "NOT DONE  mesh", "99 1.99", "End"):
        assert bit in text, bit
    assert "banner" not in text and "unsolved" not in text


def test_the_stamp_keeps_a_reviewed_case_from_being_reviewed_again(tmp_path, capsys):
    c = a_case(tmp_path)
    stamp = tmp_path / ".reviewed"
    stamp.write_text("")
    os.utime(c / "200", (1, 1))
    assert case_evidence.main([str(tmp_path), "--stamp", str(stamp)]) == 3
    os.utime(c / "200", (4e9, 4e9))
    assert case_evidence.main([str(tmp_path), "--stamp", str(stamp)]) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["cases"] == ["fine"]


def test_it_is_off_until_asked_for(monkeypatch):
    monkeypatch.delenv("OPENREYNOLDS_RESULT_REVIEW", raising=False)
    assert Config.load().result_review is False
    monkeypatch.setenv("OPENREYNOLDS_RESULT_REVIEW", "1")
    assert Config.load().result_review is True
