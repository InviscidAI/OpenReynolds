"""The mesh desk: one bash block a step, a picture back, and a finish it cannot declare.

What these pin is the harness, not the model: that a command is taken out of a message
and run, that a render the command wrote comes back attached, that older pictures fall
out of the thread and their words do not, that `echo MESH_DONE` is checked rather than
believed, and that a budget ends a run that is going nowhere.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

import json

from openreynolds import images
from openreynolds.backend.base import ExecResult
from openreynolds.config import Config
from openreynolds.llm import ProviderError, TextBlock, Turn
from openreynolds.mesher import MESH_DONE, Mesher, parse_action, system_prompt, task_message
from openreynolds.mesher import check as check_mod
from openreynolds.mesher.agent import KEEP_IMAGES, _evict

PNG = images.attachment(b"\x89PNG\r\n\x1a\n" + b"0" * 64, "image/png")["source"]["data"]
RAW_PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 64

OK_JSON = (
    '{"polymesh": true, "cells": 3750, "faces": 15000, "points": 7600, '
    '"bounds": [0, 0, 0, 0.1, 0.05, 0.001], "two_d": true, '
    '"patches": [{"name": "inlet", "type": "patch", "nFaces": 20, "area": 0.0001, '
    '"center": [0, 0.025, 0.0005], "normal": [-1, 0, 0]}, '
    '{"name": "outlet", "type": "patch", "nFaces": 20}, '
    '{"name": "walls", "type": "wall", "nFaces": 400}], '
    '"build": ["Allmesh", "build.py"], "checkmesh": "Mesh OK.", "checkmesh_ok": true, '
    '"metrics": {"max_non_orthogonality": 12.4}, "render": "renders/mesh_look.png"}'
)

OK_PAYLOAD = json.loads(OK_JSON)

NOT_YET_JSON = '{"polymesh": false, "patches": [], "build": [], "checkmesh_ok": false}'


class ScriptedProvider:
    """Replays turns; repeats the last one if the loop keeps asking.

    The thread it is handed is one mutable list the loop keeps appending to, so each
    call is snapshotted -- a test that reads `calls[1]` wants what was sent then.
    """

    name = "anthropic"

    def __init__(self, texts, delay: float = 0.0):
        self.texts = list(texts)
        self.delay = delay
        self.calls: list[dict] = []

    def stream(self, **kwargs):
        if self.delay:
            time.sleep(self.delay)
        self.calls.append({**kwargs, "messages": [dict(m) for m in kwargs["messages"]]})
        text = self.texts.pop(0) if len(self.texts) > 1 else self.texts[0]
        if isinstance(text, Exception):
            raise text
        return Turn(content=[TextBlock(text=text)], provider=self.name,
                    tokens={"input": 10, "output": 5})


def block(cmd: str, prose: str = "") -> str:
    return f"{prose}\n```bash\n{cmd}\n```"


def mesher(backend, store, texts, delay: float = 0.0, interject=None, **cfg_kwargs):
    cfg = Config(llm_api_key="k", model="claude-opus-5", **cfg_kwargs)
    desk = Mesher(cfg, backend, store, "/work/study", interject=interject)
    desk.provider = ScriptedProvider(texts, delay=delay)
    return desk


def says(*lines):
    """An `interject` that hands over one line per call, then nothing."""
    pending = list(lines)
    return lambda: pending.pop(0) if pending else None


def answers(backend, mapping, default=ExecResult(0, "", False, None)):
    """Route exec by a substring of the command, so tests read as intent."""
    real = backend.exec

    def routed(cmd, cwd=None, timeout_s=120, *, background=False):
        real(cmd, cwd, timeout_s, background=background)
        for needle, result in mapping.items():
            if needle in cmd:
                return result
        return default

    backend.exec = routed
    return backend


# -- reading a message ---------------------------------------------------------


def test_the_one_bash_block_is_the_action():
    assert parse_action("thinking\n```bash\nls -la\n```")[0] == "ls -la"
    assert parse_action("```sh\npwd\n```")[0] == "pwd"


def test_no_block_and_two_blocks_are_both_told_what_happened():
    cmd, complaint = parse_action("I will now consider the geometry at length.")
    assert cmd == "" and "no bash block" in complaint
    cmd, complaint = parse_action("```bash\na\n```\nand\n```bash\nb\n```")
    assert cmd == "" and "2 bash blocks" in complaint and "none of them ran" in complaint


def test_a_message_with_no_block_costs_a_turn_and_not_a_step(backend, store):
    """The complaint goes back and the run continues -- it is a nudge, not a failure."""
    desk = mesher(backend, store, ["no command here", block(f"echo {MESH_DONE}")])
    answers(backend, {"mesh_look.py": ExecResult(0, OK_JSON, False, None)})
    result = desk.run("a duct")
    assert result.ok
    assert result.steps == []
    assert "no bash block" in desk.provider.calls[1]["messages"][-1]["content"][0]["text"]


# -- running one --------------------------------------------------------------


def test_a_step_runs_in_the_case_directory_and_reports_the_exit_code(backend, store):
    desk = mesher(backend, store, [block("python3 build.py"), block(f"echo {MESH_DONE}")])
    answers(backend, {"build.py": ExecResult(2, "Traceback: boom", False, None),
                      "mesh_look.py": ExecResult(0, OK_JSON, False, None)})
    result = desk.run("a duct", case="valve")
    assert result.case_rel == "valve" and result.case_dir == "/work/study/valve"
    assert backend.execs[0] == "mkdir -p /work/study/valve"
    step = result.steps[0]
    assert step.cmd == "python3 build.py" and step.exit_code == 2
    observation = desk.provider.calls[1]["messages"][-1]["content"][0]["text"]
    assert observation.startswith("exit 2")
    assert "Traceback: boom" in observation


def test_a_png_the_command_named_comes_back_as_a_picture(backend, store):
    desk = mesher(backend, store, [block("python3 mesh_look.py . --out look.png"),
                                   block(f"echo {MESH_DONE}")])
    answers(backend, {"mesh_look.py . --out look.png": ExecResult(0, "drawn", False, None),
                      "--json": ExecResult(0, OK_JSON, False, None)})
    backend.files["/work/study/mesh/look.png"] = RAW_PNG
    result = desk.run("a duct")
    assert result.steps[0].image == "/work/study/mesh/look.png"
    blocks = desk.provider.calls[1]["messages"][-1]["content"]
    assert [b["type"] for b in blocks] == ["text", "image"]
    assert blocks[1]["source"]["media_type"] == "image/png"


@pytest.mark.parametrize("named,written", [
    ("../renders/look.png", "/work/study/renders/look.png"),
    ("./look.png", "/work/study/mesh/look.png"),
    (".look.png", "/work/study/mesh/.look.png"),
    ("/work/study/renders/look.png", "/work/study/renders/look.png"),
])
def test_a_png_named_relative_to_the_case_is_found_where_it_was_written(backend, store,
                                                                         named, written):
    """The path is resolved against the case, not stripped of leading dots and slashes:
    `lstrip('./')` turned `../renders/look.png` into `renders/look.png` inside the case,
    so a picture drawn one folder up never came back, and a file that happened to sit at
    the stripped path would have come back in its place."""
    desk = mesher(backend, store, [block(f"python3 mesh_look.py . --out {named}"),
                                   block(f"echo {MESH_DONE}")])
    answers(backend, {"--out": ExecResult(0, "drawn", False, None),
                      "--json": ExecResult(0, OK_JSON, False, None)})
    backend.files[written] = RAW_PNG
    result = desk.run("a duct")
    assert result.steps[0].image == written
    assert [b["type"] for b in desk.provider.calls[1]["messages"][-1]["content"]] == ["text", "image"]


def test_a_png_that_was_never_written_is_simply_not_attached(backend, store):
    desk = mesher(backend, store, [block("echo would draw look.png"),
                                   block(f"echo {MESH_DONE}")])
    answers(backend, {"mesh_look.py": ExecResult(0, OK_JSON, False, None)})
    result = desk.run("a duct")
    assert result.steps[0].image == ""
    assert [b["type"] for b in desk.provider.calls[1]["messages"][-1]["content"]] == ["text"]


def test_a_command_promoted_to_a_job_says_so_rather_than_looking_finished(backend, store):
    """The hosted workspace moves a long command to a detached job and answers with no
    exit code (`ExecResult.promoted`; it used to answer 0). Read as "it finished" that
    is a mesh nobody waited for, and `exit None` would be read as a number."""
    desk = mesher(backend, store, [block("sh Allmesh"), block(f"echo {MESH_DONE}")])
    answers(backend, {"Allmesh": ExecResult(None, "", False, None, job_id="job-7", promoted=True),
                      "mesh_look.py": ExecResult(0, OK_JSON, False, None)})
    desk.run("a duct")
    observation = desk.provider.calls[1]["messages"][-1]["content"][0]["text"]
    assert "job-7" in observation and "do not start it again" in observation
    assert observation.startswith("no exit code yet: running as job job-7")
    assert "exit 0" not in observation and "exit None" not in observation


def test_a_workspace_that_refuses_a_command_does_not_end_the_run(backend, store):
    def boom(cmd, cwd=None, timeout_s=120, *, background=False):
        if "build.py" in cmd:
            raise RuntimeError("sandbox gone")
        return ExecResult(0, OK_JSON, False, None)

    desk = mesher(backend, store, [block("python3 build.py"), block(f"echo {MESH_DONE}")])
    backend.exec = boom
    result = desk.run("a duct")
    assert result.steps[0].exit_code == -1
    assert result.ok


def test_a_picture_that_has_not_changed_is_not_sent_again(backend, store):
    """A command that merely mentions an old render -- a `cat` of a build script, an
    `ls` -- would otherwise put the previous picture in front of the desk as if this
    command had just drawn it. The harness telling the model it is looking at
    something current when it is not is the exact mistake this segment exists to end."""
    desk = mesher(backend, store, [block("python3 mesh_look.py . --out look.png"),
                                   block("cat build.py  # writes look.png? no"),
                                   block(f"echo {MESH_DONE}")])
    answers(backend, {"mesh_look.py": ExecResult(0, "drawn", False, None),
                      "--json": ExecResult(0, OK_JSON, False, None)})
    backend.files["/work/study/mesh/look.png"] = RAW_PNG
    result = desk.run("a duct")
    assert result.steps[0].image == "/work/study/mesh/look.png"
    assert result.steps[1].image == ""
    second = desk.provider.calls[2]["messages"][-1]["content"]
    assert [b["type"] for b in second] == ["text"]


def test_a_picture_that_changed_is_sent_again(backend, store):
    sizes = {"n": 0}

    def stat(path):
        sizes["n"] += 1
        return SimpleNamespace(path=path, type="regular file", size=len(RAW_PNG),
                               mtime=sizes["n"], is_dir=False, entries=[])

    desk = mesher(backend, store, [block("python3 mesh_look.py . --out look.png"),
                                   block("python3 mesh_look.py . --out look.png"),
                                   block(f"echo {MESH_DONE}")])
    answers(backend, {"mesh_look.py . --out": ExecResult(0, "drawn", False, None),
                      "--json": ExecResult(0, OK_JSON, False, None)})
    backend.files["/work/study/mesh/look.png"] = RAW_PNG
    backend.stat = stat
    result = desk.run("a duct")
    assert result.steps[0].image and result.steps[1].image


def test_an_overloaded_endpoint_is_tried_once_more(backend, store, monkeypatch):
    """A desk five minutes into a mesh cannot resume -- the next call starts a clean
    thread -- so losing one to a 529 is expensive. A 400 is not retried: it is a fact
    about the request."""
    monkeypatch.setattr("openreynolds.mesher.agent.RETRY_PAUSE_S", 0)
    desk = mesher(backend, store, [ProviderError("529 overloaded", 529),
                                   block(f"echo {MESH_DONE}")])
    answers(backend, {"mesh_look.py": ExecResult(0, OK_JSON, False, None)})
    result = desk.run("a duct")
    assert result.ok and not result.error

    desk = mesher(backend, store, [ProviderError("400 bad request", 400),
                                   block(f"echo {MESH_DONE}")])
    answers(backend, {"mesh_look.py": ExecResult(0, OK_JSON, False, None)})
    result = desk.run("a duct")
    assert result.stopped == "provider" and "400" in result.error


# -- the finish ---------------------------------------------------------------


def test_the_token_in_a_comment_is_not_a_finish(backend, store):
    """The brief hands the desk the word, so it writes the word -- in a comment above
    the command it actually wants run. Matching the word anywhere meant that command
    was never executed and the check's refusal came back as the answer to it."""
    desk = mesher(backend, store, [
        block("# will echo MESH_DONE once checkMesh passes\npython3 build.py"),
        block(f"echo {MESH_DONE}")])
    answers(backend, {"build.py": ExecResult(0, "built", False, None),
                      "mesh_look.py": ExecResult(0, OK_JSON, False, None)})
    result = desk.run("a duct")
    assert [s.cmd.splitlines()[-1] for s in result.steps] == ["python3 build.py"]
    assert result.ok


@pytest.mark.parametrize("cmd,finishes", [
    (f"echo {MESH_DONE}", True),
    (f'echo "{MESH_DONE}"', True),
    (f"  echo   {MESH_DONE}  ", True),
    (f"echo {MESH_DONE} && ls", False),
    (f"echo 'not {MESH_DONE} yet'", False),
    (f"# {MESH_DONE}\nls", False),
])
def test_what_counts_as_saying_done(cmd, finishes):
    from openreynolds.mesher.agent import _is_finish

    assert _is_finish(cmd) is finishes


def test_done_is_checked_not_believed(backend, store):
    """The whole point of the gate: the desk says done, the machine says otherwise,
    and the run continues with the reason in front of it."""
    desk = mesher(backend, store, [block(f"echo {MESH_DONE}", "built it"),
                                   block("python3 build.py"),
                                   block(f"echo {MESH_DONE}", "now it is real")])
    calls = {"n": 0}

    def routed(cmd, cwd=None, timeout_s=120, *, background=False):
        if "mesh_look.py" in cmd:
            calls["n"] += 1
            return ExecResult(0, NOT_YET_JSON if calls["n"] == 1 else OK_JSON, False, None)
        return ExecResult(0, "", False, None)

    backend.exec = routed
    result = desk.run("a duct")
    assert result.ok
    assert calls["n"] == 2
    refusal = desk.provider.calls[1]["messages"][-1]["content"][0]["text"]
    assert "did not pass" in refusal and "nothing has been meshed yet" in refusal
    assert result.summary == "now it is real"


def test_the_result_carries_the_mesh_facts_and_the_picture(backend, store):
    desk = mesher(backend, store, [block(f"echo {MESH_DONE}", "a 2D valve")])
    answers(backend, {"mesh_look.py": ExecResult(0, OK_JSON, False, None)})
    backend.files["/work/study/mesh/renders/mesh_look.png"] = RAW_PNG
    result = desk.run("a valve")
    assert result.ok and result.check.cells == 3750 and result.check.two_d
    assert result.check.render == "mesh/renders/mesh_look.png"
    assert result.png == RAW_PNG
    assert result.tokens == {"input": 10, "output": 5}
    joined = "\n".join(result.check.lines())
    assert "inlet" in joined and "normal (-1.00 +0.00 +0.00)" in joined
    assert "Mesh OK." in joined


def test_a_desk_that_has_not_meshed_anything_is_told_so(backend, store):
    """The measured failure: on the hardest prompt the desk spent its whole budget
    deriving tangent geometry in closed form and never ran a mesher at all -- 942 s,
    eight commands, nothing on disk. The same model with bash alone built the correct
    shape by drawing small scripts and checking each one."""
    from openreynolds.mesher.agent import NUDGE_AT_STEP

    desk = mesher(backend, store, [block("python3 -c 'print(1)'")],
                  mesher_max_steps=NUDGE_AT_STEP + 1)
    answers(backend, {"mesh_look.py": ExecResult(0, NOT_YET_JSON, False, None)})
    desk.run("a valve")
    said = [b.get("text", "") for call in desk.provider.calls
            for m in call["messages"] if m["role"] == "user"
            for b in m["content"] if isinstance(b, dict)]
    assert any("nothing has been meshed yet" in text for text in said)
    assert any("templates" in text for text in said)


def test_a_desk_that_is_meshing_is_left_alone(backend, store):
    from openreynolds.mesher.agent import NUDGE_AT_STEP

    desk = mesher(backend, store, [block("gmsh -3 body.geo -o body.msh")],
                  mesher_max_steps=NUDGE_AT_STEP + 1)
    answers(backend, {"mesh_look.py": ExecResult(0, NOT_YET_JSON, False, None)})
    desk.run("a valve")
    said = [b.get("text", "") for call in desk.provider.calls
            for m in call["messages"] if m["role"] == "user"
            for b in m["content"] if isinstance(b, dict)]
    assert not any("nothing has been meshed yet" in text for text in said)


# -- budgets ------------------------------------------------------------------


def test_running_out_of_steps_still_checks_what_is_on_disk(backend, store):
    """A run that never said done may still have left a mesh; it is looked at either
    way, because the one thing this desk exists to end is an unexamined mesh."""
    desk = mesher(backend, store, [block("echo working")], mesher_max_steps=3)
    answers(backend, {"mesh_look.py": ExecResult(0, OK_JSON, False, None)})
    result = desk.run("a duct")
    assert len(result.steps) == 3
    assert result.stopped == "steps"
    assert result.ok and result.check.cells == 3750


def test_running_out_of_time_stops_the_run(backend, store):
    desk = mesher(backend, store, [block("echo working")], delay=0.02,
                  mesher_max_seconds=0.01)
    answers(backend, {"mesh_look.py": ExecResult(0, NOT_YET_JSON, False, None)})
    result = desk.run("a duct")
    assert result.stopped == "time" and not result.ok


def test_a_model_failure_is_reported_rather_than_raised(backend, store):
    desk = mesher(backend, store, [ProviderError("429 overloaded", 429)])
    answers(backend, {"mesh_look.py": ExecResult(0, NOT_YET_JSON, False, None)})
    result = desk.run("a duct")
    assert not result.ok and result.stopped == "provider"
    assert "429 overloaded" in result.error


def test_a_model_failure_after_the_mesh_was_built_still_reports_the_mesh(backend, store):
    """A T10 run built 91,000 cells, hit a 400 on its next model call, and the tool
    result said "nothing was meshed" -- which is a wrong answer, not a cautious one.
    Whatever ended the run, what is on disk is looked at before anything is said."""
    desk = mesher(backend, store, [ProviderError("400 bad request", 400)])
    answers(backend, {"mesh_look.py": ExecResult(0, OK_JSON, False, None)})
    result = desk.run("a duct")
    assert result.ok and result.check.cells == 3750
    assert "400 bad request" in result.error
    from openreynolds.tools import mesh_text
    text = mesh_text(result)
    assert "already built is there and passes" in text
    assert "meshed: mesh/constant/polyMesh" in text


def test_an_empty_turn_is_not_sent_back_to_the_api(backend, store):
    """A turn that is all reasoning and no words carries an empty text block, and the
    Messages API refuses the whole next request because of it -- which ended a T09 run
    three steps into a mesh that was going fine. The empty turn is dropped and the desk
    is asked again."""
    desk = mesher(backend, store, ["", block(f"echo {MESH_DONE}")])
    answers(backend, {"mesh_look.py": ExecResult(0, OK_JSON, False, None)})
    result = desk.run("a duct")
    assert result.ok
    sent = desk.provider.calls[1]["messages"]
    assert all(m["role"] != "assistant" for m in sent)
    assert "arrived empty" in sent[-1]["content"][0]["text"]


def test_a_turn_with_words_and_an_empty_block_keeps_the_words(backend, store):
    desk = mesher(backend, store, [block("ls")], mesher_max_steps=1)
    desk.provider.texts = [block("ls")]
    answers(backend, {"mesh_look.py": ExecResult(0, NOT_YET_JSON, False, None)})

    def stream(**kwargs):
        desk.provider.calls.append({**kwargs, "messages": [dict(m) for m in kwargs["messages"]]})
        return Turn(content=[TextBlock(text=""), TextBlock(text=block("ls"))],
                    provider="anthropic", tokens={})

    desk.provider.stream = stream
    result = desk.run("a duct")
    assert [s.cmd for s in result.steps] == ["ls"]


# -- the person ---------------------------------------------------------------


def test_the_persons_own_words_travel_with_the_job(backend, store):
    """The request is the calling agent's paraphrase. What the person typed is on
    disk in the session's own transcript, and a detail dropped in the paraphrase used
    to be one the desk could not recover and did not know was missing."""
    store.append_message("user", "mesh me a tesla valve, 4 loops")
    store.append_message("assistant", "I will call the mesh desk.")
    store.append_message("user", "the loops must not touch each other")
    desk = mesher(backend, store, [block(f"echo {MESH_DONE}")])
    answers(backend, {"mesh_look.py": ExecResult(0, OK_JSON, False, None)})
    desk.run("a valve with four bypass loops")

    first = desk.provider.calls[0]["messages"][0]["content"][0]["text"]
    assert "a valve with four bypass loops" in first          # the job
    assert "mesh me a tesla valve, 4 loops" in first          # and their words
    assert "the loops must not touch each other" in first
    assert "I will call the mesh desk." not in first          # only the person's
    assert "their own words" in first


def test_a_session_with_no_transcript_still_meshes(backend, store):
    class Broken:
        def recent_messages(self, limit=30):
            raise OSError("no transcript here")

    desk = mesher(backend, Broken(), [block(f"echo {MESH_DONE}")])
    answers(backend, {"mesh_look.py": ExecResult(0, OK_JSON, False, None)})
    assert desk.run("a duct").ok


def test_a_remark_typed_mid_run_reaches_the_desk_at_the_next_step(backend, store):
    """Before this, a remark waited out the whole call -- up to fifteen minutes -- and
    then went to the calling agent, which had to start the desk again from scratch."""
    desk = mesher(backend, store, [block("python3 build.py"), block(f"echo {MESH_DONE}")],
                  interject=says(None, "actually make it 2 mm wider"))
    answers(backend, {"mesh_look.py": ExecResult(0, OK_JSON, False, None)})
    result = desk.run("a duct")

    assert result.remarks == ["actually make it 2 mm wider"]
    thread = "\n".join(
        b.get("text", "") for m in desk.provider.calls[-1]["messages"]
        if isinstance(m.get("content"), list) for b in m["content"] if isinstance(b, dict)
    )
    assert "The person watching just said" in thread
    assert "actually make it 2 mm wider" in thread
    assert "takes precedence" in thread

    # `mesh_text` is now `tools.cad_text` under its old name, and it says "CAD desk"
    # because that is the desk it renders in production. This desk is kept only until
    # C10 has measured its baseline against it; what is asserted here is that a remark
    # reaches the caller's answer, not which noun the answer uses for the desk.
    from openreynolds.tools import mesh_text
    assert "actually make it 2 mm wider" in mesh_text(result)
    assert "the user said this to the CAD desk directly" in mesh_text(result)


def test_a_remark_arriving_with_done_keeps_the_run_going(backend, store):
    """Somebody speaking in the same breath as "done" is the newer instruction, so the
    run does not close on a shape that was right one message ago."""
    checks = {"n": 0}

    def routed(cmd, cwd=None, timeout_s=120, *, background=False):
        if "mesh_look.py" in cmd:
            checks["n"] += 1
        return ExecResult(0, OK_JSON if "mesh_look.py" in cmd else "", False, None)

    backend.exec = routed
    desk = mesher(backend, store, [block(f"echo {MESH_DONE}"), block("python3 build.py"),
                                   block(f"echo {MESH_DONE}")],
                  interject=says("no, 3 mm wide"))
    result = desk.run("a duct")
    assert result.ok
    assert result.remarks == ["no, 3 mm wide"]
    assert checks["n"] == 1          # the first "done" never reached the check
    assert [s.cmd for s in result.steps] == ["python3 build.py"]


def test_a_drain_that_throws_does_not_end_the_run(backend, store):
    def broken():
        raise RuntimeError("the reader is gone")

    desk = mesher(backend, store, [block(f"echo {MESH_DONE}")], interject=broken)
    answers(backend, {"mesh_look.py": ExecResult(0, OK_JSON, False, None)})
    result = desk.run("a duct")
    assert result.ok and result.remarks == []


# -- the thread ---------------------------------------------------------------


def test_old_pictures_leave_the_thread_and_their_words_stay():
    messages = []
    for i in range(4):
        messages.append({"role": "user", "content": [
            {"type": "text", "text": f"exit 0 (step {i})"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "x"}},
        ]})
        _evict(messages)
    with_images = [m for m in messages
                   if any(b.get("type") == "image" for b in m["content"])]
    assert len(with_images) == KEEP_IMAGES
    assert all(any("exit 0 (step" in b.get("text", "") for b in m["content"]) for m in messages)
    assert any("no longer shown" in b.get("text", "") for b in messages[0]["content"])


# -- the brief ----------------------------------------------------------------


def test_the_brief_says_how_to_act_what_is_installed_and_how_it_ends():
    brief = system_prompt(240)
    assert "exactly one fenced bash block" in brief
    assert "240 s" in brief
    assert MESH_DONE in brief and "does not take your word" in brief
    assert "mesh_look.py" in brief
    for fact in ("gmsh", "build123d", "cfMesh", "No network"):
        assert fact in brief


def test_the_brief_forbids_the_two_mistakes_that_were_paid_for():
    brief = system_prompt(240)
    assert "Never assign a patch by asking where a face sits in the bounding box" in brief
    assert "Look at every shape before you believe in it." in brief


def test_the_task_message_names_the_directory_and_the_request():
    text = task_message("a 20 degree branch", "/work/s/mesh", "mesh")
    assert "a 20 degree branch" in text and "/work/s/mesh" in text


@pytest.mark.parametrize("given,expected", [
    (None, "mesh"), ("", "mesh"), ("valve", "valve"), ("../escape", "escape"),
    ("/work/etc", "work_etc"), ("a b", "a_b"),
])
def test_the_case_is_a_directory_name_under_the_study(given, expected, backend, store):
    desk = mesher(backend, store, [block(f"echo {MESH_DONE}")], mesher_max_steps=2)
    answers(backend, {"mesh_look.py": ExecResult(0, NOT_YET_JSON, False, None)})
    assert desk.run("x", case=given).case_rel == expected

# -- resolution, and the edit that changed nothing -----------------------------


def test_resolution_is_reported_and_the_same_number_means_different_things():
    """Why the check reports resolution instead of having a threshold of its own.

    These are the two real meshes that motivated the rule. The cavity has TWICE the
    resolution of the channel and is the one that was badly wrong -- 20 cells across
    missed Ghia's centreline extrema by 19% and 21%, while the channel at 10 across
    reproduced f*Re to within 2%. No single number separates them; only the physics
    does, and only the caller knows the physics.
    """
    cavity = {"bounds": [0, 0, 0, 0.1, 0.1, 0.005], "cells": 400, "two_d": True}
    channel = {"bounds": [0, 0, 0, 0.2, 0.02, 0.002], "cells": 1000, "two_d": True}
    assert [round(v, 4) for v in check_mod.resolution(cavity)] == [0.005, 20.0]
    assert [round(v, 4) for v in check_mod.resolution(channel)] == [0.002, 10.0]
    assert check_mod.resolution({"cells": 0, "bounds": []}) == (0.0, 0.0)


def test_a_resolution_the_request_names_is_enforced_and_one_it_does_not_is_not():
    assert check_mod.asked_resolution("at least 40 cells across the gap") == 40
    assert check_mod.asked_resolution("resolve it with 25 cells through the throat") == 25
    assert check_mod.asked_resolution("a duct 20 mm tall") == 0

    coarse = dict(OK_PAYLOAD, cells=400, bounds=[0, 0, 0, 0.1, 0.1, 0.005], two_d=True)
    asked = check_mod.read(coarse, request="a cavity with at least 40 cells across")
    assert not asked.ok
    assert any("at least 40 cells across" in m for m in asked.missing)

    silent = check_mod.read(coarse, request="a cavity 100 mm on a side")
    assert silent.across == 20.0
    assert not any("cells across" in m for m in silent.missing), (
        "an unstated resolution must be reported, never guessed at")


def test_a_mesh_identical_to_the_one_before_it_is_refused():
    """The silent no-op: 'make it 30 mm tall' returning the 20 mm mesh, reported clean."""
    before = {"cells": 1000, "bounds": [0, 0, 0, 0.2, 0.02, 0.002],
              "patches": [{"name": "inlet", "area": 4e-05, "nFaces": 10},
                          {"name": "outlet", "area": 4e-05, "nFaces": 10}]}
    after = dict(OK_PAYLOAD, cells=1000, bounds=[0, 0, 0, 0.2, 0.02, 0.002],
                 patches=[{"name": "inlet", "area": 4e-05, "nFaces": 10},
                          {"name": "outlet", "area": 4e-05, "nFaces": 10}])
    refused = check_mod.read(after, request="make the channel 30 mm tall", before=before)
    assert refused.unchanged
    assert not refused.ok
    assert any("IDENTICAL" in m for m in refused.missing)

    # A real edit is not refused, even when bounds and cell count are unmoved --
    # widening a cylinder inside a fixed box moves neither, so the patch areas are
    # the witness.
    widened = dict(after, patches=[{"name": "inlet", "area": 6e-05, "nFaces": 10},
                                   {"name": "outlet", "area": 4e-05, "nFaces": 10}])
    assert not check_mod.read(widened, request="wider", before=before).unchanged
    # And a first run, with nothing before it, can never trip the guard.
    assert not check_mod.read(after, request="a duct", before=None).unchanged


def test_no_snapshot_is_taken_when_the_case_has_no_mesh_in_it(backend, store):
    """The guard must not fire on bad information: every way of not knowing is {}."""
    desk = mesher(backend, store, [block(f"echo {MESH_DONE}")])
    answers(backend, {"mesh_look.py": ExecResult(0, OK_JSON, False, None)})
    result = desk.run("a duct")
    assert result.ok, "a first mesh must not be mistaken for an unchanged one"
