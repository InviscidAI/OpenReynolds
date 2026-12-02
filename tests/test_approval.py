"""Putting a question to the person, and reading their answer from the same reader
every interface already feeds."""

from __future__ import annotations

import io
import json

import pytest

from conftest import RecordingView, ScriptedReader, install_model, message, text_block, tool_block
from openreynolds import cli, commands, solvers
from openreynolds.approval import LEAVING, NOBODY, Approver, Decision, choices_for
from openreynolds.backend.pending import PendingBackend
from openreynolds.browse import Browser
from openreynolds.config import Config
from openreynolds.jsonview import JsonView
from openreynolds.loop import Loop
from openreynolds.view import ConsoleView
from test_cli import finishing_jobs

pytestmark = pytest.mark.usefixtures("fast_polling")


class AskingView(RecordingView):
    def __init__(self):
        super().__init__()
        self.questions = []
        self.answers = []
        self.modes = []

    def approval(self, request_id, kind, title, detail, choices):
        self.questions.append((request_id, kind, title, detail, choices))

    def approval_done(self, request_id, outcome, note=""):
        self.answers.append((request_id, outcome, note))

    def mode(self, mode):
        self.modes.append(mode)


def ask(lines, local=None, kind="job", choices=None):
    view = AskingView()
    reader = ScriptedReader(lines)
    decision = Approver(view, reader, local=local).ask(
        kind, "Start a job: solve", "cmd: x", choices)
    return decision, view, reader


@pytest.mark.parametrize("line,approved,all_,note", [
    ("/yes", True, False, ""),
    ("/approve", True, False, ""),
    ("/y", True, False, ""),
    ("y", True, False, ""),
    ("YES", True, False, ""),
    ("ok", True, False, ""),
    ("go", True, False, ""),
    ("continue", True, False, ""),
    ("Continue.", True, False, ""),
    ("yes, continue", True, False, ""),
    ("/no", False, False, ""),
    ("/no too expensive", False, False, "too expensive"),
    ("/deny", False, False, ""),
    ("n", False, False, ""),
    ("/all", True, True, ""),
    ("/yes all", True, True, ""),
    ("a", True, True, ""),
    ("all", True, True, ""),
    ("run it on 16 cores instead", False, False, "run it on 16 cores instead"),
])
def test_answers(line, approved, all_, note):
    decision, view, _ = ask([line])
    assert (decision.approved, decision.all, decision.note) == (approved, all_, note)
    (request_id, kind, title, detail, choices), = view.questions
    assert kind == "job" and title == "Start a job: solve" and choices
    assert view.answers == [(request_id, decision.outcome, note)]


def test_outcomes_are_named():
    assert Decision(True).outcome == "approved"
    assert Decision(False).outcome == "declined"
    assert Decision(True, all=True).outcome == "approved_all"
    assert Decision(True, stage=True).outcome == "approved_stage"


@pytest.mark.parametrize("line", ["/yes stage", "/y Stage", "s", "stage", "S.", "approve stage"])
def test_a_stage_answer_approves_this_and_the_rest_of_its_stage(line):
    decision, view, _ = ask([line], choices=choices_for("job", "mesh"))
    assert (decision.approved, decision.stage, decision.all) == (True, True, False)
    assert view.answers[0][1] == "approved_stage"


@pytest.mark.parametrize("line", ["s", "stage", "/yes stage"])
def test_the_stage_words_stop_a_study_at_the_ceiling(line):
    """"s" is what people type for "stop". Only a job that offered a stage takes it as a
    stage answer; at the ceiling it is steering, which stops the study."""
    decision, view, _ = ask([line], kind="ceiling")
    if line == "/yes stage":
        assert (decision.approved, decision.stage) == (True, False)
    else:
        assert (decision.approved, decision.note) == (False, line)
    assert view.answers[0][1] != "approved_stage"


@pytest.mark.parametrize("kind", ["checkpoint", "job"])
def test_the_stage_words_are_steering_where_no_stage_is_offered(kind):
    decision, view, _ = ask(["s"], kind=kind)
    assert (decision.approved, decision.note) == (False, "s")


def test_a_job_with_a_stage_offers_approving_the_rest_of_it():
    """#217: "approve all" is the whole study; this is the rest of one stage."""
    assert choices_for("job", "mesh") == ["approve", "decline", "approve all mesh jobs",
                                          "approve all"]
    assert choices_for("job") == ["approve", "decline", "approve all"]
    assert choices_for("checkpoint", "mesh") == choices_for("checkpoint")


def test_local_commands_are_answered_and_the_question_stays_open():
    handled = []
    decision, view, _ = ask(["/status", "", "/mode", "/yes"], local=handled.append)
    assert decision.approved
    assert [c.kind for c in handled] == [commands.STATUS, commands.MODE]
    assert len(view.answers) == 1


def test_nobody_answering_declines_and_leaves_the_eof_for_the_prompt():
    decision, _, reader = ask([])
    assert not decision.approved and decision.note == NOBODY
    assert reader.get() is None


def test_leaving_declines_and_the_exit_still_happens():
    decision, _, reader = ask(["/exit"])
    assert not decision.approved and decision.note == LEAVING
    assert reader.get() == "/exit"


def test_the_json_stream_carries_the_question_and_its_answer():
    sink = io.StringIO()
    view = JsonView(sink)
    view.approval("ab12", "mesh", "Build a mesh", "a pipe", ["approve", "decline", "approve all"])
    view.approval_done("ab12", "declined", "smaller")
    view.mode("structured")
    rows = [json.loads(line) for line in sink.getvalue().splitlines()]
    assert {k: rows[0][k] for k in ("type", "id", "kind", "title", "detail", "choices")} == {
        "type": "approval", "id": "ab12", "kind": "mesh", "title": "Build a mesh",
        "detail": "a pipe", "choices": ["approve", "decline", "approve all"],
    }
    assert {k: rows[1][k] for k in ("type", "id", "outcome", "note")} == {
        "type": "approval_done", "id": "ab12", "outcome": "declined", "note": "smaller",
    }
    assert (rows[2]["type"], rows[2]["mode"], rows[2]["label"]) == ("mode", "structured", "Structured")


def test_the_plain_terminal_shows_the_question_and_how_to_answer(console):
    out = io.StringIO()
    from rich.console import Console

    view = ConsoleView(Console(file=out, width=120))
    view.approval("ab12", "job", "Start a job: solve", "cmd: simpleFoam", ["approve"])
    view.approval_done("ab12", "approved_all")
    text = out.getvalue()
    assert "Start a job: solve" in text and "cmd: simpleFoam" in text
    assert "y approve" in text and "a approve all" in text
    assert "full auto" in text


def test_the_plain_terminal_offers_the_stage_only_when_there_is_one(console):
    out = io.StringIO()
    from rich.console import Console

    view = ConsoleView(Console(file=out, width=120))
    view.approval("ab12", "job", "Start a job: blockMesh", "stage: mesh",
                  choices_for("job", "mesh"))
    view.approval_done("ab12", "approved_stage")
    view.approval("cd34", "job", "Start a job: solve", "cmd: simpleFoam", choices_for("job"))
    first, second = out.getvalue().split("Start a job: solve")
    assert "s approve all mesh jobs" in first and "approved, and the rest of this stage" in first
    assert "s approve" not in second


class AnsweringView(AskingView):
    """Types the answer only once the question is on screen, as a person would."""

    def __init__(self, reader, answer):
        super().__init__()
        self.reader = reader
        self.answer = answer

    def approval(self, request_id, kind, title, detail, choices):
        super().approval(request_id, kind, title, detail, choices)
        self.reader._lines.append(self.answer)


def _wired(loop, ctx, store, backend, view, reader):
    browser = Browser(backend, store)
    loop.approver = Approver(view, reader, local=lambda c: cli._local(c, view, browser, store, loop))
    loop.interject = lambda: cli._typed_while_working(loop, view, browser, store, reader)
    return loop


def test_a_line_typed_before_the_question_is_an_interjection_not_its_answer(ctx, store, backend):
    """Typed while the model was still streaming the turn that ends in job_start. It
    used to be read as the answer at once: the job was declined with the message as
    the reason before the person ever saw the question."""
    reader = ScriptedReader(["does the inlet look right to you?"])
    view = AnsweringView(reader, "/yes")
    ctx.mode = "partial"
    loop = _wired(Loop(Config(llm_api_key="k", model="claude-opus-5", mode="partial"), ctx, store, view),
                  ctx, store, backend, view, reader)
    finishing_jobs(backend)
    install_model(loop, [
        message([tool_block("job_start", {"cmd": "simpleFoam", "name": "solve"})], stop_reason="tool_use"),
        message([text_block("started")]),
    ])
    loop.say("start the solve")
    loop.run()

    assert [a[1] for a in view.answers] == ["approved"]
    assert [s["cmd"] for s in backend.started] == ["simpleFoam"]
    carrier = next(m for m in loop.messages if m["role"] == "user" and isinstance(m["content"], list))
    assert carrier["content"][0]["type"] == "tool_result" and not carrier["content"][0].get("is_error")
    assert any(b.get("type") == "text" and "does the inlet look right" in b.get("text", "")
               for b in carrier["content"]), "the words reach the model as an interjection"


def test_a_mode_switch_typed_during_one_call_governs_the_next_in_the_same_turn(ctx, store, backend):
    """One turn asks for [bash, job_start]; `/mode partial` is typed while the bash
    runs. The switch applies from the next tool call, so the job is put to the person."""
    reader = ScriptedReader([])
    view = AnsweringView(reader, "/no not yet")
    loop = _wired(Loop(Config(llm_api_key="k", model="claude-opus-5"), ctx, store, view),
                  ctx, store, backend, view, reader)
    finishing_jobs(backend)
    real = loop._dispatch

    def dispatching(block, tool_input):
        if block.name == "bash":
            reader._lines.append("/mode partial")
        return real(block, tool_input)

    loop._dispatch = dispatching
    install_model(loop, [
        message([tool_block("bash", {"cmd": "ls"}, "tu_1"),
                 tool_block("job_start", {"cmd": "simpleFoam", "name": "solve"}, "tu_2")],
                stop_reason="tool_use"),
        message([text_block("waiting")]),
    ])
    loop.say("go")
    loop.run()

    assert ctx.mode == "partial"
    assert [q[1] for q in view.questions] == ["job"]
    assert view.answers[0][1:] == ("declined", "not yet")
    assert backend.started == []


def test_leaving_at_a_question_ends_the_turn_without_asking_the_model_again(ctx, store, backend):
    """`/exit` typed to an open question declines the call and is put back, as before;
    the loop's next drain meets the put-back line, so the turn ends there -- the model
    is not asked for the reply nobody would read -- and the session follows."""
    from openreynolds.loop import LEFT_MID_TURN

    reader = ScriptedReader([])
    view = AnsweringView(reader, "/exit")
    ctx.mode = "partial"
    loop = _wired(Loop(Config(llm_api_key="k", model="claude-opus-5", mode="partial"), ctx, store, view),
                  ctx, store, backend, view, reader)
    fake = install_model(loop, [
        message([tool_block("job_start", {"cmd": "simpleFoam", "name": "solve"})], stop_reason="tool_use"),
        message([text_block("understood, leaving it")]),
    ])
    loop.say("start the solve")
    loop.run()

    assert [a[1:] for a in view.answers] == [("declined", LEAVING)]
    assert backend.started == []
    assert len(fake.calls) == 1, "the model was not asked again"
    assert loop.leaving is True
    carrier = next(m for m in loop.messages if m["role"] == "user" and isinstance(m["content"], list))
    assert carrier["content"][0]["is_error"] and LEAVING in carrier["content"][0]["content"]
    assert carrier["content"][-1]["text"].endswith(LEFT_MID_TURN)
    assert reader.poll() == "/exit", "still there for the prompt, as before"


def test_a_partial_session_waits_for_yes_before_starting_the_job(ctx, store, backend):
    """End to end through the interactive loop: the question is answered by the same
    reader the prompt reads, and the job starts only after the "/yes"."""
    view = AskingView()
    loop = Loop(Config(llm_api_key="k", model="claude-opus-5", mode="partial"), ctx, store, view)
    ctx.mode = "partial"
    finishing_jobs(backend)
    reader = ScriptedReader(["start the solve", "/yes", "/exit"])
    browser = Browser(backend, store)
    loop.approver = Approver(view, reader, local=lambda c: cli._local(c, view, browser, store, loop))
    install_model(loop, [
        message([tool_block("job_start", {"cmd": "simpleFoam", "name": "solve"})],
                stop_reason="tool_use"),
        message([text_block("the solve is running")]),
    ])

    cli._run_interactive(loop, backend, store, view, browser, reader)

    assert [q[1] for q in view.questions] == ["job"]
    assert view.answers[0][1] == "approved"
    assert [s["cmd"] for s in backend.started] == ["simpleFoam"]


def test_a_side_question_while_a_question_is_open_leaves_it_open():
    """A side question is by definition not an answer to anything in the conversation:
    it goes to the side chat, and the question waits for a real answer."""
    asked = []
    view = AskingView()
    reader = ScriptedReader(["/btw how much will this cost?", "/yes"])

    decision = Approver(view, reader, side=asked.append).ask("job", "Start a job: solve", "cmd: x")

    assert asked == ["how much will this cost?"]
    assert decision.approved


def test_a_side_question_with_side_questions_off_still_leaves_it_open():
    said = []
    decision, _, _ = ask(["/btw how much?", "/no"], local=said.append)
    assert [c.kind for c in said] == [commands.ASIDE]
    assert not decision.approved and decision.note == ""


@pytest.mark.parametrize("shape,line", [
    (None, "Runs on this computer."),
    ({}, "Runs on your Reynolds cloud workspace, not this computer."),
    ({"cpu": 8.0, "mem_gb": 32.0},
     "Runs on your Reynolds cloud workspace (8 vCPU, 32 GB), not this computer."),
])
def test_the_job_question_says_where_the_job_runs(ctx, store, backend, shape, line):
    """A person approving mesh retries believed they were running on their own laptop."""
    view = AskingView()
    loop = Loop(Config(llm_api_key="k", model="claude-opus-5", mode="partial"), ctx, store, view)
    ctx.mode = "partial"
    loop.approver = Approver(view, ScriptedReader(["/yes"]))
    backend.workspace_shape = lambda: shape

    assert loop._consult("job_start", {"cmd": "blockMesh"}) is None

    assert view.questions[0][3].splitlines()[0] == line


def test_a_workspace_still_starting_is_in_the_cloud_with_no_size_yet():
    """Answered at once: the question must not wait for the machine."""
    assert PendingBackend("inst-1").workspace_shape() == {}


@pytest.mark.parametrize("tool_input,stage", [
    ({"cmd": "blockMesh", "stage": "mesh"}, ["stage: mesh"]),
    ({"cmd": "blockMesh", "stage": " mesh\n"}, ["stage: mesh"]),
    ({"cmd": "blockMesh", "stage": "  "}, []),
    ({"cmd": "blockMesh"}, []),
])
def test_the_job_question_names_the_stage_the_agent_gave_it(ctx, store, backend,
                                                            tool_input, stage):
    """#217: approving a meshing stage one job at a time. The stage is the agent's
    label, so the person can scope an approval to it; a job given none has none, and
    nothing here works one out from the command."""
    view = AskingView()
    loop = Loop(Config(llm_api_key="k", model="claude-opus-5", mode="partial"), ctx, store, view)
    ctx.mode = "partial"
    loop.approver = Approver(view, ScriptedReader(["/yes"]))

    assert loop._consult("job_start", tool_input) is None

    lines = view.questions[0][3].splitlines()
    assert [line for line in lines if line.startswith("stage:")] == stage


def test_every_job_start_offers_a_stage_and_none_requires_it():
    from openreynolds.tools import FELIX_TOOLS, TOOLS

    for tools in (TOOLS, FELIX_TOOLS):
        schema = next(t for t in tools if t["name"] == "job_start")["input_schema"]
        assert schema["properties"]["stage"]["type"] == "string"
        assert "stage" not in schema["required"]
        # One label for a whole stage, or a checkMesh retry ends a mesh approval (#217).
        assert "checkMesh" in schema["properties"]["stage"]["description"]


def test_the_session_reads_as_waiting_while_the_workspace_size_is_asked_for(
        ctx, store, backend):
    """The size is a network call on a hosted workspace; before this the view showed
    nothing at all for those seconds, ahead of the question."""
    class Progress:
        def __init__(self):
            self.kind = None

        def begin(self, kind, label="", **facts):
            self.kind = kind

        def idle(self):
            self.kind = None

    view = AskingView()
    loop = Loop(Config(llm_api_key="k", model="claude-opus-5", mode="partial"), ctx, store, view)
    ctx.mode = "partial"
    loop.approver = Approver(view, ScriptedReader(["/yes"]))
    loop.progress = Progress()
    seen = []
    backend.workspace_shape = lambda: seen.append(loop.progress.kind) or {}

    assert loop._consult("job_start", {"cmd": "blockMesh"}) is None

    assert seen == ["waiting"]
    assert loop.progress.kind is None


def test_a_felix_job_question_gives_no_workspace_size(ctx, store, backend):
    """A Felix solve runs on a cloud GPU; the workspace's vCPU and RAM are not where
    its compute goes, so they are not put to the person as if they were."""
    view = AskingView()
    loop = Loop(Config(llm_api_key="k", model="claude-opus-5", mode="partial"), ctx, store, view)
    ctx.mode = "partial"
    ctx.solver = solvers.FELIX
    loop.approver = Approver(view, ScriptedReader(["/yes"]))
    backend.workspace_shape = lambda: pytest.fail("asked for the workspace size")

    assert loop._consult("job_start", {"cmd": "felix run case --gpu A100"}) is None

    assert view.questions[0][3].splitlines()[0] == (
        "Runs on your Reynolds cloud workspace, not this computer.")


def _partial(ctx, store, view, answers):
    loop = Loop(Config(llm_api_key="k", model="claude-opus-5", mode="partial"), ctx, store, view)
    ctx.mode = "partial"
    loop.approver = Approver(view, ScriptedReader(answers))
    return loop


def test_an_approved_stage_lets_its_later_jobs_through_unasked(ctx, store, backend):
    """#217: mesh iteration was one approval per blockMesh, snappyHexMesh and checkMesh
    retry. The stage is matched as the agent spells it, give or take case and spaces."""
    view = AskingView()
    loop = _partial(ctx, store, view, ["s"])

    assert loop._consult("job_start", {"cmd": "blockMesh", "stage": "mesh"}) is None
    assert loop._consult("job_start", {"cmd": "snappyHexMesh", "stage": " Mesh"}) is None
    assert loop._consult("job_start", {"cmd": "checkMesh", "stage": "mesh"}) is None

    assert len(view.questions) == 1
    assert "approve all mesh jobs" in view.questions[0][4]


@pytest.mark.parametrize("other", [{"stage": "solve"}, {"stage": "  "}, {}])
def test_a_job_of_another_stage_or_none_is_asked_and_ends_the_approval(
        ctx, store, backend, other):
    """A job without a stage is a change of stage too: the approval covered an unbroken
    run of one stage, and asking is the safe side of a gate on compute."""
    view = AskingView()
    loop = _partial(ctx, store, view, ["s", "/yes", "/yes"])

    assert loop._consult("job_start", {"cmd": "blockMesh", "stage": "mesh"}) is None
    assert loop._consult("job_start", {"cmd": "simpleFoam", **other}) is None
    assert loop._consult("job_start", {"cmd": "blockMesh", "stage": "mesh"}) is None

    assert len(view.questions) == 3


def test_switching_mode_ends_an_approved_stage(ctx, store, backend):
    view = AskingView()
    loop = _partial(ctx, store, view, ["s", "/yes"])

    assert loop._consult("job_start", {"cmd": "blockMesh", "stage": "mesh"}) is None
    loop.set_mode("auto")
    loop.set_mode("partial")
    assert loop._consult("job_start", {"cmd": "blockMesh", "stage": "mesh"}) is None

    assert len(view.questions) == 2


def test_a_stage_word_where_there_is_no_stage_is_steering(ctx, store, backend):
    """Nothing is offered, so "s" is the person's words, not an answer: the job does not run."""
    view = AskingView()
    loop = _partial(ctx, store, view, ["s"])

    refused = loop._consult("job_start", {"cmd": "simpleFoam"})

    assert "declined" in refused and "What they said: s" in refused
    assert view.questions[0][4] == ["approve", "decline", "approve all"]


def test_a_job_let_through_by_a_stage_says_so(ctx, store, backend):
    view = AskingView()
    loop = _partial(ctx, store, view, ["s"])
    notices = []
    view.notice = notices.append

    loop._consult("job_start", {"cmd": "blockMesh", "stage": "mesh"})
    assert notices == []
    loop._consult("job_start", {"cmd": "checkMesh", "stage": "mesh"})

    assert notices == ["ran without asking: you approved all mesh jobs"]


def test_a_new_message_ends_an_approved_stage(ctx, store, backend):
    view = AskingView()
    loop = _partial(ctx, store, view, ["s", "/yes"])

    assert loop._consult("job_start", {"cmd": "blockMesh", "stage": "mesh"}) is None
    loop.say("make the mesh finer")
    assert loop._consult("job_start", {"cmd": "blockMesh", "stage": "mesh"}) is None

    assert len(view.questions) == 2
