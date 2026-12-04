from __future__ import annotations

import functools
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

if sys.platform == "darwin":
    # gmsh before anything in the run can import build123d, and only here. On the macOS
    # wheels, OCP 8 loaded first leaves gmsh 4.15.2's own OpenCASCADE segfaulting in the
    # first boolean or STEP import it does; gmsh loaded first, both work, in any order of
    # use afterwards. Measured on arm64 with build123d 0.13.0 / cadquery-ocp-novtk
    # 8.0.1.1.0 (and 8.0.1.0.0): `import build123d, gmsh` then `gmsh.model.occ.cut` exits
    # 139, `import gmsh, build123d` runs. The 0.11.1 / 7.9.3.1.1 pair did not care, and
    # neither does the Linux image. Without this a shard died wherever collecting
    # `test_cad_brief.py` came before a test that meshes, which names no test at all.
    try:
        import gmsh  # noqa: F401
    except Exception:  # not installed, or no libGLU: the tests that need it skip
        pass

import anthropic
import pytest
from rich.console import Console

from openreynolds import images
from openreynolds.backend import local as local_backend
from openreynolds.backend.base import (
    WORKSPACE_ROOT,
    Backend,
    BackendError,
    ExecResult,
    JobStatus,
    Stat,
)
from openreynolds.store import Store
from openreynolds.tools import CORES_PROBE, ToolContext
from openreynolds.view import View


BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"

NOT_A_CASE_FAMILY = {
    "result_review": "planted mistakes shown to the result reviewers: it grades a model's "
                     "reading of a solved case, and costs model calls",
    "tutorials": "this directory: the index itself, and the tier 3 prompts",
    "deliverables": "a model-behaviour eval -- it plays a transcript to the configured "
                    "model and has a judge bin the reply, so it grades the agent and not "
                    "a solver, costs a model turn, and has no reference value in it",
}
"""Directories under `benchmarks/` that are not case families, each with why.

Named rather than derived, because "is this a case family" is a judgement and a silent
rule would let a real family be skipped by accident -- which is the failure the guards
below it exist for, one level up."""


def families() -> list[str]:
    """Every case family, from the directory rather than from a list.

    Both index guards ask the same question of two different pages -- does the index
    name every family? -- so the list lives here rather than in either of them.

    It was five literals in each, written when there were five families. Three more
    arrived (`mhd/`, `combustion/`, `particles/`) and neither guard could see them:
    `particles/` held three graded cases, two of them exact closed forms runnable in
    numpy on a laptop, and the tutorial index named none of them. A guard whose
    coverage is a literal goes stale exactly when the thing it guards grows, which is
    the only time it matters.
    """
    found = sorted(p.name for p in BENCHMARKS.iterdir()
                   if p.is_dir() and not p.name.startswith((".", "_"))
                   and p.name not in NOT_A_CASE_FAMILY)
    assert len(found) >= 8, f"only {found} under benchmarks/ -- the glob is wrong"
    return found


def pytest_configure(config):
    """Windows terminals report 80 columns; pytest then folds workspace paths
    in the middle of a token and assertions on `str(files_dir)` fail even when
    the command did the right thing."""
    del config
    os.environ["COLUMNS"] = "200"


@functools.lru_cache(maxsize=1)
def a_kernel_can_come_up() -> bool:
    """Whether a real kernel can start in a `LocalBackend` workspace on this machine.

    The precondition of every test that starts one. A kernel comes up as
    `backend.job_start("python3 .kernel/<id>/driver.py ...")` (`backend/kernel.py:144`),
    so what is asked is that exact command through the same wrapper -- rather than the
    platform, which answers wrongly in both directions.

    The wrapper is the point. `LocalBackend._wrap` defines `python3` when the name does
    not already run one, so a bare `bash -lc "python3 ..."` is no longer the command the
    kernel issues, and probing it answered "no kernel here" on a machine where a kernel
    comes up. That was this one: a developer box with Git Bash has the shell and answers
    `python3` with the Microsoft Store alias, which exits 49 saying "Python was not
    found". A CI runner's `bash` can be WSL's stub ("Windows Subsystem for Linux has no
    installed distributions"), which is a real no and still reported as one.
    """
    try:
        done = subprocess.run(
            [local_backend.SHELL, "-lc",
             local_backend._python3_line() + "python3 -c 'print(1)'"],
            capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    return done.returncode == 0 and done.stdout.strip() == b"1"


needs_a_kernel = pytest.mark.skipif(
    not a_kernel_can_come_up(),
    reason="no `bash -lc python3` here, so no kernel can come up in a workspace")


class FakeBackend(Backend):
    """An in-memory workspace. No network, no service."""

    workspace_root = "/work"

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.dirs: dict[str, list[str]] = {}
        self.exec_result = ExecResult(0, "ok", False, None)
        self.exec_results: dict[str, ExecResult] = {
            # So the briefing's imperative guards see the line that depends on it.
            "nproc": ExecResult(0, "8\n", False, None),
            # The probe the machine note and the launch note ask: threads, then physical
            # cores. Eight and four is a c7i.2xlarge, the production default shape.
            CORES_PROBE: ExecResult(0, "8\n4\n", False, None),
        }
        self.execs: list[str] = []
        self.exec_background: list[bool] = []
        """Whether each exec declared itself a poll. Separate from `execs` so the
        many tests that assert on the commands are not disturbed by it."""
        self.jobs: dict[str, JobStatus] = {}
        self.logs: dict[str, bytes] = {}
        self.started: list[dict] = []
        self.trees: list[tuple[Path, str]] = []
        self.stat_kwargs: dict = {}
        self.get_file_kwargs: dict = {}
        self.fetched: list[str] = []
        self.get_tree_calls: list[dict] = []

    def exec(self, cmd, cwd=None, timeout_s=120, *, background=False):
        self.last_exec = (cmd, cwd, timeout_s)
        self.execs.append(cmd)
        self.exec_background.append(background)
        return self.exec_results.get(cmd, self.exec_result)

    def put_file(self, path, data):
        self.files[path] = data

    def get_file(self, path, offset=0, limit=None, *, timeout=300.0, max_attempts=None):
        self.get_file_kwargs = {"timeout": timeout, "max_attempts": max_attempts}
        del timeout, max_attempts  # no network here to bound; see HostedBackend.get_file
        if path not in self.files:
            raise BackendError(f"no such path: {path}", code="not_found", status=404)
        data = self.files[path][offset:]
        return data[:limit] if limit is not None else data

    def stat(self, path, *, timeout=300.0, max_attempts=None):
        self.stat_kwargs = {"timeout": timeout, "max_attempts": max_attempts}
        del timeout, max_attempts
        if path in self.dirs:
            return Stat(path, "directory", 0, 0, self.dirs[path])
        if path not in self.files:
            raise BackendError(f"no such path: {path}", code="not_found", status=404)
        return Stat(path, "regular file", len(self.files[path]), 0, [])

    def put_tree(self, local_dir, remote_dir):
        self.trees.append((local_dir, remote_dir))

    def get_tree(self, remote_paths, local_dir, *, timeout=300.0, max_attempts=None, via=None):
        """Mirrors the service: archive members are relative to the workspace root,
        so a fetched file keeps the shape it had in the workspace.

        `timeout`/`max_attempts`/`via` are accepted and ignored, the same as the
        local backend -- there is no network here to bound or route around. A test
        that cares which values the mirror passed reads `self.get_tree_calls`
        instead of overriding this."""
        self.get_tree_calls.append({"paths": list(remote_paths), "timeout": timeout,
                                     "max_attempts": max_attempts, "via": via})
        self.fetched.extend(remote_paths)
        written = []
        for remote in remote_paths:
            relative = remote[len(WORKSPACE_ROOT) + 1 :] if remote.startswith(
                WORKSPACE_ROOT + "/"
            ) else Path(remote).name
            target = local_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(self.files.get(remote, b"x"))
            written.append(target)
        return written

    def job_start(self, cmd, cwd=None, name=None, kill_on=None):
        job_id = f"job-{len(self.jobs) + 1}"
        self.started.append({"cmd": cmd, "cwd": cwd, "name": name, "kill_on": kill_on})
        self.jobs[job_id] = JobStatus(job_id=job_id, status="running", name=name)
        self.logs[job_id] = b""
        return job_id

    def job_status(self, job_id):
        return self.jobs[job_id]

    def job_tail(self, job_id, offset=0):
        data = self.logs.get(job_id, b"")
        chunk = data[offset:]
        return chunk.decode("utf-8", "replace"), offset + len(chunk), True

    def job_kill(self, job_id, signal="TERM"):
        self.kill_signals = getattr(self, "kill_signals", [])
        self.kill_signals.append(signal)
        current = self.jobs[job_id]
        self.jobs[job_id] = JobStatus(
            job_id=job_id, status="killed", name=current.name, end_reason="killed_by_client"
        )
        return self.jobs[job_id]

    def close(self):
        pass


class ReadyStarter:
    """Stands in for `hosted.Starter`: a workspace that is up the moment it is asked.

    `reserve` hands one back; the session kicks it and `_bring_up` collects the
    backend from `result()`. With `error` set, the start fails the way a start against
    a service that is down fails -- with a `BackendError` -- once anything asks.
    `hold` is an event the start waits on, for a test that needs the workspace to be
    still coming up while it looks."""

    def __init__(self, backend, instance_id="iid-1", *, instances_held=0,
                 listed_as_running=False, error=None, hold=None):
        self.backend = backend
        self.instance_id = instance_id
        self.instances_held = instances_held
        self.listed_as_running = listed_as_running
        self.error = error
        self.hold = hold
        self.started = False
        self.cancelled = False

    def start(self):
        self.started = True

    def cancel(self):
        if self.started:
            return False
        self.cancelled = True
        return True

    @property
    def done(self):
        return self.hold is None or self.hold.is_set()

    @property
    def elapsed_s(self):
        return 0.0

    def result(self, timeout=None):
        self.start()
        if self.hold is not None:
            self.hold.wait(timeout)
        if self.error is not None:
            raise self.error
        return self.backend

    def pending(self, **kwargs):
        from openreynolds.backend.pending import PendingBackend

        return PendingBackend(
            self.instance_id, instances_held=self.instances_held,
            was_already_running=self.listed_as_running, **kwargs,
        )


def reserved(backend, instance_id="iid-1", **kwargs):
    """`monkeypatch.setattr(cli.hosted, "reserve", reserved(backend))`: the seam a
    session gets its workspace through, answered from memory. Returns what `reserve`
    returns -- no client, the instance id, a starter that resolves to `backend`."""

    def reserve(url, key, iid=None, **_kw):
        return None, instance_id, ReadyStarter(backend, instance_id, **kwargs)

    return reserve


def refusing_to_reserve(error=None):
    """A `reserve` against a service that is not there, for the tests that turn on
    what a session settles before it has a workspace."""

    def reserve(url, key, iid=None, **_kw):
        raise error or BackendError("no service in this test")

    return reserve


@pytest.fixture(autouse=True)
def an_openfoam_study_unless_told(monkeypatch, request):
    """A session with no solver given leaves it to the agent (`--solver auto`), which
    reserves no workspace until the model has chosen. The suite's sessions are about
    everything else, written against an OpenFOAM study whose workspace is reserved at
    the start, so that is the solver they get -- through the same environment variable
    an embedder sets. `tests/test_felix_mode.py` clears it where the choice is the
    subject."""
    monkeypatch.setenv("OPENREYNOLDS_SOLVER", "openfoam")
    # A resume of a study this machine has never held asks the platform for its
    # solver before reserving. No test has a platform behind that question, so the
    # answer is "no such study", which leaves the solver to the record and the flag.
    # The Felix tests answer it themselves, and test the real question.
    if request.node.module.__name__ != "test_felix_mode":
        monkeypatch.setattr("openreynolds.backend.hosted.study_solver",
                            lambda *args, **kwargs: (None, True), raising=False)


@pytest.fixture(autouse=True)
def nothing_is_shared(monkeypatch, tmp_path_factory):
    """A session that reaches the close-down would queue its trace and send it, from
    whatever machine the suite runs on, as whoever that machine is signed in as. No test
    may do that: sharing is off, and its files are a temporary folder's, for every test.
    `tests/test_sharing.py` turns it back on where sharing is the subject."""
    from openreynolds import sharing

    folder = tmp_path_factory.mktemp("sharing")
    monkeypatch.setenv("OPENREYNOLDS_SHARING", "off")
    monkeypatch.setattr(sharing, "state_path", lambda: folder / "sharing.json")
    monkeypatch.setattr(sharing, "queue_dir", lambda: folder / "queue")


@pytest.fixture(autouse=True)
def retry_waits_are_instant(monkeypatch):
    """A transient model failure is retried after a wait of seconds to minutes
    (`llm.base.TRANSIENT_WAITS`). The suite's failures are scripted, so the waits are
    skipped -- the `stop` question is still asked once, as a real wait would ask it."""
    from openreynolds.llm import base

    monkeypatch.setattr(base, "nap", lambda seconds, stop=lambda: False: not stop())


@pytest.fixture(autouse=True)
def drawing_starts_allowed():
    """`--output-format stream-json` gives up drawing inline images for the life of
    the process, because a pseudo-terminal answers `isatty()` the same way a person's
    terminal does and the escape payload would land in the middle of the NDJSON.

    A process runs in one output mode for its whole life; a test process runs many
    sessions in one interpreter, so the flag is reset around each one. Without this
    the first test to ask for stream-json would quietly turn every later drawing test
    into a test of nothing.
    """
    images.allow_drawing()
    yield
    images.allow_drawing()


@pytest.fixture
def backend():
    return FakeBackend()


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "studies", "study-test")


@pytest.fixture
def ctx(backend, store):
    return ToolContext(backend=backend, store=store, max_output=1000)


# -- a fake model --------------------------------------------------------------


def text_block(text: str):
    return SimpleNamespace(type="text", text=text)


def tool_block(name: str, tool_input: dict, block_id: str = "tu_1"):
    return SimpleNamespace(type="tool_use", name=name, input=tool_input, id=block_id)


def message(content, stop_reason="end_turn", input_tokens=100):
    return SimpleNamespace(
        content=content,
        stop_reason=stop_reason,
        stop_details=None,
        usage=SimpleNamespace(
            input_tokens=input_tokens,
            output_tokens=10,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
    )


class FakeStream:
    def __init__(self, response):
        self._response = response

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        return iter(())

    def get_final_message(self):
        return self._response


class FakeMessages:
    """Replays scripted turns; repeats the last one if the loop asks for more."""

    def __init__(self, responses, fail_on_system=False):
        self._responses = list(responses)
        self.calls: list[dict] = []
        self.fail_on_system = fail_on_system

    def stream(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail_on_system and any(m["role"] == "system" for m in kwargs["messages"]):
            raise anthropic.BadRequestError(
                "role 'system' is not supported on this model",
                response=SimpleNamespace(status_code=400, headers={}, request=None),
                body=None,
            )
        if len(self._responses) > 1:
            return FakeStream(self._responses.pop(0))
        return FakeStream(self._responses[0])


def install_model(loop, responses, fail_on_system=False):
    fake = FakeMessages(responses, fail_on_system=fail_on_system)
    loop.client = SimpleNamespace(messages=fake)
    return fake


@pytest.fixture
def console():
    return Console(file=open(os.devnull, "w"), force_terminal=False)


class ScriptedReader:
    """Stands in for stdin: hands back queued lines, then EOF."""

    def __init__(self, lines):
        self._lines = list(lines)

    def poll(self):
        from openreynolds.watch import NOTHING

        return self._lines.pop(0) if self._lines else NOTHING

    def get(self, timeout=None):
        return self._lines.pop(0) if self._lines else None

    def putback(self, line):
        self._lines.insert(0, line)

    def pending(self):
        return bool(self._lines)


@pytest.fixture
def fast_polling(monkeypatch):
    monkeypatch.setattr("openreynolds.watch.POLL_MIN_S", 0.001)
    monkeypatch.setattr("openreynolds.watch.POLL_MAX_S", 0.002)
    monkeypatch.setattr("openreynolds.watch.TICK_S", 0.001)


class RecordingView(View):
    """A view that keeps what it was told, so tests can assert on it."""

    def workspace_starting(self) -> None:
        self.workspace_states.append("starting")

    def workspace_failed(self, reason: str) -> None:
        self.workspace_states.append("failed")

    def workspace_ready(self, instance_id: str, seconds: float) -> None:
        self.workspace_states.append("ready")

    def __init__(self):
        self.headers = []
        self.text = []
        self.thinking = []
        self.tools = []
        self.tool_errors = []
        self.notices = []
        self.warnings = []
        self.infos = []
        self.usages = []
        self.watched = []
        self.prompts = 0
        self.job_reports = []
        self.stages = []
        self.steps = []
        self.interjections = []
        self.statuses = []
        self.workspace_states = []
        self.listings = []
        self.mirrors = []
        self.progresses = []
        self.narrations = []
        self.desk_replies = []
        self.side_questions = []
        self.side_answers = []
        self.receipts = []
        self.working_on = []
        self.whose = None
        """Whose move a hosted page would show, from the calls that set it there
        (`WebView`): the person's at a prompt, the agent's from `working` or the first
        streamed thought."""
        self.solvers = []
        self.deliveries = []
        self.rendered = []
        self.browser = None

    def header(self, study_id, instance_id, model, mirror):
        self.headers.append((study_id, instance_id, model, mirror))

    def thinking_begin(self):
        self.whose = "agent"
        self.thinking.append("<begin>")

    def thinking_delta(self, text):
        self.thinking.append(text)

    def text_delta(self, text):
        self.text.append(text)

    def turn_end(self):
        self.text.append("<end>")

    def tool(self, name, summary):
        self.tools.append((name, summary))

    def tool_error(self, message):
        self.tool_errors.append(message)

    def notice(self, message):
        self.notices.append(message)

    def warn(self, message):
        self.warnings.append(message)

    def info(self, message):
        self.infos.append(message)

    def usage(self, tokens, fraction):
        self.usages.append((tokens, fraction))

    def watching(self, names):
        self.watched.append(list(names))

    def jobs(self, records):
        self.job_reports.append(list(records))

    def stage(self, text):
        self.stages.append(text)

    def step(self, number, seconds, tool_calls):
        self.steps.append((number, tool_calls))

    def interjection(self, text):
        self.interjections.append(text)

    def workspace(self, browser):
        self.browser = browser

    def show_files(self, path=""):
        self.listings.append(path)

    def show_renders(self, renders_dir):
        self.rendered.append(renders_dir)

    def delivered(self, event):
        self.deliveries.append(event)

    def status(self, lines):
        self.statuses.append(list(lines))

    def mirrored(self, report):
        self.mirrors.append(report)

    def prompt(self):
        self.whose = "user"
        self.prompts += 1

    def progress(self, snapshot):
        self.progresses.append(snapshot)

    def narration(self, text):
        self.narrations.append(text)

    def desk(self, text):
        self.desk_replies.append(text)

    def side_question(self, text):
        self.side_questions.append(text)

    def side_answer(self, text, forwarded):
        self.side_answers.append((text, forwarded))

    def received(self, text):
        self.receipts.append(text)

    def working(self, what):
        self.whose = "agent"
        self.working_on.append(what)

    def solver(self, name):
        self.solvers.append(name)

    @property
    def said(self) -> str:
        return "".join(t for t in self.text if not t.startswith("<"))


@pytest.fixture
def view():
    return RecordingView()
