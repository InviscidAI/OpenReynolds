"""The session wiring: the loop, watch mode, capture and the toolbox, joined up."""

from __future__ import annotations

import json

import pytest
from click.testing import CliRunner

from conftest import FakeBackend, ScriptedReader, install_model, message, text_block, tool_block
from shellprobe import Machine, Process
from openreynolds import cli
from openreynolds.backend.base import WORKSPACE_ROOT, BackendError, ExecResult, JobStatus
from openreynolds.browse import Browser
from openreynolds.config import Config
from openreynolds.loop import Loop
from openreynolds.store import Store
from openreynolds.watch import NullReader, Wake

pytestmark = pytest.mark.usefixtures("fast_polling")


@pytest.fixture
def loop(ctx, store, view):
    return Loop(Config(llm_api_key="k", model="claude-opus-5"), ctx, store, view)


@pytest.fixture
def quiet_console(monkeypatch, console):
    monkeypatch.setattr(cli, "console", console)
    return console


def finishing_jobs(backend, end_reason="completed", exit_code=0):
    """Make every started job report as already finished, so watch mode terminates."""
    original = backend.job_start

    def job_start(cmd, cwd=None, name=None, kill_on=None):
        job_id = original(cmd, cwd=cwd, name=name, kill_on=kill_on)
        backend.logs[job_id] = b"Time = 500\nEnd\n"
        backend.jobs[job_id] = JobStatus(
            job_id=job_id,
            name=name,
            status="exited",
            exit_code=exit_code,
            end_reason=end_reason,
            log_size=len(backend.logs[job_id]),
        )
        return job_id

    backend.job_start = job_start


# -- one-shot ------------------------------------------------------------------


def test_one_shot_waits_for_the_job_it_started(loop, backend, store, view, quiet_console):
    finishing_jobs(backend)
    fake = install_model(
        loop,
        [
            message(
                [tool_block("job_start", {"cmd": "simpleFoam", "name": "solve"})],
                stop_reason="tool_use",
            ),
            message([text_block("launched; I will look when it lands")]),
            message([text_block("it converged")]),
        ],
    )

    cli._run_one_shot(loop, backend, store, "run the elbow", view, NullReader())

    assert not store.live_jobs(), "one-shot returns only once no job is left running"
    informed = [m for m in loop.messages if "end_reason=completed" in str(m.get("content"))]
    assert informed, "the model was woken with the job's outcome"
    assert len(fake.calls) >= 3


def test_one_shot_reports_an_expired_sandbox_rather_than_a_clean_exit(
    loop, backend, store, view, quiet_console
):
    """The volume survives this, so it is the model's call what to do about it."""
    finishing_jobs(backend, end_reason="sandbox_expired", exit_code=None)
    install_model(
        loop,
        [
            message([tool_block("job_start", {"cmd": "simpleFoam"})], stop_reason="tool_use"),
            message([text_block("waiting")]),
            message([text_block("I will restart from latestTime")]),
        ],
    )

    cli._run_one_shot(loop, backend, store, "solve it", view, NullReader())

    assert any("sandbox_expired" in str(m.get("content")) for m in loop.messages)


# -- interactive ---------------------------------------------------------------


def test_interactive_runs_a_turn_then_exits(loop, backend, store, view, quiet_console):
    install_model(loop, [message([text_block("94,321")])])

    cli._run_interactive(loop, backend, store, view, Browser(backend, store), ScriptedReader(["how many cells?", "/exit"]))

    assert loop.messages[0]["content"] == "how many cells?"


def test_interactive_stops_on_eof(loop, backend, store, view, quiet_console):
    install_model(loop, [message([text_block("unused")])])

    cli._run_interactive(loop, backend, store, view, Browser(backend, store), ScriptedReader([]))

    assert loop.messages == []


def test_typing_during_a_job_reaches_the_model(loop, backend, store, view, quiet_console):
    backend.job_start("sleep 600", name="solve")
    store.record_job("job-1", cmd="sleep 600", name="solve")
    install_model(loop, [message([text_block("stopping")])])

    cli._run_interactive(loop, backend, store, view, Browser(backend, store), ScriptedReader(["stop", "/exit"]))

    assert loop.messages[0] == {"role": "user", "content": "stop"}


# -- results pickup ------------------------------------------------------------


class RecordingCapture:
    def __init__(self):
        self.results = []
        self.artifacts = []

    def result(self, payload):
        self.results.append(payload)

    def artifact(self, path, kind=None):
        self.artifacts.append(path)


HOME = "/work/20260824-120000-abcd"


def test_results_are_picked_up_from_the_study_s_own_directory(backend):
    backend.files[f"{HOME}/{cli.RESULTS_FILE}"] = json.dumps({"dp": 29.2, "units": "Pa"}).encode()
    capture = RecordingCapture()

    cli._pickup_results(backend, capture, HOME)

    assert capture.results == [{"dp": 29.2, "units": "Pa"}]


def test_another_study_s_results_are_not_picked_up_as_this_one_s(backend):
    """Every study used to write to the same path, so the last one to leave a file
    got credited with whatever the previous one had left there."""
    backend.files["/work/somebody-else/results.json"] = json.dumps({"dp": 1.0}).encode()
    capture = RecordingCapture()

    cli._pickup_results(backend, capture, HOME)

    assert capture.results == []


def test_no_results_file_is_normal(backend):
    capture = RecordingCapture()
    cli._pickup_results(backend, capture, HOME)
    assert capture.results == []


def test_unparseable_results_are_skipped_quietly(backend):
    backend.files[f"{HOME}/{cli.RESULTS_FILE}"] = b"not json at all"
    capture = RecordingCapture()
    cli._pickup_results(backend, capture, HOME)
    assert capture.results == []


def test_pickup_without_capture_is_a_no_op(backend):
    backend.files[f"{HOME}/{cli.RESULTS_FILE}"] = b"{}"
    cli._pickup_results(backend, None, HOME)  # must not raise


# -- toolbox and fetch ---------------------------------------------------------


def test_toolbox_is_pushed_at_session_start(backend, quiet_console):
    cli._sync_toolbox(backend)
    assert backend.trees, "the toolbox was synced"
    local_dir, remote = backend.trees[0]
    assert remote == cli.TOOLBOX_DEST
    assert (local_dir / "log_digest.py").exists()


def test_the_corpus_is_indexed_when_the_toolbox_is_synced(backend, quiet_console):
    """Eager rather than lazy: a study that finished since the last sync is in the
    earned tier before the agent asks, and `--if-stale` makes an unchanged one cheap."""
    cli._sync_toolbox(backend)
    assert backend.execs == [cli.CORPUS_BUILD]
    assert backend.last_exec[1] == cli.TOOLBOX_DEST


def test_a_felix_study_gets_no_corpus_build(backend, quiet_console):
    """The Felix toolbox carries no `corpus.py`."""
    cli._sync_toolbox(backend, cli.solvers.FELIX)
    assert backend.execs == []


def test_a_failed_corpus_build_does_not_stop_the_session(backend, quiet_console):
    backend.exec_results[cli.CORPUS_BUILD] = ExecResult(1, "no tutorial tree", False, None)
    cli._sync_toolbox(backend)  # must not raise

    def refuse(*args, **kwargs):
        raise BackendError("workspace gone", code="bad_request")

    backend.exec = refuse
    cli._sync_toolbox(backend)  # must not raise


def test_a_failed_toolbox_sync_does_not_stop_the_session(backend, quiet_console):
    def refuse(local_dir, remote_dir):
        raise BackendError("disk full", code="bad_request")

    backend.put_tree = refuse
    cli._sync_toolbox(backend)  # must not raise


def test_fetched_files_are_captured_and_offered_to_the_terminal(tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(cli.images, "show", lambda path: shown.append(path) or True)
    capture = RecordingCapture()
    png = tmp_path / "u.png"
    png.write_bytes(b"\x89PNG")

    cli._fetch_hook(capture)([png])

    assert capture.artifacts == [png]
    assert shown == [png]


def test_fetch_still_displays_when_capture_is_off(tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(cli.images, "show", lambda path: shown.append(path) or True)
    cli._fetch_hook(None)([tmp_path / "u.png"])
    assert shown


# -- commands ------------------------------------------------------------------


def test_missing_configuration_names_what_is_missing(monkeypatch):
    monkeypatch.setattr(Config, "load", classmethod(lambda cls: Config()))
    result = CliRunner().invoke(cli.main, [])
    assert result.exit_code == 1
    assert "FOAMD_API_KEY" in result.output
    assert "ANTHROPIC_API_KEY" in result.output
    assert "openreynolds login" in result.output


def test_studies_lists_local_studies(tmp_path, monkeypatch):
    root = tmp_path / "studies"
    store = Store(root, "20260823-120000-abcd")
    store.session.title = "elbow"
    store.record_job("job-1", cmd="simpleFoam", name="solve")
    monkeypatch.setattr(Config, "load", classmethod(lambda cls: Config(studies_dir=root)))

    result = CliRunner().invoke(cli.main, ["studies"])

    assert result.exit_code == 0
    assert "20260823-120000-abcd" in result.output
    assert "elbow" in result.output
    assert "1 job(s) running" in result.output


def test_studies_can_answer_a_script_instead_of_a_person(tmp_path, monkeypatch):
    """This and `doctor --json` are the two things something has to run before a first
    session, and both answered only in rich markup -- so the id needed for `--study`
    had to be recovered by parsing a styled line."""
    root = tmp_path / "studies"
    store = Store(root, "20260823-120000-abcd")
    store.session.title = "elbow"
    store.session.instance_id = "iid-1"
    store.record_job("job-1", cmd="simpleFoam", name="solve")
    monkeypatch.setattr(Config, "load", classmethod(lambda cls: Config(studies_dir=root)))

    result = CliRunner().invoke(cli.main, ["studies", "--json"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["studies"][0]["study_id"] == "20260823-120000-abcd"
    assert payload["studies"][0]["title"] == "elbow"
    assert payload["studies"][0]["instance_id"] == "iid-1"
    assert payload["studies"][0]["running_jobs"] == 1


def test_the_group_output_flag_is_the_same_request_as_studies_own_json(
    tmp_path, monkeypatch
):
    """`--output-format` is a GROUP option, so putting it in front of everything is
    the obvious thing for an agent to do -- and `main()` returned before the mode was
    applied whenever a subcommand was invoked. The flag was accepted, parsed and
    discarded, and `openreynolds --output-format stream-json studies` exited 0 having
    printed `20260912-162705-92f8  (untitled)  instance=local` and three more lines of
    prose at a reader that cannot read prose."""
    root = tmp_path / "studies"
    Store(root, "20260823-120000-abcd").save()
    monkeypatch.setattr(Config, "load", classmethod(lambda cls: Config(studies_dir=root)))

    result = CliRunner().invoke(cli.main, ["--output-format", "stream-json", "studies"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["studies"][0]["study_id"] == "20260823-120000-abcd"


def test_the_group_output_flag_is_the_same_request_as_doctors_own_json(monkeypatch):
    monkeypatch.setattr(Config, "load", classmethod(lambda cls: Config()))
    monkeypatch.setattr(cli, "run_checks", lambda cfg: [("config file", True, "")])

    result = CliRunner().invoke(cli.main, ["--output-format", "stream-json", "doctor"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["ok"] is True


def test_a_subcommand_with_no_json_answer_says_so_rather_than_printing_prose(
    tmp_path, monkeypatch
):
    """The other half of not ignoring it. `renders` has no structured answer, and an
    agent that got four lines of rich markup on stdout with exit 0 had no hint that
    the flag did nothing."""
    monkeypatch.setattr(
        Config, "load", classmethod(lambda cls: Config(studies_dir=tmp_path / "s"))
    )

    result = CliRunner().invoke(cli.main, ["--output-format", "stream-json", "renders"])

    assert result.exit_code == 2, result.output
    assert "--output-format" in result.output
    assert "studies" in result.output and "doctor" in result.output


def test_studies_json_with_none_is_still_an_object(tmp_path, monkeypatch):
    """"No studies under ..." is a sentence, and a script reading it as a study list
    is a script that has already gone wrong."""
    monkeypatch.setattr(
        Config, "load", classmethod(lambda cls: Config(studies_dir=tmp_path / "none"))
    )
    result = CliRunner().invoke(cli.main, ["studies", "--json"])
    assert json.loads(result.output)["studies"] == []


def test_studies_with_none(tmp_path, monkeypatch):
    monkeypatch.setattr(
        Config, "load", classmethod(lambda cls: Config(studies_dir=tmp_path / "none"))
    )
    result = CliRunner().invoke(cli.main, ["studies"])
    assert "No studies under" in result.output


def test_config_writes_credentials_outside_the_repo(tmp_path, monkeypatch):
    target = tmp_path / "config.json"
    monkeypatch.setattr(cli, "_can_prompt", lambda: True)
    monkeypatch.setenv("OPENREYNOLDS_CONFIG", str(target))
    monkeypatch.delenv("FOAMD_URL", raising=False)
    monkeypatch.delenv("FOAMD_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    result = CliRunner().invoke(
        cli.main, ["config"], input="https://svc.example/\nof_live_x\nzai\nsk-zai-y\nglm-4.6\n"
    )

    assert result.exit_code == 0
    saved = json.loads(target.read_text())
    assert saved["foamd_url"] == "https://svc.example"
    assert saved["foamd_api_key"] == "of_live_x"
    assert saved["model"] == "glm-4.6"
    assert saved["provider"] == "zai"
    assert saved["llm_api_key"] == "sk-zai-y"
    assert saved["context_window"] == 200_000


def test_exit_works_while_a_job_is_running(loop, backend, store, view, quiet_console):
    """Regression: /exit was only honoured when nothing was running, so a user
    watching a long solve could not quit -- the word went to the model instead."""
    backend.job_start("sleep 600", name="solve")
    store.record_job("job-1", cmd="sleep 600", name="solve")
    install_model(loop, [message([text_block("should never be reached")])])

    cli._run_interactive(loop, backend, store, view, Browser(backend, store), ScriptedReader(["/exit"]))

    assert loop.messages == [], "the exit word never reached the model"
    assert store.live_jobs(), "the job is left running on the instance"


def _api_error(status=429):
    from openreynolds.llm import ProviderError

    return ProviderError("rate limit exceeded", status)


def test_a_rate_limit_does_not_end_the_session(loop, backend, store, view, quiet_console, monkeypatch):
    """A long study meets one eventually; losing the thread to it is a poor trade."""
    calls = []

    def failing_run():
        calls.append(1)
        raise _api_error()

    monkeypatch.setattr(loop, "run", failing_run)
    cli._run_interactive(loop, backend, store, view, Browser(backend, store), ScriptedReader(["go", "/exit"]))

    assert calls, "the turn was attempted"
    assert loop.messages[0]["content"] == "go", "the thread survived"


def test_a_failed_turn_does_not_trigger_a_context_refresh(loop, view, monkeypatch):
    refreshed = []
    monkeypatch.setattr(loop, "run", lambda: (_ for _ in ()).throw(_api_error()))
    monkeypatch.setattr(loop, "refresh", lambda blurb: refreshed.append(blurb))
    monkeypatch.setattr(type(loop), "needs_refresh", property(lambda self: True))

    assert cli._run_turn(loop, view) is False
    assert refreshed == []


def test_one_shot_stops_when_the_model_api_fails(loop, backend, store, view, quiet_console, monkeypatch):
    monkeypatch.setattr(loop, "run", lambda: (_ for _ in ()).throw(_api_error()))
    outcome = cli._run_one_shot(loop, backend, store, "do it", view, NullReader())
    assert outcome == "failed"  # and it returned rather than hanging


# -- doctor --------------------------------------------------------------------


def full_config(**over):
    values = dict(
        foamd_url="https://svc.example",
        foamd_api_key="of_live_abcdefghijklmnop",
        llm_api_key="sk-ant-secret-value",
        model="claude-opus-5",
    )
    values.update(over)
    return Config(**values)


def stub_service(monkeypatch, instances=None, error=None):
    class Client:
        def list_instances(self):
            if error:
                raise error
            return instances or []

        def create_study(self, title, instance_id):
            raise AssertionError("doctor opened a study; it is meant to change nothing")

        def post_messages(self, study_id, messages):
            raise AssertionError("doctor posted a message; it is meant to change nothing")

        def close(self):
            pass

    made = []

    def make(url, key):
        made.append(Client())
        return made[-1]

    monkeypatch.setattr(cli.hosted, "FoamdClient", make)
    return made


def stub_model(monkeypatch, tokens=8, error=None):
    from types import SimpleNamespace

    class Messages:
        def count_tokens(self, **kwargs):
            if error:
                raise error
            return SimpleNamespace(input_tokens=tokens)

    from openreynolds.llm import anthropic_api

    monkeypatch.setattr(
        anthropic_api.anthropic, "Anthropic", lambda **kw: SimpleNamespace(messages=Messages())
    )


def labels(results):
    return {label: (ok, detail) for label, ok, detail in results}


def test_doctor_reports_every_check(monkeypatch):
    stub_service(monkeypatch, instances=[{"id": "abcdefgh1234", "status": "running"}])
    stub_model(monkeypatch)

    results = labels(cli.run_checks(full_config()))

    assert all(ok for ok, _ in results.values())
    assert set(results) == {
        "settings",
        "workspace service",
        "model API",
        "capture",
        "sharing",
        "toolbox",
        "terminal",
        "video assembly",
    }
    assert "1 instance(s)" in results["workspace service"][1]
    assert "claude-opus-5 reachable" in results["model API"][1]


def test_doctor_never_prints_a_key_in_full(monkeypatch):
    stub_service(monkeypatch)
    stub_model(monkeypatch)
    cfg = full_config()

    rendered = " ".join(f"{label} {detail}" for label, _, detail in cli.run_checks(cfg))

    assert cfg.foamd_api_key not in rendered
    assert cfg.llm_api_key not in rendered
    assert "of_live_abcd" in rendered, "enough of the prefix to identify which key"


def test_doctor_names_a_bad_service_key(monkeypatch):
    stub_service(monkeypatch, error=BackendError("invalid key", code="unauthorized", status=401))
    stub_model(monkeypatch)

    ok, detail = labels(cli.run_checks(full_config()))["workspace service"]

    assert ok is False
    assert "unauthorized" in detail


def test_doctor_names_a_bad_model_key(monkeypatch):
    import anthropic
    from types import SimpleNamespace

    stub_service(monkeypatch)
    stub_model(
        monkeypatch,
        error=anthropic.AuthenticationError(
            "invalid x-api-key",
            response=SimpleNamespace(status_code=401, headers={}, request=None),
            body=None,
        ),
    )

    ok, detail = labels(cli.run_checks(full_config()))["model API"]

    assert ok is False
    assert "401" in detail


def test_doctor_reports_an_empty_but_reachable_service(monkeypatch):
    stub_service(monkeypatch, instances=[])
    stub_model(monkeypatch)
    ok, detail = labels(cli.run_checks(full_config()))["workspace service"]
    assert ok and "no instance yet" in detail


def test_doctor_ignores_deleted_instances(monkeypatch):
    stub_service(monkeypatch, instances=[{"id": "x", "status": "deleted"}])
    stub_model(monkeypatch)
    assert "no instance yet" in labels(cli.run_checks(full_config()))["workspace service"][1]


def test_doctor_flags_missing_settings(monkeypatch):
    stub_service(monkeypatch)
    stub_model(monkeypatch)
    results = cli.run_checks(Config())
    settings = results[0]
    assert settings[1] is False
    assert "FOAMD_API_KEY" in settings[0]


def test_doctor_can_answer_a_script_and_keeps_its_exit_code(monkeypatch):
    """The verdict was seven lines of prose plus an exit code. `run_checks` already
    answers in tuples; the prose was the only thing between a script and the answer.
    The exit code is unchanged, so a caller that reads only that keeps working."""
    monkeypatch.setattr(Config, "load", classmethod(lambda cls: full_config()))
    stub_service(monkeypatch, instances=[{"id": "abcdefgh1234", "status": "running"}])
    stub_model(monkeypatch)

    result = CliRunner().invoke(cli.main, ["doctor", "--json"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["ok"] is True and payload["failed"] == []
    assert {row["check"] for row in payload["checks"]} >= {"settings", "model API"}


def test_doctor_json_still_fails_when_a_check_fails(monkeypatch):
    monkeypatch.setattr(Config, "load", classmethod(lambda cls: Config()))
    stub_service(monkeypatch)
    stub_model(monkeypatch)

    result = CliRunner().invoke(cli.main, ["doctor", "--json"])

    assert result.exit_code == 1
    payload = json.loads(result.output)
    assert payload["ok"] is False and payload["failed"]


def test_doctor_exits_nonzero_when_something_is_wrong(monkeypatch):
    monkeypatch.setattr(Config, "load", classmethod(lambda cls: Config()))
    stub_service(monkeypatch)
    stub_model(monkeypatch)

    result = CliRunner().invoke(cli.main, ["doctor"])

    assert result.exit_code == 1
    assert "check(s) failed" in result.output


def test_doctor_exits_zero_when_ready(monkeypatch):
    monkeypatch.setattr(Config, "load", classmethod(lambda cls: full_config()))
    stub_service(monkeypatch, instances=[{"id": "abcdefgh", "status": "stopped"}])
    stub_model(monkeypatch)

    result = CliRunner().invoke(cli.main, ["doctor"])

    assert result.exit_code == 0
    assert "Ready" in result.output


def test_doctor_finds_the_toolbox_it_would_sync(monkeypatch):
    stub_service(monkeypatch)
    stub_model(monkeypatch)
    ok, detail = labels(cli.run_checks(full_config()))["toolbox"]
    assert ok
    scripts = len(list(cli.TOOLBOX_SOURCE.glob("*.py")))
    # Counted, not hardcoded: the check reports what it would sync, and a note added to
    # the toolbox is not a regression in the doctor.
    notes = len(list((cli.TOOLBOX_SOURCE / "notes").glob("*.md")))
    assert f"{scripts} scripts" in detail and f"{notes} notes" in detail
    assert notes >= 3


def test_config_without_a_terminal_explains_instead_of_aborting(monkeypatch, tmp_path):
    """Through a non-interactive channel click just says 'Aborted!', which tells
    the user nothing."""
    monkeypatch.setenv("OPENREYNOLDS_CONFIG", str(tmp_path / "c.json"))
    result = CliRunner().invoke(cli.main, ["config"], input="")
    assert result.exit_code == 1
    assert "could not prompt here" in result.output
    assert "--key-file" in result.output


def test_config_key_file_never_echoes_the_key(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENREYNOLDS_CONFIG", str(tmp_path / "c.json"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    secret = tmp_path / "key.txt"
    secret.write_text("sk-ant-super-secret-value\n")

    result = CliRunner().invoke(cli.main, ["config", "--key-file", str(secret)])

    assert result.exit_code == 0
    assert "sk-ant-super-secret-value" not in result.output
    saved = json.loads((tmp_path / "c.json").read_text())
    assert saved["llm_api_key"] == "sk-ant-super-secret-value"


def test_config_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENREYNOLDS_CONFIG", str(tmp_path / "c.json"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-from-env")
    monkeypatch.setenv("FOAMD_URL", "https://svc.example")
    monkeypatch.setenv("FOAMD_API_KEY", "of_live_env")

    result = CliRunner().invoke(cli.main, ["config", "--from-env"])

    assert result.exit_code == 0
    saved = json.loads((tmp_path / "c.json").read_text())
    assert saved["llm_api_key"] == "sk-ant-from-env"
    assert saved["foamd_url"] == "https://svc.example"


def test_config_explains_when_a_shell_claims_a_terminal_then_sends_eof(monkeypatch, tmp_path):
    """Git Bash reports isatty() true for a redirected stdin and then delivers EOF,
    so the pre-check passes and click aborts. The abort has to explain itself."""
    import click as _click

    monkeypatch.setenv("OPENREYNOLDS_CONFIG", str(tmp_path / "c.json"))
    monkeypatch.setattr(cli, "_can_prompt", lambda: True)
    monkeypatch.setattr(cli.click, "prompt", lambda *a, **k: (_ for _ in ()).throw(_click.Abort()))

    result = CliRunner().invoke(cli.main, ["config"])

    assert result.exit_code == 1
    assert "could not prompt here" in result.output
    assert "--key-file" in result.output
    assert "Aborted" not in result.output.split("could not prompt")[0][-40:]


def test_unattended_waiting_can_be_bounded(loop, backend, store, view, quiet_console):
    """A -p run whose model ends its turn asking a question has nobody to answer it,
    so it waits on the job -- for hours. Seen live: parked over an hour."""
    backend.job_start("sleep 100000", name="sweep")
    store.record_job("job-1", cmd="sleep 100000", name="sweep")
    install_model(loop, [message([text_block("which outlet length do you want?")])])

    started = __import__("time").monotonic()
    outcome = cli._run_one_shot(
        loop, backend, store, "run it", view, NullReader(), max_wait_minutes=0.01
    )
    elapsed = __import__("time").monotonic() - started

    assert elapsed < 20, "it gave up rather than waiting on the job"
    assert outcome == "timeout"
    assert store.live_jobs(), "and left the job running on the instance"
    assert any("stopped waiting" in i for i in view.infos)
    assert any(store.session.study_id in i for i in view.infos), "it says how to resume"


def test_a_disk_filling_under_the_job_gives_a_one_shot_run_a_turn_and_it_waits_on(
        loop, backend, store, view, quiet_console):
    """The service's disk note wakes the agent (`disknote`); in a -p run that is a turn
    to act on it, not the end of the wait for the job."""
    from openreynolds import disknote
    from openreynolds.backend.base import JobStatus
    disknote._told.clear()
    backend.job_start("pimpleFoam", name="solve")
    store.record_job("job-1", cmd="pimpleFoam", name="solve")
    backend.jobs["job-1"] = JobStatus(job_id="job-1", name="solve", status="running", log_size=1,
                                      disk={"volume_gb": 100, "note": "The workspace disk is 84% full."})
    install_model(loop, [message([text_block("started")]), message([text_block("noted")])])

    outcome = cli._run_one_shot(loop, backend, store, "run it", view, NullReader(),
                                max_wait_minutes=0.05)

    assert outcome == "timeout", "it went on waiting for the job after the disk turn"
    told = [m for m in loop.messages if "84% full" in str(m.get("content"))]
    assert told, "the agent was given the note"
    disknote._told.clear()


def test_without_a_bound_it_still_waits_for_the_job(loop, backend, store, view, quiet_console):
    """The default is unchanged: closing the laptop on a long solve is the point."""
    finishing_jobs(backend)
    install_model(
        loop,
        [
            message([tool_block("job_start", {"cmd": "simpleFoam"})], stop_reason="tool_use"),
            message([text_block("waiting")]),
            message([text_block("done")]),
        ],
    )

    outcome = cli._run_one_shot(loop, backend, store, "solve", view, NullReader())

    assert not store.live_jobs()
    assert outcome == "ok"


# -- what a -p run tells the shell that started it -----------------------------


def _headless(monkeypatch, outcome):
    """A `-p` invocation whose session ended the given way, and nothing else."""
    monkeypatch.setattr(Config, "load", classmethod(lambda cls: full_config()))
    seen = {}

    def session(cfg, **kwargs):
        seen.update(kwargs)
        return outcome

    monkeypatch.setattr(cli, "session", session)
    return seen


@pytest.mark.parametrize(
    "outcome,code",
    [("ok", 0), ("failed", 1), ("timeout", 2)],
)
def test_a_headless_run_s_exit_code_says_how_it_ended(monkeypatch, outcome, code):
    """Every ending used to exit 0, so a scheduled run whose every turn was refused
    by a rate limit looked, to whatever started it, like one that had finished."""
    seen = _headless(monkeypatch, outcome)

    result = CliRunner().invoke(cli.main, ["-p", "run the elbow", "--max-wait", "5"])

    assert result.exit_code == code, result.output
    assert seen["one_shot"] == "run the elbow"
    assert seen["max_wait"] == 5.0


def test_an_interactive_session_still_exits_zero(monkeypatch):
    """Whatever happened in it was said on screen to someone."""
    _headless(monkeypatch, None)

    result = CliRunner().invoke(cli.main, ["--plain"])

    assert result.exit_code == 0, result.output


# -- looking at the workspace --------------------------------------------------


def test_a_workspace_path_survives_a_posix_emulating_shell():
    """Git Bash rewrites a leading /work before this process sees the argument, so a
    correct command comes back as a 404 naming a path nobody typed."""
    assert cli.workspace_path("C:/Program Files/Git/work/case/log") == "/work/case/log"
    assert cli.workspace_path(r"C:\Program Files\Git\work\case") == "/work/case"
    assert cli.workspace_path("C:/Program Files/Git/work") == "/work"


def test_a_real_workspace_path_is_left_exactly_as_it_is():
    for path in ("/work", "/work/case/log", "", "constant/triSurface"):
        assert cli.workspace_path(path) == path


def test_a_local_windows_path_that_is_not_a_workspace_path_is_untouched():
    assert cli.workspace_path("C:/Users/me/notes.md") == "C:/Users/me/notes.md"


# -- what the session is told about the workspace -------------------------------


def workspace_listing(backend, *paths):
    """Make the workspace answer a listing with these directories in it."""
    lines = "".join(f"d\t4096\t1700000000.0\t{path}\n" for path in paths)
    backend.exec_result = ExecResult(0, lines, False, None)


def test_a_new_study_gets_its_own_directory(backend, store):
    """Opening a new study straight into the shared volume, among every other study's
    cases, is not a clean slate by any reading of the words."""
    home = cli._home_for(store, backend, resuming=False)

    assert home == f"/work/{store.session.study_id}"
    assert backend.last_exec[0] == f"mkdir -p {home}", "and it is made before use"


def test_a_study_keeps_the_directory_it_was_given(backend, store):
    store.session.home = "/work/20260101-000000-aaaa"
    assert cli._home_for(store, backend, resuming=True) == "/work/20260101-000000-aaaa"


def test_a_study_from_before_homes_existed_keeps_the_whole_workspace(backend, store):
    """Moving their files out from under them would be worse than the untidiness."""
    assert cli._home_for(store, backend, resuming=True) == "/work"


def test_a_directory_that_cannot_be_made_falls_back_rather_than_failing(
    backend, store, quiet_console
):
    def refuse(cmd, cwd=None, timeout_s=120, *, background=False):
        raise BackendError("read-only volume", code="bad_request")

    backend.exec = refuse
    assert cli._home_for(store, backend, resuming=False) == "/work"


def test_the_brief_names_the_study_s_own_directory(backend, store):
    workspace_listing(backend, "/work/s1/elbow")
    store.session.home = "/work/s1"

    brief = cli._situation_brief(
        store, backend, resuming=False, interactive=True, browser=Browser(backend, store)
    )

    assert "Your directory is /work/s1" in brief
    assert "elbow" in brief
    assert "not written for this request" in brief


def test_the_brief_says_so_when_the_study_directory_is_empty(backend, store):
    workspace_listing(backend)
    store.session.home = "/work/s1"
    brief = cli._situation_brief(
        store, backend, resuming=False, interactive=True, browser=Browser(backend, store)
    )
    assert "It is empty" in brief


def test_the_rest_of_the_volume_is_mentioned_once_not_listed(backend, store):
    """Other sessions' work is readable if wanted, and not this study's business.

    Named and counted rather than listed: what those directories are is worth one
    sentence, and their contents are somebody else's question.
    """
    workspace_listing(backend)
    store.session.home = "/work/s1"
    brief = cli._situation_brief(
        store, backend, resuming=False, interactive=True, browser=Browser(backend, store)
    )
    assert "yours is the first" in brief


def test_a_resumed_session_is_told_the_workspace_is_its_own(backend, store):
    workspace_listing(backend, "/work/elbow")
    brief = cli._situation_brief(
        store, backend, resuming=True, interactive=True, browser=Browser(backend, store)
    )
    assert "as this study left it" in brief
    assert "none of it was made by this study" not in brief


def test_infrastructure_directories_are_not_listed_as_someone_else_s_work(backend, store):
    """`.toolbox` and the service's own directory are described in the prompt already;
    listing them here would bury the two names that matter."""
    workspace_listing(backend, "/work/.toolbox", "/work/.foamd", "/work/elbow")
    brief = cli._situation_brief(
        store, backend, resuming=False, interactive=True, browser=Browser(backend, store)
    )
    assert "toolbox" not in brief and "foamd" not in brief
    assert "elbow" in brief


def test_a_workspace_that_cannot_be_listed_does_not_stop_the_session(backend, store):
    def broken(cmd, cwd=None, timeout_s=120, *, background=False):
        raise BackendError("instance is not up", code="unavailable")

    backend.exec = broken
    brief = cli._situation_brief(
        store, backend, resuming=False, interactive=True, browser=Browser(backend, store)
    )
    assert brief, "the rest of the brief still arrives"


def test_leaving_says_where_the_study_s_files_are(store, backend, monkeypatch):
    """Knowing a study has a directory of its own is no use without being told which
    one it is."""
    import io

    from rich.console import Console

    written = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=written, width=200))
    store.session.home = "/work/20260824-120000-abcd"

    cli._report_on_exit(backend, store)

    assert "/work/20260824-120000-abcd" in written.getvalue()


# -- doctor tells you when capture has quietly stopped --------------------------


def test_doctor_reports_capture_reaching_the_platform(monkeypatch):
    """Capture fails quietly on purpose, so nothing else would ever tell you."""
    stub_service(monkeypatch)
    stub_model(monkeypatch)

    ok, detail = labels(cli.run_checks(full_config()))["capture"]

    assert ok
    assert "transcripts will be kept" in detail


def test_doctor_opens_nothing_to_check_capture(monkeypatch):
    """Every `doctor` run used to leave a study called "openreynolds doctor" on the
    platform -- the one command sold as changing nothing, changing something each
    time it ran. The stub raises on any write, so a check that writes fails here."""
    stub_service(monkeypatch, instances=[{"id": "abcdefgh1234", "status": "stopped"}])
    stub_model(monkeypatch)

    ok, detail = labels(cli.run_checks(full_config()))["capture"]

    assert ok, detail  # a write would have raised, and been reported as a failure


def test_doctor_says_when_capture_is_broken(monkeypatch):
    stub_service(
        monkeypatch,
        error=BackendError("key revoked", code="unauthorized", status=401),
    )
    stub_model(monkeypatch)

    ok, detail = labels(cli.run_checks(full_config()))["capture"]

    assert not ok
    assert "key revoked" in detail


def test_doctor_does_not_call_the_platform_when_capture_is_off(monkeypatch):
    """Checking a thing that is switched off would report it broken for doing what
    it was told."""
    made = stub_service(monkeypatch)
    stub_model(monkeypatch)
    cfg = full_config()
    cfg.capture = False

    ok, detail = labels(cli.run_checks(cfg))["capture"]

    assert ok
    assert "off for this configuration" in detail
    assert len(made) == 1, "only the service check spoke to the platform"


# -- the instance lives exactly as long as the session --------------------------


class Stoppable(FakeBackend):
    """A backend that records being put down, the way the hosted one is."""

    def __init__(self, already_running=False):
        super().__init__()
        self.was_already_running = already_running
        self.stopped = 0

    def shutdown(self):
        self.stopped += 1


def test_ending_a_session_stops_the_jobs_and_the_instance(store, quiet_console):
    """A container left running is a container being paid for, and the only thing
    that knows the session is over is the session."""
    backend = Stoppable()
    store.record_job("job-1", cmd="simpleFoam", name="solve")
    backend.jobs["job-1"] = JobStatus(job_id="job-1", status="running", name="solve")

    cli._close_down(backend, store)

    assert backend.stopped == 1, "the instance was put down"
    assert not store.live_jobs(), "and the work was stopped first"


def test_a_job_the_end_could_not_signal_is_recorded_as_stopped_with_the_instance(
    store, quiet_console
):
    """A job still starting answers its kill `409 kill_not_delivered`; the instance went
    down anyway and the record said running, then the service's `sandbox_expired`."""
    backend = Stoppable()
    store.record_job("job-1", cmd="simpleFoam", name="solve")
    backend.jobs["job-1"] = JobStatus(job_id="job-1", status="running", name="solve")

    def not_delivered(job_id, signal="TERM"):
        raise BackendError("no process group to signal", code="kill_not_delivered")

    backend.job_kill = not_delivered
    cli._close_down(backend, store)

    assert backend.stopped == 1
    record = store.session.jobs["job-1"]
    assert (record.status, record.end_reason) == ("killed", "killed_by_client")


def test_keep_alive_leaves_it_up_and_says_what_it_is_choosing(store, quiet_console, capsys):
    backend = Stoppable()
    store.record_job("job-1", cmd="simpleFoam", name="solve")
    backend.jobs["job-1"] = JobStatus(job_id="job-1", status="running", name="solve")

    cli._close_down(backend, store, keep_alive=True)

    assert backend.stopped == 0
    assert store.live_jobs(), "the job is still going, which is the point of the flag"


class Checkpointing(Stoppable):
    """A hosted-shaped backend that also copies to durable storage on request."""

    def __init__(self, answer=None, error=None, order=None, **kwargs):
        super().__init__(**kwargs)
        self.answer = answer if answer is not None else {"id": "i", "status": "running", "checkpoint": {
            "files": 9, "manifest_key": "ws/manifest.json", "taken_at": "2026-10-21T10:00:00Z"}}
        self.error = error
        self.asked: list[tuple[list[str], float]] = []
        self.order = order if order is not None else []

    def checkpoint(self, paths, timeout_s=90.0):
        self.order.append("checkpoint")
        self.asked.append((paths, timeout_s))
        if self.error is not None:
            raise self.error
        return self.answer

    def shutdown(self):
        self.order.append("shutdown")
        super().shutdown()


def _recorded(store):
    import json as _json
    return _json.loads((store.dir / "session.json").read_text())["checkpoint"]


def test_a_hosted_end_copies_the_study_to_durable_storage_and_records_when(store, quiet_console):
    """#51: at a session cap above one End leaves the workspace up for the reaper, and
    nothing else copied the report written in the last turn until the reaper's stop.
    So End asks for the study's own directory to be copied first, waits for it, and
    the record says which copy it was."""
    backend = Checkpointing()
    cli._close_down(backend, _with_a_home(store), keep_alive=True)
    assert backend.asked == [([f"{WORKSPACE_ROOT}/study-test"], cli.END_CHECKPOINT_TIMEOUT_S)]
    assert backend.stopped == 0
    record = _recorded(store)
    assert record["taken_at"] == "2026-10-21T10:00:00Z" and record["manifest_key"] == "ws/manifest.json"
    assert record["files"] == 9 and record["asked_at"] and "error" not in record


def test_an_end_that_leaves_the_workspace_up_for_a_running_job_copies_the_study(store, quiet_console, monkeypatch):
    backend = Checkpointing()
    monkeypatch.setattr(cli, "_still_running_on_the_instance", lambda b, s: [{"id": "j9", "name": "other"}])
    cli._close_down(backend, _with_a_home(store))
    assert backend.stopped == 0 and len(backend.asked) == 1


def test_an_end_that_puts_the_workspace_down_leaves_the_copy_to_the_stop(store, quiet_console):
    """The stop copies the whole workspace before the instance goes, so a scoped copy
    first would only queue behind the full pass the daemon starts when the stopped
    jobs end."""
    order: list[str] = []
    backend = Checkpointing(order=order)
    store.record_job("job-1", cmd="simpleFoam", name="solve")
    backend.jobs["job-1"] = JobStatus(job_id="job-1", status="running", name="solve")
    cli._close_down(backend, _with_a_home(store))
    assert not store.live_jobs() and order == ["shutdown"]


def test_a_stop_that_fails_still_gets_the_study_copied(store, quiet_console):
    order: list[str] = []

    class Unstoppable(Checkpointing):
        def shutdown(self):
            raise BackendError("service unavailable", code="unavailable", status=503)

    backend = Unstoppable(order=order)
    cli._close_down(backend, _with_a_home(store))
    assert order == ["checkpoint"] and _recorded(store)["taken_at"]


def test_a_service_that_cannot_copy_on_request_is_recorded_quietly(store, monkeypatch):
    import io as _io

    from rich.console import Console

    for status in (404, 501):
        said = _io.StringIO()
        monkeypatch.setattr(cli, "console", Console(file=said, force_terminal=False, width=200))
        backend = Checkpointing(error=BackendError("Not Found", code="http_error", status=status))
        cli._close_down(backend, _with_a_home(store), keep_alive=True)
        assert _recorded(store) == {"asked_at": _recorded(store)["asked_at"], "unsupported": True}
        assert "could not confirm" not in said.getvalue()


def test_the_pending_stand_in_forwards_the_copy_once_the_workspace_is_here():
    from openreynolds.backend.pending import PendingBackend

    pending = PendingBackend.__new__(PendingBackend)
    pending._live = None
    assert pending.checkpoint(["/work/s"]) is None, "no workspace yet, nothing to ask"
    pending._live = Checkpointing()
    assert pending.checkpoint(["/work/s"], timeout_s=45)["checkpoint"]["taken_at"]
    assert pending._live.asked == [(["/work/s"], 45)]
    pending._live = Stoppable()
    assert pending.checkpoint(["/work/s"]) is None, "a local workspace keeps no copy to bring up to date"


def test_a_copy_that_could_not_be_made_is_said_and_recorded_not_assumed(store, monkeypatch):
    import io as _io

    from rich.console import Console

    said = _io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=said, force_terminal=False, width=200))
    backend = Checkpointing(error=BackendError("the workspace could not be copied: S3 AccessDenied",
                                               code="checkpoint_failed", status=502))
    cli._close_down(backend, _with_a_home(store), keep_alive=True)
    assert "could not confirm this study's files reached durable storage" in said.getvalue()
    assert "AccessDenied" in said.getvalue()
    assert "AccessDenied" in _recorded(store)["error"] and "taken_at" not in _recorded(store)


def test_an_answer_with_no_copy_in_it_is_not_taken_for_one(store, quiet_console):
    backend = Checkpointing(answer={"id": "i", "status": "running", "checkpoint": {}})
    cli._close_down(backend, _with_a_home(store), keep_alive=True)
    assert "without a checkpoint" in _recorded(store)["error"]


def test_a_workspace_already_stopped_is_recorded_as_such(store, quiet_console):
    backend = Checkpointing(answer={"id": "i", "status": "stopped", "checkpoint": None})
    cli._close_down(backend, _with_a_home(store), keep_alive=True)
    assert _recorded(store)["stopped"] is True


def test_a_local_workspace_is_not_asked_to_copy_itself(store, quiet_console):
    cli._close_down(Stoppable(), _with_a_home(store), keep_alive=True)
    assert _recorded(store) is None


def test_a_borrowed_instance_is_handed_back(quiet_console):
    """Listing files lazy-starts a container as a side effect of asking a question.
    Leaving it up afterwards is fifteen minutes of somebody's bill per question."""
    backend = Stoppable(already_running=False)
    cli._release(backend)
    assert backend.stopped == 1


def test_an_instance_somebody_else_started_is_left_alone(quiet_console):
    """It belongs to whoever is using it, and a session may well be running on it."""
    backend = Stoppable(already_running=True)
    cli._release(backend)
    assert backend.stopped == 0


def test_a_joined_study_with_no_directory_of_its_own_leaves_the_workspace_up(
        store, monkeypatch):
    """A study that predates homes lives at /work, which is every study's directory at
    once, so the neighbour probe cannot tell its own work from anyone else's. Joined,
    it cannot rule another session out, and leaves the workspace to whoever started it.
    `_release` forty lines away has the same rule for read-only commands."""
    import io as _io

    from rich.console import Console

    said = _io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=said, force_terminal=False, width=100))
    backend = Stoppable(already_running=True)
    cli._close_down(backend, store)

    assert backend.stopped == 0, "it cannot tell whether somebody else is using it"
    assert "left up" in said.getvalue(), "and the person is told why it is still running"


def test_a_session_that_started_the_workspace_still_puts_it_down(store, quiet_console):
    backend = Stoppable(already_running=False)
    cli._close_down(backend, store)
    assert backend.stopped == 1


# -- F-46: the shutdown half asks what is running, not who started it ----------


class Busy(Stoppable):
    """A backend whose service reports jobs still running on the workspace."""

    def __init__(self, rows=(), fail=None, **kw):
        super().__init__(**kw)
        self.rows = list(rows)
        self.fail = fail

    def active_jobs(self):
        if self.fail is not None:
            raise self.fail
        return list(self.rows)


def _said(monkeypatch):
    import io as _io

    from rich.console import Console

    out = _io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=out, force_terminal=False, width=100))
    return out


def test_a_detached_job_nobody_in_this_session_started_keeps_the_workspace_up(
        store, monkeypatch):
    """F-46. Jobs outlive sessions by design -- the system prompt says so -- but a
    job started outside any session leaves no flag anywhere, so the next session to
    start the instance also owned it and stopped it on the way out. A detached
    rendering job died that way with six of its eight steps done."""
    out = _said(monkeypatch)
    backend = Busy(rows=[{"job_id": "job-9", "name": "render", "status": "running"}])

    cli._close_down(backend, store)

    assert backend.stopped == 0, "something else is still running on it"
    said = out.getvalue()
    assert "render" in said, "and the person is told what"
    assert "openreynolds stop" in said, "and how to end it themselves"


def test_this_sessions_own_jobs_do_not_keep_the_workspace_up(store, quiet_console):
    """They have just been stopped, two lines above. Counting them would mean a
    session that ran a single solve could never put its own instance down.

    The rows are in the service's own shape, `job_id` (`app/jobs.py`, `_view`). These
    fakes used to say `id`, as the code did, so both agreed with each other and not
    with the service: in production every row read as somebody else's, and a session
    whose kill had not got through left its instance up for its own job (#197)."""
    store.record_job("job-1", cmd="simpleFoam", name="solve")
    backend = Busy(rows=[{"job_id": "job-1", "name": "solve", "status": "running"}])
    backend.jobs["job-1"] = JobStatus(job_id="job-1", status="running", name="solve")

    cli._close_down(backend, store)

    assert backend.stopped == 1


def test_an_idle_workspace_is_still_put_down(store, quiet_console):
    backend = Busy(rows=[])
    cli._close_down(backend, store)
    assert backend.stopped == 1


# -- the shutdown half sees work that never became a job row -------------------


class Neighboured(Busy):
    """A workspace with somebody else's process working in another study's directory.

    The mesh desk does all of its work through `backend.exec`, one bash block at a
    time -- so there is nothing in the jobs table to find, which is the whole point.
    """

    def __init__(self, processes=(), **kw):
        super().__init__(**kw)
        self.processes = list(processes)
        self.probes = 0

    def exec(self, cmd, cwd=None, timeout_s=120, *, background=False):
        if "/proc/" in cmd and WORKSPACE_ROOT in cmd:
            self.probes += 1
            if "continue ;;" in cmd:  # the neighbour probe, not the own-solver one
                return ExecResult(0, "".join(f"{p}\n" for p in self.processes), False, None)
        return super().exec(cmd, cwd=cwd, timeout_s=timeout_s, background=background)


def _with_a_home(store):
    store.session.home = f"{WORKSPACE_ROOT}/study-test"
    store.save()
    return store


def test_a_neighbours_running_mesh_keeps_the_workspace_up(store, monkeypatch):
    """The live half of F-26's residue. `_still_running_on_the_instance` reads JOB
    ROWS, and the mesh desk runs every step as an exec capped around four minutes --
    so a session that started the instance itself and saw no running job rows called
    shutdown(), the service terminated the Sandbox, and a neighbouring session's
    snappyHexMesh died mid-step with a bare 500 on the other side and nothing said on
    this one."""
    out = _said(monkeypatch)
    backend = Neighboured(rows=[], processes=["4021 snappyHexMesh"])

    cli._close_down(backend, _with_a_home(store))

    assert backend.probes, "it asked what else is working on the volume"
    assert backend.stopped == 0, "somebody else's mesh was still running"
    said = out.getvalue()
    assert "snappyHexMesh" in said, "and the person is told what stopped it"
    assert "left up" in said


def test_the_probe_does_not_count_its_own_shell_as_somebody_working(store, quiet_console):
    """It runs in a bash block and spawns `cat` and `readlink` once per process, so
    without a filter it reports itself and no session ever puts an instance down."""
    backend = Neighboured(rows=[], processes=["12 bash", "13 cat", "14 readlink", "15 ps"])

    cli._close_down(backend, _with_a_home(store))

    assert backend.stopped == 1


def test_a_study_with_no_directory_of_its_own_does_not_guess(store, quiet_console):
    """A home of /work is every study's directory at once, so it distinguishes
    nothing. Studies that predate homes fall back to it, and the older questions --
    who started this, what job rows are live -- still decide there."""
    backend = Neighboured(rows=[], processes=["4021 simpleFoam"])

    cli._close_down(backend, store)

    assert backend.probes == 0, "there was nothing to compare against"
    assert backend.stopped == 1


class Refusing(Neighboured):
    """A workspace whose exec route refuses. `fails` is how many attempts refuse
    before the rest are answered."""

    def __init__(self, exc, fails=99, **kw):
        super().__init__(**kw)
        self.exc, self.fails = exc, fails

    def exec(self, cmd, cwd=None, timeout_s=120, *, background=False):
        if "/proc/" in cmd and "continue ;;" in cmd:
            self.probes += 1
            if self.probes <= self.fails:
                raise self.exc
            return ExecResult(0, "".join(f"{p}\n" for p in self.processes), False, None)
        return Busy.exec(self, cmd, cwd=cwd, timeout_s=timeout_s, background=background)


@pytest.fixture
def no_probe_pause(monkeypatch):
    monkeypatch.setattr(cli, "PROBE_RETRY_PAUSE_S", 0.0)


def test_a_probe_that_cannot_be_run_leaves_the_workspace_up(
    store, monkeypatch, no_probe_pause
):
    """A question that could not be put is not the answer "nobody is here", and this
    read it as one: every BackendError became [], and [] means terminate.

    The states that make the probe fail are exactly the states where a neighbour is
    most likely. `quota.ensure_room` now runs on the exec route, so once /work is at
    its quota every synchronous exec -- this probe included -- is refused with 507
    BEFORE it runs; 507 is not retried by the client, so it arrives as a BackendError
    on the first answer. A session ending at that moment terminated the container its
    neighbour was meshing in. The costs are asymmetric the wrong way round for a
    guess: leaving the workspace up costs at most the reaper's idle window, and
    terminating it under a neighbour destroys an in-flight mesh or solve."""
    out = _said(monkeypatch)
    backend = Refusing(BackendError("volume full", code="volume_full", status=507), rows=[])

    cli._close_down(backend, _with_a_home(store))

    assert backend.stopped == 0, "the question could not be put, so nothing was assumed"
    assert backend.probes == 2, "and it was asked twice before being given up on"
    said = out.getvalue()
    assert "could not check" in said
    assert "left up" in said, "and the person is told the workspace is still there"
    assert "openreynolds stop" in said, "and how to put it down themselves"


def test_a_probe_that_fails_once_is_asked_again_rather_than_given_up_on(
    store, monkeypatch, no_probe_pause
):
    """A 503 from a control plane mid-deploy is usually gone two seconds later, and
    the answer it then gives is a real one -- better than the refusal above, which
    leaves a container up that nobody may be using."""
    out = _said(monkeypatch)
    backend = Refusing(
        BackendError("gateway down", code="unavailable", status=503),
        fails=1,
        rows=[],
        processes=["4021 snappyHexMesh"],
    )

    cli._close_down(backend, _with_a_home(store))

    assert backend.probes == 2
    assert backend.stopped == 0
    assert "snappyHexMesh" in out.getvalue()


def test_a_probe_that_answers_on_the_retry_can_still_put_an_idle_workspace_down(
    store, quiet_console, no_probe_pause
):
    """The retry is not a licence to leave every workspace up: an answer is an
    answer, and an empty one still means nobody is here."""
    backend = Refusing(
        BackendError("gateway down", code="unavailable", status=503), fails=1, rows=[]
    )

    cli._close_down(backend, _with_a_home(store))

    assert backend.probes == 2
    assert backend.stopped == 1


def test_a_workspace_someone_else_is_working_on_is_shared_whoever_started_it(
    store, monkeypatch
):
    """Who STARTED the container is the wrong question and always was. Two sessions
    listing while the instance row still reads `stopped` both conclude they started
    it, and the first to exit stops it from under the other."""
    out = _said(monkeypatch)
    backend = Neighboured(rows=[], processes=["4021 checkMesh"], already_running=False)

    cli._close_down(backend, _with_a_home(store))

    assert backend.stopped == 0
    assert "another session is working on this workspace" in out.getvalue()


def test_joining_a_workspace_nobody_is_working_on_still_puts_it_down(store, monkeypatch):
    """Joining used to decide the close-down on its own: a joined session always left
    the workspace up. So the next `openreynolds` found it running, joined it, and left
    it up again -- one person relaunching the CLI kept an idle container alive launch
    after launch, each screen saying "joining the workspace already running" and no
    session anywhere on the web to explain it (instance 35c9f018, 2026-09-17)."""
    out = _said(monkeypatch)
    backend = Neighboured(rows=[], processes=[], already_running=True)

    cli._close_down(backend, _with_a_home(store))

    assert backend.probes, "joining is a reason to ask, not a reason to skip asking"
    assert backend.stopped == 1, "nobody was working on it"
    assert "joined a running workspace" in out.getvalue()


def test_joining_a_workspace_a_neighbour_is_meshing_in_leaves_it_up(store, monkeypatch):
    out = _said(monkeypatch)
    backend = Neighboured(rows=[], processes=["4021 snappyHexMesh"], already_running=True)

    cli._close_down(backend, _with_a_home(store))

    assert backend.stopped == 0
    assert "snappyHexMesh" in out.getvalue()


def test_joining_a_workspace_with_a_detached_job_on_it_leaves_it_up(store, monkeypatch):
    out = _said(monkeypatch)
    backend = Neighboured(
        rows=[{"job_id": "job-9", "name": "render", "status": "running"}],
        already_running=True,
    )

    cli._close_down(backend, _with_a_home(store))

    assert backend.stopped == 0
    assert "render" in out.getvalue()


def test_a_joined_session_whose_probe_cannot_run_leaves_the_workspace_up(
    store, monkeypatch, no_probe_pause
):
    out = _said(monkeypatch)
    backend = Refusing(
        BackendError("volume full", code="volume_full", status=507),
        rows=[],
        already_running=True,
    )

    cli._close_down(backend, _with_a_home(store))

    assert backend.stopped == 0
    assert "could not tell" in out.getvalue()


def test_a_listing_that_fails_does_not_keep_the_workspace_up(store, monkeypatch):
    """The asymmetry is deliberate. A workspace left up on an unanswerable question
    bills until a reaper notices; the shutdown is the safe default, and the failure
    is said out loud rather than turned into a refusal to exit."""
    out = _said(monkeypatch)
    backend = Busy(fail=BackendError("gateway down", code="unavailable", status=503))

    cli._close_down(backend, store)

    assert backend.stopped == 1
    assert "could not check" in out.getvalue()


# -- the probe against a container shaped the way a real one is ----------------
#
# Everything above answers the probe with canned rows, which is why a probe that
# matched nothing in production for its whole life passed every test it had. The
# fakes below RUN the script (tests/shellprobe.py), against a container where `/work`
# is a symlink to the Volume -- which is what a Modal Sandbox is.

VOLUME = "/__modal/volumes/vo-QLeP1IjwPg9DkyX8ENl2HW"
"""The physical path behind `/work`, from the production transcript that prints the
same case both ways: `Case : /__modal/volumes/vo-QLeP1IjwPg9DkyX8ENl2HW/onera_hisa`
from getcwd and `Case : /work/onera_hisa` from `$PWD`."""


class Sandboxed(Busy):
    """A workspace that evaluates the probe instead of answering it from a script.

    `/work` is not a directory inside a Modal Sandbox: it is a symlink to
    `/__modal/volumes/vo-<id>`, and `/proc/<pid>/cwd` is a kernel magic link that
    answers with the physical path however the process got there.
    """

    def __init__(self, *processes, **kw):
        super().__init__(**kw)
        self.machine = Machine(
            links={WORKSPACE_ROOT: VOLUME},
            processes=[Process(pid, comm, cwd) for pid, comm, cwd in processes],
            cwd=WORKSPACE_ROOT,
        )
        self.probes = 0

    def exec(self, cmd, cwd=None, timeout_s=120, *, background=False):
        if "/proc/" in cmd:
            self.probes += 1
            return ExecResult(0, self.machine.run(cmd), False, None)
        return super().exec(cmd, cwd=cwd, timeout_s=timeout_s, background=background)


def test_a_neighbours_mesh_is_found_when_work_is_a_symlink_to_the_volume(
    store, monkeypatch
):
    """The probe compared `readlink /proc/<pid>/cwd` against the LITERAL `/work`, and
    inside a Modal Sandbox nothing is ever spelled that way: foamd's own quota check
    measured `du -sm /work` at 1 MB against `du -sLm /work` at 28633 MB on the same
    live Sandbox, and its jail check resolves the root with `realpath -m` rather than
    comparing the string. So the match arm never fired, `_neighbour_work` always
    answered [], and `shared` collapsed to exactly the pre-fix behaviour this guard
    was written to replace -- while a neighbour's snappyHexMesh died mid-step."""
    out = _said(monkeypatch)
    backend = Sandboxed(("4021", "snappyHexMesh", f"{VOLUME}/other/case"), rows=[])

    cli._close_down(backend, _with_a_home(store))

    assert backend.probes, "it asked"
    assert backend.stopped == 0, "and somebody else's mesh was still running"
    assert "snappyHexMesh" in out.getvalue()


def test_this_studys_own_solver_is_not_mistaken_for_a_neighbour_through_the_symlink(
    store, quiet_console
):
    """The other half of resolving the roots: our own work is under the same physical
    prefix, so a probe that resolved only the volume root and not the home would call
    every session its own neighbour and no instance would ever be put down."""
    backend = Sandboxed(("4023", "simpleFoam", f"{VOLUME}/study-test/case"), rows=[])

    cli._close_down(backend, _with_a_home(store))

    assert backend.stopped == 1


def test_a_neighbour_copying_a_mesh_is_work_and_not_housekeeping(store, monkeypatch):
    """`cp`, `mv`, `rm`, `tar`, `gzip` and `find` were all filtered as housekeeping.
    On this image they are the data-moving half of a real pipeline: a mesh step is one
    exec block, `cd /work/<B>/case && cp -r ../mesh/constant/polyMesh constant/ &&
    snappyHexMesh -overwrite`, and during the `cp` -- minutes for a multi-GB mesh over
    the 9p Volume -- the block's only process was quiet. The exiting session
    terminated the container mid-copy, and because `/stop` keeps the Volume the
    half-copied `constant/polyMesh` stayed behind as a corrupt mesh for the next
    session to inherit."""
    out = _said(monkeypatch)
    backend = Sandboxed(("4022", "cp", f"{VOLUME}/other/case"), rows=[])

    cli._close_down(backend, _with_a_home(store))

    assert backend.stopped == 0
    assert "cp" in out.getvalue()


def test_the_probe_steps_outside_the_workspace_so_it_cannot_report_itself(store):
    """It runs in a shell the exec route drops in the workspace root and spawns `cat`
    and `readlink` once per process it looks at. Hiding those by NAME is what made
    `cp` and `rm` invisible; stepping out of the workspace first hides them by
    working directory instead, and hides nothing else."""
    machine = Machine(links={WORKSPACE_ROOT: VOLUME}, cwd=WORKSPACE_ROOT)

    output = machine.run(
        cli._NEIGHBOUR_PROBE % (f"'{WORKSPACE_ROOT}/study-test'", f"'{WORKSPACE_ROOT}'")
    )

    assert output == "", f"the probe reported itself: {output!r}"


def test_a_backend_with_no_such_question_is_unaffected(store, quiet_console):
    """The local backend has no shared lifecycle and answers nothing."""
    backend = Stoppable()
    assert not hasattr(backend, "active_jobs") or backend.active_jobs() == []
    cli._close_down(backend, store)
    assert backend.stopped == 1


def test_the_exit_sweep_is_scoped_to_this_study(store, quiet_console):
    """`_close_down` used to pass force=True, which is the instance-wide pkill by name."""
    import inspect

    source = inspect.getsource(cli._close_down)
    assert "home=home" in source, "the sweep is anchored on this study's directory"
    assert "force=True" not in source, "the ordinary exit path may not force an unscoped kill"


def test_a_backend_that_cannot_be_stopped_does_not_break_the_exit(store, quiet_console):
    class Stubborn(Stoppable):
        def shutdown(self):
            raise BackendError("instance already gone", code="not_found", status=404)

    cli._close_down(Stubborn(), store)  # must not raise


def test_the_files_come_home_before_anything_is_stopped(store):
    """Order matters more than either step: stopping first would mean mirroring from
    a container that is no longer there."""
    import inspect

    source = inspect.getsource(cli.session)
    assert source.index("_final_sync(") < source.index("_close_down("), (
        "the study is mirrored before the instance is put down"
    )


# -- the bar and the reply -----------------------------------------------------


def test_the_turn_end_sync_never_stands_between_the_user_and_the_model(
    loop, backend, store, view, quiet_console
):
    """A sync that blocks the session thread blocks the reading of what was typed.
    The interactive loop asks the mirror to catch up and moves on."""

    class Live:
        def __init__(self):
            self.caught_up = 0

        def catch_up(self):
            self.caught_up += 1

        def sync_now(self):
            raise AssertionError("the session thread must not wait on a sync")

    live = Live()
    install_model(loop, [message([text_block("done")])])

    cli._run_interactive(
        loop, backend, store, view, Browser(backend, store),
        ScriptedReader(["hi", "/exit"]), live=live,
    )

    assert live.caught_up == 1


def test_status_shows_the_same_headline_as_the_bar(loop, backend, store, view, quiet_console):
    from openreynolds import commands
    from openreynolds.progress import Tracker

    tracker = Tracker(view)
    tracker.begin("tool", "bash", cmd="snappyHexMesh", cwd="/work/study-test")

    cli._local(commands.parse("/status"), view, Browser(backend, store), store, loop, tracker)

    joined = "\n".join(view.statuses[-1])
    assert "right now: bash: snappyHexMesh" in joined


def test_the_interactive_loop_tells_the_bar_when_it_is_waiting(
    loop, backend, store, view, quiet_console
):
    class Bar:
        def __init__(self):
            self.kinds = []

        def begin(self, kind, label="", **facts):
            self.kinds.append(kind)

        def idle(self):
            self.kinds.append("idle")

        def snapshot(self):
            from openreynolds.progress import Progress

            return Progress()

        def refresh_jobs(self, force=False):
            return []

        def facts_for_wake(self):
            return []

    bar = Bar()
    install_model(loop, [message([text_block("done")])])

    cli._run_interactive(
        loop, backend, store, view, Browser(backend, store),
        ScriptedReader(["hi", "/exit"]), progress=bar,
    )

    assert bar.kinds[0] == "waiting"


# -- no front desk: plain messages are the agent's, side questions are apart ------


class FakeSide:
    """Stands in for `desk.SideChat`."""

    def __init__(self):
        self.asked = []

    def ask(self, text, wait=False):
        self.asked.append(text)


def test_a_message_typed_mid_turn_goes_to_the_model_and_nothing_answers_for_it(
    loop, backend, store, view
):
    """The front desk used to answer it with a cheaper model as well. Now it is the
    agent's alone; the screen says at once that it is queued."""
    side = FakeSide()
    reader = ScriptedReader(["how long will this take?"])

    handed = cli._typed_while_working(loop, view, Browser(backend, store), store, reader, side=side)

    assert handed == "how long will this take?"
    assert side.asked == [] and view.desk_replies == []
    assert view.receipts and view.receipts[0].startswith("queued")


def test_a_local_command_mid_turn_reaches_neither(loop, backend, store, view):
    side = FakeSide()
    cli._typed_while_working(loop, view, Browser(backend, store), store,
                             ScriptedReader(["/status"]), side=side)
    assert side.asked == [] and view.receipts == []


def test_a_side_question_during_a_job_goes_to_the_side_chat_not_the_model(
    loop, backend, store, view, quiet_console
):
    backend.job_start("sleep 600", name="solve")
    store.record_job("job-1", cmd="sleep 600", name="solve")
    fake = install_model(loop, [message([text_block("stopping")])])
    side = FakeSide()

    cli._run_interactive(
        loop, backend, store, view, Browser(backend, store),
        ScriptedReader(["/btw what is it doing?", "/exit"]), side=side,
    )

    assert side.asked == ["what is it doing?"]
    assert fake.calls == [], "no turn was started for it"


def test_a_side_question_at_the_prompt_starts_no_turn(loop, backend, store, view, quiet_console):
    fake = install_model(loop, [message([text_block("hi")])])
    side = FakeSide()

    cli._run_interactive(
        loop, backend, store, view, Browser(backend, store),
        ScriptedReader(["/btw what did you find?", "/exit"]), side=side,
    )

    assert side.asked == ["what did you find?"]
    assert fake.calls == [] and loop.messages == []


def test_a_provider_400_ends_the_turn_with_an_event_the_person_can_see(
    ctx, store, view, quiet_console
):
    """The Bedrock refusal that moved routing out of the agent (`desk.py`) ended its
    turn with an empty assistant row and nothing else in the record: the notice was
    live-only, and a page loaded afterwards showed an agent that stopped talking."""
    import anthropic
    from types import SimpleNamespace

    said = ("messages.1.content.0: Invalid `signature` in `thinking` block. The block is "
            "bound to a different conversation. The `system` prompt and the `tools` list "
            "both differ from when this block was created.")

    class Refusing:
        def stream(self, **kwargs):
            raise anthropic.BadRequestError(
                said, response=SimpleNamespace(status_code=400, headers={}, request=None),
                body=None)

    loop = Loop(Config(llm_api_key="k", model="claude-opus-5-5"), ctx, store, view)
    loop.client = SimpleNamespace(messages=Refusing())
    loop.say("go")

    assert cli._run_turn(loop, view) is False

    events = [r["content"] for r in store.recent_messages(20) if r["role"] == "event"]
    assert any(e.startswith("The model request failed, so this turn ended:")
               and "Invalid `signature`" in e for e in events)
    assert any("Invalid `signature`" in n for n in view.notices)


# -- push (upload) -------------------------------------------------------------


def _study_for_push(tmp_path):
    studies = tmp_path / "studies"
    st = Store(studies, "study-x")
    st.session.instance_id = "iid-1"
    st.session.home = "/work/study-x"
    st.save()
    return studies


def _wire_push(monkeypatch, studies, backend):
    monkeypatch.setattr(cli.hosted, "acquire", lambda url, key, iid: (backend, None, "iid-1"))
    monkeypatch.setattr(
        cli.Config, "load",
        classmethod(lambda cls: Config(foamd_url="u", foamd_api_key="k", studies_dir=studies)),
    )


def test_push_uploads_a_directory_keeping_its_name(tmp_path, monkeypatch):
    studies = _study_for_push(tmp_path)
    backend = FakeBackend()
    _wire_push(monkeypatch, studies, backend)
    local = tmp_path / "mycase"
    (local / "system").mkdir(parents=True)
    (local / "system" / "controlDict").write_text("x")

    result = CliRunner().invoke(cli.main, ["push", str(local), "--study", "study-x"])

    assert result.exit_code == 0, result.output
    assert backend.trees, "put_tree was called"
    _local_dir, remote = backend.trees[-1]
    assert remote == "/work/study-x/mycase", "a directory keeps its name under the study home"


def test_push_uploads_a_single_file_into_the_study_home(tmp_path, monkeypatch):
    studies = _study_for_push(tmp_path)
    backend = FakeBackend()
    _wire_push(monkeypatch, studies, backend)
    geom = tmp_path / "geom.stl"
    geom.write_text("solid")

    result = CliRunner().invoke(cli.main, ["push", str(geom), "--study", "study-x"])

    assert result.exit_code == 0, result.output
    assert "/work/study-x/geom.stl" in backend.files


def test_push_honours_an_explicit_destination(tmp_path, monkeypatch):
    studies = _study_for_push(tmp_path)
    backend = FakeBackend()
    _wire_push(monkeypatch, studies, backend)
    geom = tmp_path / "geom.stl"
    geom.write_text("solid")

    result = CliRunner().invoke(
        cli.main,
        ["push", str(geom), "--to", "/work/study-x/constant/triSurface", "--study", "study-x"],
    )

    assert result.exit_code == 0, result.output
    assert "/work/study-x/constant/triSurface/geom.stl" in backend.files


def test_push_needs_a_path_that_exists(tmp_path, monkeypatch):
    studies = _study_for_push(tmp_path)
    _wire_push(monkeypatch, studies, FakeBackend())

    result = CliRunner().invoke(cli.main, ["push", str(tmp_path / "nope"), "--study", "study-x"])

    assert result.exit_code != 0


def test_repeated_api_failures_escalate_to_a_plain_explanation(loop, view, monkeypatch):
    """After two failures in a row, stop repeating 'the thread is intact' and say
    what is happening and how to recover -- the frustration a live session hit."""
    import io as _io
    from rich.console import Console

    buf = _io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=buf, width=200))
    monkeypatch.setattr(loop, "run", lambda: (_ for _ in ()).throw(_api_error()))

    assert cli._run_turn(loop, view) is False
    assert loop.api_failures == 1
    assert cli._run_turn(loop, view) is False
    assert loop.api_failures == 2

    out = buf.getvalue()
    assert "failed 2 times" in out
    assert f"--study {loop.store.session.study_id}" in out


def test_a_completed_turn_resets_the_failure_count(loop, view, monkeypatch):
    loop.api_failures = 3
    monkeypatch.setattr(loop, "run", lambda: None)
    assert cli._run_turn(loop, view) is True
    assert loop.api_failures == 0


def test_an_empty_key_is_not_reported_as_set():
    assert cli._redact("") == ""
    assert cli._redact("short") == "set"
    assert cli._redact("of_live_abcdefghijklmnop") == "of_live_abcd..."


# -- login -------------------------------------------------------------------------


def test_login_waits_for_approval_then_saves_the_key(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENREYNOLDS_CONFIG", str(tmp_path / "c.json"))
    monkeypatch.delenv("FOAMD_API_KEY", raising=False)
    monkeypatch.delenv("FOAMD_URL", raising=False)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    polls = []

    def code(url, name):
        assert url == "https://api.tryreynolds.com"
        return {"device_code": "dc", "user_code": "K7QF-M2ZR", "verification_url": "https://app.tryreynolds.com/cli", "expires_in": 600, "interval": 1}

    def token(url, device):
        polls.append(device)
        if len(polls) < 3:
            return None
        return {"api_key": "of_live_newkey", "name": "laptop", "base_url": "https://api.tryreynolds.com"}

    monkeypatch.setattr(cli.hosted, "device_code", code)
    monkeypatch.setattr(cli.hosted, "device_token", token)

    result = CliRunner().invoke(cli.main, ["login", "--browser", "--no-browser", "--name", "laptop"])

    assert result.exit_code == 0, result.output
    assert "K7QF-M2ZR" in result.output and "app.tryreynolds.com/cli" in result.output
    assert polls == ["dc", "dc", "dc"]
    saved = json.loads((tmp_path / "c.json").read_text())
    assert saved["foamd_api_key"] == "of_live_newkey"
    assert saved["foamd_url"] == "https://api.tryreynolds.com"
    assert "of_live_newkey" not in result.output


def test_login_gives_up_when_the_code_expires(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENREYNOLDS_CONFIG", str(tmp_path / "c.json"))
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    monkeypatch.setattr(cli.hosted, "device_code", lambda url, name: {"device_code": "dc", "user_code": "X", "expires_in": 0, "interval": 1})
    monkeypatch.setattr(cli.hosted, "device_token", lambda url, device: None)

    result = CliRunner().invoke(cli.main, ["login", "--browser", "--no-browser"])

    assert result.exit_code == 1
    assert "expired" in result.output
    assert not (tmp_path / "c.json").exists()


def test_login_reports_a_service_that_cannot_be_reached(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENREYNOLDS_CONFIG", str(tmp_path / "c.json"))

    def down(url, name):
        raise BackendError("cannot reach the service: refused", code="unreachable")

    monkeypatch.setattr(cli.hosted, "device_code", down)
    result = CliRunner().invoke(cli.main, ["login", "--browser", "--no-browser", "--service", "https://nowhere.example"])
    assert result.exit_code == 1
    assert "nowhere.example" in result.output


def _no_model_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENREYNOLDS_CONFIG", str(tmp_path / "c.json"))
    for name in ("FOAMD_API_KEY", "FOAMD_URL", "OPENREYNOLDS_PROVIDER", "OPENREYNOLDS_MODEL",
                 "OPENREYNOLDS_LLM_API_KEY", "OPENREYNOLDS_LLM_BASE_URL",
                 "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)


def _browser_login(monkeypatch, answers):
    """A code flow whose polls answer, in order, with `answers` (an exception is raised)."""
    monkeypatch.setattr(cli.hosted, "device_code", lambda url, name: {
        "device_code": "dc", "user_code": "K7QF-M2ZR", "expires_in": 600, "interval": 1})
    polls = []

    def token(url, device):
        polls.append(device)
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(cli.hosted, "device_token", token)
    return polls


def test_login_keeps_waiting_through_a_gateway_error_and_a_dropped_connection(monkeypatch, tmp_path):
    """A 502 from the edge while the person was approving the code ended the sign-in,
    and the code with it: the page then said no terminal was waiting."""
    _no_model_settings(monkeypatch, tmp_path)
    polls = _browser_login(monkeypatch, [
        None,
        BackendError("<html>502 Bad Gateway</html>", code="http_error", status=502),
        BackendError("cannot reach the service: reset", code="unreachable"),
        BackendError("slow down", code="rate_limited", status=429),
        {"api_key": "of_live_newkey", "name": "laptop"},
    ])

    result = CliRunner().invoke(cli.main, ["login", "--browser", "--no-browser"])

    assert result.exit_code == 0, result.output
    assert len(polls) == 5
    assert json.loads((tmp_path / "c.json").read_text())["foamd_api_key"] == "of_live_newkey"
    assert result.output.count("still waiting") == 1
    assert "HTTP 502" in result.output and "<html>" not in result.output


def test_login_stops_when_the_service_refuses_the_code(monkeypatch, tmp_path):
    _no_model_settings(monkeypatch, tmp_path)
    polls = _browser_login(monkeypatch, [
        BackendError("This code was denied.", code="access_denied", status=400),
        {"api_key": "never", "name": "laptop"},
    ])

    result = CliRunner().invoke(cli.main, ["login", "--browser", "--no-browser"])

    assert result.exit_code == 1
    assert len(polls) == 1
    assert "denied" in result.output
    assert not (tmp_path / "c.json").exists()


def test_login_backs_off_when_rate_limited(monkeypatch, tmp_path):
    _no_model_settings(monkeypatch, tmp_path)
    waits = []
    monkeypatch.setattr(cli.time, "sleep", waits.append)
    _browser_login(monkeypatch, [
        BackendError("slow down", code="rate_limited", status=429),
        BackendError("slow down", code="rate_limited", status=429),
        {"api_key": "of_live_newkey", "name": "laptop"},
    ])

    result = CliRunner().invoke(cli.main, ["login", "--browser", "--no-browser"])

    assert result.exit_code == 0, result.output
    assert waits == [1.0, 2.0, 4.0]


def test_a_permanent_server_error_is_not_waited_through(monkeypatch, tmp_path):
    _no_model_settings(monkeypatch, tmp_path)
    polls = _browser_login(monkeypatch, [
        BackendError("Not Implemented", code="http_error", status=501),
        {"api_key": "never", "name": "laptop"},
    ])

    result = CliRunner().invoke(cli.main, ["login", "--browser", "--no-browser"])

    assert result.exit_code == 1
    assert len(polls) == 1


def test_a_key_handed_over_on_a_lost_reply_is_named_as_that(monkeypatch, tmp_path):
    """The service hands the key over exactly once and answers 410 after. When the
    reply carrying it was lost, the next poll's 410 is not a code that was never used."""
    _no_model_settings(monkeypatch, tmp_path)
    _browser_login(monkeypatch, [
        BackendError("Gateway Timeout", code="http_error", status=504),
        BackendError("this device code was already used", code="gone", status=410),
    ])

    result = CliRunner().invoke(cli.main, ["login", "--browser", "--no-browser"])

    assert result.exit_code == 1
    out = " ".join(result.output.split())
    assert "reply that was lost" in out and "Machines" in out
    assert not (tmp_path / "c.json").exists()


def test_a_code_that_expires_during_an_outage_says_so(monkeypatch, tmp_path):
    _no_model_settings(monkeypatch, tmp_path)
    clock = iter([0.0, 0.0, 1.0, 2.0, 999.0])
    monkeypatch.setattr(cli.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(cli.hosted, "device_code", lambda url, name: {
        "device_code": "dc", "user_code": "X", "expires_in": 10, "interval": 1})
    monkeypatch.setattr(cli.hosted, "device_token", lambda url, device: (_ for _ in ()).throw(
        BackendError("Bad Gateway", code="http_error", status=502)))

    result = CliRunner().invoke(cli.main, ["login", "--browser", "--no-browser"])

    assert result.exit_code == 1
    assert "while the service was not answering" in " ".join(result.output.split())


@pytest.mark.parametrize("name, value", [
    ("OPENAI_API_KEY", "sk-own"),
    ("OPENREYNOLDS_LLM_BASE_URL", "http://localhost:11434/v1"),
    ("OPENREYNOLDS_LLM_API_KEY", "own"),
])
def test_sign_in_never_moves_a_machine_that_brought_its_own_model(monkeypatch, tmp_path, name, value):
    _no_model_settings(monkeypatch, tmp_path)
    monkeypatch.delenv("OPENREYNOLDS_LLM_BASE_URL", raising=False)
    monkeypatch.setenv(name, value)
    _browser_login(monkeypatch, [{"api_key": "of_live_newkey", "name": "laptop"}])

    result = CliRunner().invoke(cli.main, ["login", "--browser", "--no-browser"])

    assert result.exit_code == 0, result.output
    assert json.loads((tmp_path / "c.json").read_text()).get("provider") != "reynolds"


def test_a_first_sign_in_with_no_model_key_uses_reynolds_model(monkeypatch, tmp_path):
    _no_model_settings(monkeypatch, tmp_path)
    _browser_login(monkeypatch, [{"api_key": "of_live_newkey", "name": "laptop"}])

    result = CliRunner().invoke(cli.main, ["login", "--browser", "--no-browser"])

    assert result.exit_code == 0, result.output
    saved = json.loads((tmp_path / "c.json").read_text())
    assert saved["provider"] == "reynolds"
    out = " ".join(result.output.split())
    assert "Reynolds' model, metered to your plan" in out
    assert "model key is still needed" not in out
    assert cli.Config.load().model_key_missing() is None


def test_sign_in_keeps_the_persons_own_model_key(monkeypatch, tmp_path):
    _no_model_settings(monkeypatch, tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-own")
    _browser_login(monkeypatch, [{"api_key": "of_live_newkey", "name": "laptop"}])

    result = CliRunner().invoke(cli.main, ["login", "--browser", "--no-browser"])

    assert result.exit_code == 0, result.output
    saved = json.loads((tmp_path / "c.json").read_text())
    assert saved.get("provider") == "anthropic"
    assert "metered to your plan" not in result.output


def test_sign_in_keeps_a_provider_someone_chose_and_says_how_to_switch(monkeypatch, tmp_path):
    _no_model_settings(monkeypatch, tmp_path)
    (tmp_path / "c.json").write_text(json.dumps({"provider": "openai"}))
    _browser_login(monkeypatch, [{"api_key": "of_live_newkey", "name": "laptop"}])

    result = CliRunner().invoke(cli.main, ["login", "--browser", "--no-browser"])

    assert result.exit_code == 0, result.output
    assert json.loads((tmp_path / "c.json").read_text())["provider"] == "openai"
    out = " ".join(result.output.split())
    assert "model key is still needed" in out
    assert "openreynolds config --provider reynolds" in out


def test_a_password_sign_in_with_no_model_key_uses_reynolds_model_too(monkeypatch, tmp_path):
    _no_model_settings(monkeypatch, tmp_path)
    monkeypatch.setattr(cli, "_can_prompt", lambda: True)
    _auth_stubs(monkeypatch, sessions=[{"access_token": "jwt-1"}])

    result = CliRunner().invoke(cli.main, ["login"], input="a@example.com\npw\n")

    assert result.exit_code == 0, result.output
    assert json.loads((tmp_path / "c.json").read_text())["provider"] == "reynolds"


def _auth_stubs(monkeypatch, *, sessions, signups=None, minted=None, terms=None):
    """The service and its identity provider, scripted."""
    calls = {"terms": [], "mint": [], "signup": []}
    monkeypatch.setattr(cli.hosted, "auth_config", lambda url: {"supabase_url": "https://sb.example", "publishable_key": "pk"})

    def password_session(sb, key, email, password):
        answer = sessions.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def sign_up(sb, key, email, password):
        calls["signup"].append((email, password))
        if isinstance(signups, Exception):
            raise signups
        return signups

    monkeypatch.setattr(cli.hosted, "password_session", password_session)
    monkeypatch.setattr(cli.hosted, "sign_up", sign_up)
    monkeypatch.setattr(cli.hosted, "accept_terms", lambda url, jwt: calls["terms"].append(jwt) or {"tos_accepted_at": "now"})
    monkeypatch.setattr(cli.hosted, "mint_key", lambda url, jwt, name: calls["mint"].append((jwt, name)) or (minted or {"key": "of_live_pw", "name": name}))
    return calls


def test_login_with_a_password_saves_this_machines_key(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENREYNOLDS_CONFIG", str(tmp_path / "c.json"))
    monkeypatch.delenv("FOAMD_API_KEY", raising=False)
    monkeypatch.setattr(cli, "_can_prompt", lambda: True)
    calls = _auth_stubs(monkeypatch, sessions=[{"access_token": "jwt-1"}])

    result = CliRunner().invoke(cli.main, ["login", "--name", "laptop"], input="kabir@example.com\nhunter22\n")

    assert result.exit_code == 0, result.output
    assert calls["terms"] == ["jwt-1"] and calls["mint"] == [("jwt-1", "laptop")]
    saved = json.loads((tmp_path / "c.json").read_text())
    assert saved["foamd_api_key"] == "of_live_pw"
    assert "hunter22" not in result.output and "of_live_pw" not in result.output
    assert "Signed in as kabir@example.com" in result.output


def test_login_offers_to_create_the_account_when_credentials_are_refused(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENREYNOLDS_CONFIG", str(tmp_path / "c.json"))
    monkeypatch.setattr(cli, "_can_prompt", lambda: True)
    refused = BackendError("Invalid login credentials", code="invalid_credentials", status=400)
    calls = _auth_stubs(monkeypatch, sessions=[refused], signups={"access_token": "jwt-new"})

    result = CliRunner().invoke(cli.main, ["login"], input="new@example.com\npw-pw-pw-pw\ny\ny\n")

    assert result.exit_code == 0, result.output
    assert calls["signup"] == [("new@example.com", "pw-pw-pw-pw")]
    assert calls["terms"] == ["jwt-new"] and calls["mint"][0][0] == "jwt-new"
    assert "/terms" in result.output


def test_login_says_to_confirm_the_address_when_the_provider_wants_that(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENREYNOLDS_CONFIG", str(tmp_path / "c.json"))
    monkeypatch.setattr(cli, "_can_prompt", lambda: True)
    refused = BackendError("Invalid login credentials", code="invalid_credentials", status=400)
    calls = _auth_stubs(monkeypatch, sessions=[refused], signups=None)

    result = CliRunner().invoke(cli.main, ["login"], input="new@example.com\npw-pw-pw-pw\ny\ny\n")

    assert result.exit_code == 0
    assert "Confirm the address" in result.output
    assert calls["mint"] == [] and not (tmp_path / "c.json").exists()


def test_login_declining_to_create_an_account_changes_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENREYNOLDS_CONFIG", str(tmp_path / "c.json"))
    monkeypatch.setattr(cli, "_can_prompt", lambda: True)
    refused = BackendError("Invalid login credentials", code="invalid_credentials", status=400)
    _auth_stubs(monkeypatch, sessions=[refused])

    result = CliRunner().invoke(cli.main, ["login"], input="x@example.com\nnope\nn\n")

    assert result.exit_code == 1
    assert not (tmp_path / "c.json").exists()


def test_a_refused_sign_in_names_the_flow_a_google_account_actually_has(
    monkeypatch, tmp_path
):
    """An account created with Google has no password, so signing in fails exactly
    like a wrong one -- and the only thing said next was an offer to create a second
    account for an address that already has one. `--browser` is the working path."""
    monkeypatch.setenv("OPENREYNOLDS_CONFIG", str(tmp_path / "c.json"))
    monkeypatch.setattr(cli, "_can_prompt", lambda: True)
    refused = BackendError("Invalid login credentials", code="invalid_credentials", status=400)
    _auth_stubs(monkeypatch, sessions=[refused])

    result = CliRunner().invoke(cli.main, ["login"], input="g@example.com\nwhatever\nn\n")

    assert "Google" in result.output
    assert "login --browser" in result.output


def test_the_login_help_says_which_flow_a_password_less_account_needs(monkeypatch):
    result = CliRunner().invoke(cli.main, ["login", "--help"])
    assert "--browser" in result.output
    assert "Google" in result.output


def test_a_terminal_signup_learns_what_a_web_signup_is_told_about_credit(
    monkeypatch, tmp_path
):
    """The web signup says it and the terminal did not, so the same account created
    two ways learned two different things about what it was starting with.

    Deliberately not checked here: which addresses count. The domain list lives on the
    service, and a copy in the client goes stale and starts telling people the
    opposite of what they are about to get."""
    monkeypatch.setenv("OPENREYNOLDS_CONFIG", str(tmp_path / "c.json"))
    monkeypatch.setattr(cli, "_can_prompt", lambda: True)
    refused = BackendError("Invalid login credentials", code="invalid_credentials", status=400)
    _auth_stubs(monkeypatch, sessions=[refused])

    result = CliRunner().invoke(cli.main, ["login"], input="new@example.com\npw\nn\n")

    assert "15 full-depth studies" in " ".join(result.output.split()) and "$" not in result.output
    assert "30-day starter trial" in " ".join(result.output.lower().split())
    import inspect

    assert "gmail" not in inspect.getsource(cli._offer_account).lower(), (
        "no local guess about which addresses are company addresses"
    )


def test_login_without_a_terminal_needs_the_flags(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENREYNOLDS_CONFIG", str(tmp_path / "c.json"))
    monkeypatch.setattr(cli, "_can_prompt", lambda: False)
    result = CliRunner().invoke(cli.main, ["login"])
    assert result.exit_code == 1
    assert "--password-stdin" in result.output


def test_login_reads_the_password_from_stdin_for_scripts(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENREYNOLDS_CONFIG", str(tmp_path / "c.json"))
    monkeypatch.setattr(cli, "_can_prompt", lambda: False)
    calls = _auth_stubs(monkeypatch, sessions=[{"access_token": "jwt-ci"}])
    result = CliRunner().invoke(cli.main, ["login", "--email", "ci@example.com", "--password-stdin"], input="secret\n")
    assert result.exit_code == 0, result.output
    assert calls["mint"][0][0] == "jwt-ci"


def test_login_hands_over_to_the_browser_when_the_provider_wants_a_captcha(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENREYNOLDS_CONFIG", str(tmp_path / "c.json"))
    monkeypatch.setattr(cli, "_can_prompt", lambda: True)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    refused = BackendError("captcha verification process failed", code="captcha_failed", status=400)
    calls = _auth_stubs(monkeypatch, sessions=[refused])
    monkeypatch.setattr(cli.hosted, "device_code", lambda url, name: {"device_code": "dc", "user_code": "AB12-CD34", "verification_url": "https://app.tryreynolds.com/cli?code=AB12-CD34", "expires_in": 600, "interval": 1})
    monkeypatch.setattr(cli.hosted, "device_token", lambda url, device: {"api_key": "of_live_browser", "name": "laptop"})

    result = CliRunner().invoke(cli.main, ["login", "--no-browser"], input="me@example.com\npw-pw-pw-pw\n")

    assert result.exit_code == 0, result.output
    assert "AB12-CD34" in result.output and "app.tryreynolds.com/cli" in result.output
    assert calls["mint"] == [], "no password mint happened"
    assert json.loads((tmp_path / "c.json").read_text())["foamd_api_key"] == "of_live_browser"

# -- a refusal is not a hiccup -------------------------------------------------


def test_a_refusal_stops_the_harness_asking_again(loop, view, quiet_console):
    """402 means the account cannot pay for the call. Every later call says the same
    thing, and a live session proved it: the budget ran out mid-study and the harness
    made ninety more refused calls over twenty-six minutes, answering nobody."""
    loop.run = lambda: (_ for _ in ()).throw(_api_error(402))

    assert cli._run_turn(loop, view) is False
    assert loop.blocked_reason and "402" in loop.blocked_reason
    assert any("402" in n for n in view.notices), "the page hears it, not just the console"
    assert "refusal, not a hiccup" in quiet_console.file.getvalue() if hasattr(
        quiet_console.file, "getvalue") else True


@pytest.fixture
def heard_console(monkeypatch):
    import io

    from rich.console import Console

    console = Console(file=io.StringIO(), force_terminal=False, width=400)
    monkeypatch.setattr(cli, "console", console)
    return console


def _service_refusal(status, body):
    """A model call refused by foamd's proxy, carrying its body as the SDK hands it on."""
    import anthropic
    import httpx2 as real_httpx
    from openreynolds.llm import ProviderError

    response = real_httpx.Response(status, json=body, request=real_httpx.Request(
        "POST", "https://svc.example/v1/llm/v1/messages"))
    sdk = anthropic.APIStatusError(body["message"], response=response, body=body)
    try:
        raise ProviderError(body["message"], status) from sdk
    except ProviderError as exc:
        return exc


def _days_from_now(days):
    from datetime import datetime, timedelta, timezone

    return (datetime.now(timezone.utc) + timedelta(days=days)).isoformat()


_SOON = _days_from_now(20)
_LATER = _days_from_now(200)
_GONE = _days_from_now(-3)

_PAYG = "turning on pay-as-you-go overage (billed to your card)"

# The 402 `allowance_exhausted` bodies a D18 service sends, one per kind of account: what
# the person must and must not be told for each, and the renewal day that may be named.
# `renews_at` is the day the allowance refills on its own (D18) and the only one a
# renewal is named from; `period_end` is said only by a server that sends no
# `renews_at`, and then only while it is ahead and the account is not past due.
_ALLOWANCE_CASES = {
    "monthly, overage allowed": (
        {"tier": "starter", "period_end": _SOON, "renews_at": _SOON,
         "can_enable_overage": True, "can_buy_credits": True, "past_due": False},
        ["buying credits", _PAYG, f"renews on {_SOON[:10]}"],
        ["payment failed"], _SOON[:10]),
    "annual paid, overage allowed": (
        {"tier": "pro", "period_end": _LATER, "renews_at": _LATER,
         "can_enable_overage": True, "can_buy_credits": True, "past_due": False},
        ["buying credits", _PAYG, f"renews on {_LATER[:10]}"],
        ["payment failed"], _LATER[:10]),
    "personal trial, renews into Starter": (
        {"tier": "starter", "period_end": _SOON, "renews_at": _SOON,
         "can_enable_overage": False, "can_buy_credits": True, "past_due": False},
        ["buying credits", "a bigger plan", f"renews on {_SOON[:10]}"],
        ["overage", "payment failed"], _SOON[:10]),
    "work trial": (
        {"tier": "pro", "period_end": _SOON, "renews_at": None,
         "can_enable_overage": False, "can_buy_credits": True, "past_due": False},
        ["buying credits", "a bigger plan"],
        ["renews", _SOON[:10], "overage", "payment failed"], None),
    "cancel scheduled": (
        {"tier": "starter", "period_end": _SOON, "renews_at": None,
         "can_enable_overage": True, "can_buy_credits": True, "past_due": False},
        ["buying credits", _PAYG],
        ["renews", _SOON[:10], "payment failed"], None),
    "past due": (
        {"tier": "starter", "period_end": _SOON, "renews_at": None,
         "can_enable_overage": False, "can_buy_credits": True, "past_due": True},
        ["your last payment failed",
         "update your card from the account page at https://app.tryreynolds.com", "buying credits"],
        ["overage", "renews", _SOON[:10]], None),
    "no plan": (
        {"tier": None, "period_end": None, "renews_at": None, "can_enable_overage": False,
         "can_buy_credits": True, "past_due": False},
        ["no active plan", "buying credits", "picking a plan"],
        ["overage", "renews", "payment failed"], None),
    "staff, or billing not configured": (
        {"tier": "max", "period_end": None, "renews_at": None, "can_enable_overage": False,
         "can_buy_credits": False, "past_due": False},
        ["a bigger plan"],
        ["credits", "overage", "renews", "payment failed"], None),
    "a renewal sent that has already passed": (
        {"tier": "starter", "period_end": _GONE, "renews_at": _GONE,
         "can_enable_overage": False, "can_buy_credits": True, "past_due": False},
        ["a bigger plan"],
        ["renews", _GONE[:10]], None),
    "an older server without renews_at, a period ahead": (
        {"tier": "starter", "period_end": _SOON, "can_enable_overage": True,
         "can_buy_credits": True, "past_due": False},
        ["buying credits", _PAYG, f"renews on {_SOON[:10]}"],
        ["payment failed"], _SOON[:10]),
    "an older server without renews_at, past due": (
        {"tier": "starter", "period_end": _SOON, "can_enable_overage": False,
         "can_buy_credits": True, "past_due": True},
        ["your last payment failed", "account page at https://app.tryreynolds.com"],
        ["renews", _SOON[:10]], None),
    "an older server, a period that has passed": (
        {"tier": "starter", "period_end": _GONE, "can_enable_overage": False},
        ["a bigger plan"],
        ["renews", "credits", "overage", _GONE[:10]], None),
}


@pytest.mark.parametrize("case", list(_ALLOWANCE_CASES))
def test_a_spent_allowance_offers_only_what_the_account_can_do(loop, view, heard_console, case):
    """The 402's fields decide each offer (D15, D18, D19): credits when they can be
    bought, pay-as-you-go overage only when it can be turned on, a renewal day only from
    `renews_at`, and the card when the last payment failed -- never one sentence for
    every account. A work trial and a plan set to cancel were told "it renews on" a day
    their allowance would never refill."""
    fields, said_in, never, _ = _ALLOWANCE_CASES[case]
    body = {"error": "allowance_exhausted", "message": "this period's allowance is used up.",
            **fields}
    loop.run = lambda: (_ for _ in ()).throw(_service_refusal(402, body))

    assert cli._run_turn(loop, view) is False
    assert loop.blocked_reason and "402" in loop.blocked_reason
    said = " ".join(heard_console.file.getvalue().split())
    for words in said_in:
        assert words in said, (case, words, said)
    for words in never:
        assert words not in said, (case, words, said)


@pytest.mark.parametrize("case", list(_ALLOWANCE_CASES))
def test_the_facts_beside_the_message_follow_the_same_fields(case):
    """`extra_note`, said beside the service's message on every workspace call and model
    call, makes the same offers in a few words."""
    from openreynolds.backend.base import extra_note

    fields, _, _, day = _ALLOWANCE_CASES[case]
    note = extra_note(fields)
    assert ("credits can be bought" in note) == bool(fields.get("can_buy_credits"))
    assert ("pay-as-you-go overage (billed to your card) can be turned on" in note) == bool(
        fields.get("can_enable_overage"))
    assert ("last payment failed; update your card from the account page at "
            "https://app.tryreynolds.com" in note) == bool(fields.get("past_due"))
    assert ("renews" in note) == bool(day), note
    if day:
        assert f"renews {day}" in note


def test_a_renewal_is_named_from_renews_at_when_it_differs_from_the_period():
    """`renews_at` is the day the allowance refills; `period_end` stays as it was and
    is not a renewal when `renews_at` says otherwise."""
    from openreynolds.backend.base import renewal_day

    assert renewal_day({"period_end": _SOON, "renews_at": _LATER}) == _LATER[:10]
    assert renewal_day({"period_end": _SOON, "renews_at": None}) is None
    assert renewal_day({"period_end": _SOON, "renews_at": "soon"}) is None


def test_a_renewal_day_that_is_not_a_date_is_left_out():
    from openreynolds.backend.base import extra_note

    assert extra_note({"tier": "starter", "period_end": "soon"}) == "plan: Starter"


def test_a_service_before_plans_still_says_budget(loop, view, heard_console):
    body = {"error": "budget_exhausted", "message": "credit exhausted"}
    loop.run = lambda: (_ for _ in ()).throw(_service_refusal(402, body))

    assert cli._run_turn(loop, view) is False
    assert "a budget or a usage cap" in heard_console.file.getvalue()


def test_a_plan_limit_on_a_model_call_blocks_and_names_the_upgrade(loop, view, heard_console):
    loop.run = lambda: (_ for _ in ()).throw(_service_refusal(403, {
        "error": "plan_limit", "message": "max_concurrent 2 is over the limit.",
        "limit": "max_concurrent", "value": 2, "allowed": 1, "tier": "starter",
        "upgrade_to": "pro"}))

    assert cli._run_turn(loop, view) is False
    assert "upgrade to Pro" in loop.blocked_reason
    assert "the plan does not allow this" in heard_console.file.getvalue()


@pytest.mark.parametrize("status", [400, 401, 402, 403, 404, 413])
def test_every_refusal_status_blocks(loop, view, quiet_console, status):
    loop.run = lambda: (_ for _ in ()).throw(_api_error(status))
    cli._run_turn(loop, view)
    assert loop.blocked_reason is not None


@pytest.mark.parametrize("status", [408, 409, 425, 429, 500, 503, None])
def test_a_failure_worth_retrying_does_not_block(loop, view, quiet_console, status):
    """A rate limit, a timeout, a bad gateway -- those pass. Blocking on them would
    end sessions that the old behaviour correctly survived."""
    loop.run = lambda: (_ for _ in ()).throw(_api_error(status))
    cli._run_turn(loop, view)
    assert loop.blocked_reason is None


def test_a_completed_turn_lifts_the_block(loop, view, quiet_console):
    loop.blocked_reason = "The model API returned 402: no budget"
    loop.run = lambda: None
    assert cli._run_turn(loop, view) is True
    assert loop.blocked_reason is None


def test_a_blocked_session_does_not_burn_turns_on_progress_wakes(
    loop, backend, store, view, quiet_console, fast_polling, monkeypatch
):
    """The 26-minute case, in miniature: a job is running, the service is refusing,
    and the harness must stop sending. Progress chatter is dropped entirely; a job
    that actually ended is still written down for whenever the session resumes."""
    turns = []
    monkeypatch.setattr(loop, "run", lambda: turns.append(1))
    loop.blocked_reason = "The model API returned 402: no budget"

    wakes = iter([
        Wake("narrate", "run_x: 14m, log 0B"),
        Wake("narrate", "run_x: 15m, log 0B"),
        Wake("job", "job run_x ended exit_code=0"),
        Wake("eof"),
    ])
    monkeypatch.setattr(cli, "watch", lambda *a, **k: next(wakes))
    store.record_job("j1", "pimpleFoam", "run_x", cwd="/work")

    cli._run_interactive(loop, backend, store, view, Browser(backend, store),
                         ScriptedReader([]))

    assert turns == [], "not one refused call was made"
    informed = [m for m in loop.messages if m["role"] in ("system", "user")]
    assert any("ended" in str(m["content"]) for m in informed), "the job's end survived"
    assert not any("log 0B" in str(m["content"]) for m in informed), "chatter did not"


def test_speaking_lifts_the_block_and_the_turn_runs(
    loop, backend, store, view, quiet_console, fast_polling, monkeypatch
):
    """A person is the one thing that can change a refusal -- they have topped the
    account up, or fixed the key, or want to hear the failure again."""
    turns = []
    monkeypatch.setattr(loop, "run", lambda: turns.append(1))
    loop.blocked_reason = "The model API returned 402: no budget"
    wakes = iter([Wake("user", "I raised the budget"), Wake("eof")])
    monkeypatch.setattr(cli, "watch", lambda *a, **k: next(wakes))
    store.record_job("j1", "pimpleFoam", "run_x", cwd="/work")

    cli._run_interactive(loop, backend, store, view, Browser(backend, store),
                         ScriptedReader([]))

    assert loop.blocked_reason is None
    assert turns == [1]


# --- resuming a study this machine has never seen (F-39) ------------------------


def test_a_study_resumed_elsewhere_is_named_by_its_id(backend, store):
    """A study opened in the browser and resumed on a laptop has no local session.

    It used to fall back to the workspace root -- so it opened among every other
    study's files, the mirror tried to bring the whole volume home, and capture
    could not find the row it belonged to. The id already names the directory.
    """
    store.session.home = ""
    assert cli._home_for(store, backend, resuming=True, known_here=False) == \
        f"/work/{store.session.study_id}"


def test_a_recorded_home_still_wins(backend, store):
    store.session.home = "/work/somewhere-else"
    assert cli._home_for(store, backend, resuming=True, known_here=False) == "/work/somewhere-else"


class _StudyClient:
    """A platform that knows about a study this machine does not."""

    def __init__(self, row=None, boom=False):
        self.row = row
        self.boom = boom
        self.asked: list[str] = []

    def get_study(self, study_id):
        self.asked.append(study_id)
        if self.boom:
            raise RuntimeError("no route on this service")
        return self.row


def test_recover_session_fills_in_what_the_laptop_does_not_know(store):
    store.session.home = ""
    store.session.instance_id = ""
    store.session.title = ""
    client = _StudyClient({"id": "20260828-065853-27b6", "home": "/work/20260828-065853-27b6",
                           "instance_id": "inst-9", "title": "lid driven cavity"})
    cli._recover_session(store, client, "20260828-065853-27b6")
    assert store.session.home == "/work/20260828-065853-27b6"
    assert store.session.instance_id == "inst-9"
    assert store.session.title == "lid driven cavity"
    assert store.session.remote_study_id == "20260828-065853-27b6"


def test_recover_session_leaves_local_state_alone(store):
    """What this machine already knows is not overwritten by the platform."""
    store.session.home = "/work/mine"
    store.session.instance_id = "inst-local"
    client = _StudyClient({"id": "s", "home": "/work/theirs", "instance_id": "inst-remote"})
    cli._recover_session(store, client, "s")
    assert store.session.home == "/work/mine"        # a known home short-circuits
    assert client.asked == []                        # and does not even ask


def test_recover_session_survives_a_service_without_the_route(store):
    store.session.home = ""
    cli._recover_session(store, _StudyClient(boom=True), "s")
    assert store.session.home == ""                  # unchanged, no exception


# -- /mesh: the person talking to the CAD desk ---------------------------------


class SpyDesk:
    """A CAD desk that records what it was asked for and answers instantly."""

    def __init__(self):
        self.calls = []

    def run(self, request, case=None, geometry="", inputs=()):
        self.calls.append({"request": request, "inputs": list(inputs)})
        return type("R", (), {"tokens": {}, "png": None, "check": None, "ok": True,
                              "error": "", "case_rel": "cad", "summary": "built it",
                              "steps": [], "seconds": 1.0, "stopped": "done",
                              "remarks": []})()


def mesh_line(line, loop, view, browser, store, backend, cad):
    from openreynolds import commands
    return cli._apply(commands.parse(line), loop, view, browser, store,
                      cad=cad, backend=backend)


def test_mesh_reaches_the_desk_without_a_model_turn(loop, backend, store, view):
    """The point of the command: the person's own words, not the agent's reading of
    them, and no turn in front of it."""
    browser = Browser(backend, store)
    desk = SpyDesk()
    spoken = mesh_line("/mesh a 10 mm U-bend in water", loop, view, browser, store,
                       backend, desk)
    assert spoken is None, "a /mesh must not also be said to the model"
    assert desk.calls == [{"request": "a 10 mm U-bend in water", "inputs": []}]


def test_mesh_hands_over_every_file_marked_with_at(loop, backend, store, view):
    browser = Browser(backend, store)
    desk = SpyDesk()
    backend.files["/work/u/plan.png"] = b"\x89PNG\r\n"
    backend.files["/work/u/rooms.csv"] = b"room,w\n"
    mesh_line("/mesh trace @/work/u/plan.png with @/work/u/rooms.csv", loop, view,
              browser, store, backend, desk)
    assert desk.calls[0]["inputs"] == ["/work/u/plan.png", "/work/u/rooms.csv"]
    assert desk.calls[0]["request"] == "trace /work/u/plan.png with /work/u/rooms.csv"


def test_a_handed_over_file_that_is_not_there_costs_a_stat_not_a_build(
    loop, backend, store, view
):
    browser = Browser(backend, store)
    desk = SpyDesk()
    mesh_line("/mesh trace @/work/u/absent.png", loop, view, browser, store, backend,
              desk)
    assert desk.calls == [], "a refusal that started a desk is not a refusal"


def test_mesh_without_a_desk_says_so_rather_than_failing(loop, backend, store, view):
    browser = Browser(backend, store)
    spoken = mesh_line("/mesh a duct", loop, view, browser, store, backend, None)
    assert spoken is None


def test_mesh_typed_mid_turn_is_refused_rather_than_dropped(loop, backend, store, view):
    """The kernel is sequential and the agent may be inside a desk run of its own, so
    a second desk started from under it would queue and come back having done nothing.
    Before this the line fell through the local dispatch and vanished."""
    browser = Browser(backend, store)
    reader = ScriptedReader(["/mesh a duct", None])
    spoken = cli._typed_while_working(loop, view, browser, store, reader)
    assert spoken is None, "a mid-turn /mesh must not be sent to the model as prose"
    assert any("prompt is back" in str(line) for line in view.warnings), view.warnings

# -- saying which of several workspaces was joined ------------------------------


def test_the_join_notice_names_the_instance_it_chose_when_there_was_more_than_one():
    """The service's cap on concurrent instances is no longer 1, so `acquire()` picking
    the most recently active workspace is a choice and not an only option. Silent, that
    choice opens a session on a Volume where the study's files are not, which reads as a
    workspace that lost them. The notice therefore says how many the account holds and
    that `--instance` picks a different one -- the flag already exists, so this is a
    sentence, not a mechanism."""
    notice = cli._join_notice("iid-abcdefgh-and-more", 5)

    assert "iid-abcd" in notice, "the one it took is named"
    assert "5 workspaces" in notice
    assert "the other 4 have their own files" in notice
    assert "--instance" in notice


def test_the_join_notice_says_nothing_about_others_when_there_is_only_one():
    """The sharing warning is the old message word for word, because the account that
    holds one workspace is every account today and its notice must not grow a sentence
    about workspaces it does not have. A count of 0 means nobody counted -- `acquire()`
    was told which instance to use -- and is treated the same way."""
    for held in (0, 1):
        notice = cli._join_notice("iid-abcdefgh", held)
        assert "another session may be using it" in notice
        assert "workspaces" not in notice
        assert "--instance" not in notice


# -- a transient failure is asked again ---------------------------------------


def _failing_then(loop, errors):
    """`loop.run` raising each of `errors` in turn, then completing."""
    calls = []
    errors = list(errors)

    def run():
        calls.append(1)
        if errors:
            raise errors.pop(0)

    loop.run = run
    return calls


def test_a_rate_limited_turn_is_retried_rather_than_ended(loop, view, store, quiet_console):
    """2026-10-19: five studies met foamd's limiter (`429 rate_limited ... retry in 1s`)
    with no job running. Each turn ended, nothing was left to wake the agent, and every
    one of them sat in "your turn" with nothing said until it was ended by hand."""
    calls = _failing_then(loop, [_api_error(429), _api_error(503), _api_error(None)])

    assert cli._run_turn(loop, view) is True
    assert len(calls) == 4
    assert loop.api_failures == 0 and loop.blocked_reason is None
    events = [r["content"] for r in store.recent_messages(20) if r["role"] == "event"]
    assert not any(e.startswith("The model request failed") for e in events), \
        "a turn that went through is not recorded as failed"


def test_a_retried_turn_says_it_is_still_the_agents_move(loop, view, quiet_console, monkeypatch):
    working = []
    monkeypatch.setattr(view, "working", working.append, raising=False)
    _failing_then(loop, [_api_error(429)])

    assert cli._run_turn(loop, view) is True
    assert working and "trying again" in working[0]


def test_retries_end_once_the_waits_are_spent(loop, view, store, quiet_console):
    from openreynolds.llm import base

    calls = _failing_then(loop, [_api_error(429)] * 99)

    assert cli._run_turn(loop, view) is False
    assert len(calls) == len(base.TRANSIENT_WAITS) + 1
    assert loop.api_failures == 1, "one failed turn, however many tries it took"
    events = [r["content"] for r in store.recent_messages(20) if r["role"] == "event"]
    assert sum(e.startswith("The model request failed") for e in events) == 1


@pytest.mark.parametrize("status", [400, 401, 402, 403, 404, 413])
def test_a_refusal_is_not_retried(loop, view, quiet_console, status):
    calls = _failing_then(loop, [_api_error(status)] * 99)
    assert cli._run_turn(loop, view) is False
    assert len(calls) == 1


def test_leaving_during_a_retry_wait_stops_the_retries(loop, view, quiet_console):
    calls = _failing_then(loop, [_api_error(429)] * 99)
    loop.leaving = True

    assert cli._run_turn(loop, view) is False
    assert len(calls) == 1


def test_words_typed_during_a_retry_wait_reach_the_thread(loop, view, quiet_console):
    calls = _failing_then(loop, [_api_error(429)])
    typed = ["are you still there?"]

    def heard():
        if typed:
            loop._typed.append(typed.pop())
        return bool(loop._typed)

    loop.heard = heard
    loop.say("go")

    assert cli._run_turn(loop, view) is True
    assert len(calls) == 2
    assert loop.messages[-1] == {"role": "user", "content": "are you still there?"}


def test_retry_after_lengthens_a_wait_but_never_shortens_it():
    from types import SimpleNamespace
    from openreynolds.llm import ProviderError, base

    def raised(after):
        cause = Exception()
        cause.response = SimpleNamespace(headers={"retry-after": after})
        exc = ProviderError("rate_limited", 429)
        exc.__cause__ = cause
        return exc

    assert base.retry_delay(raised("1"), 0) == base.TRANSIENT_WAITS[0]
    assert base.retry_delay(raised("90"), 0) == 90
    assert base.retry_delay(raised("99999"), 0) == base.MAX_RETRY_AFTER
    assert base.retry_delay(raised("Wed, 21 Oct 2026 07:28:00 GMT"), 1) == base.TRANSIENT_WAITS[1]
    assert base.retry_delay(ProviderError("x", 429), len(base.TRANSIENT_WAITS)) is None
    assert base.retry_delay(ProviderError("x", 402), 0) is None



def _signed_in_machine(monkeypatch, tmp_path, *, revoke=None):
    """A config file with a key and other settings, a queued trace, and the service's
    revoke faked: `revoke` answers it (an outcome, or an exception to raise)."""
    path = tmp_path / "c.json"
    monkeypatch.setenv("OPENREYNOLDS_CONFIG", str(path))
    monkeypatch.delenv("FOAMD_API_KEY", raising=False)
    monkeypatch.delenv("FOAMD_URL", raising=False)
    monkeypatch.setenv("OPENREYNOLDS_MODEL", "from-the-environment")
    path.write_text(json.dumps({"foamd_url": "https://api.example", "foamd_api_key": "of_live_x", "model": "m1"}))
    queue = cli.sharing_mod.queue_dir()
    queue.mkdir(parents=True, exist_ok=True)
    (queue / "t.json.gz").write_bytes(b"x")
    asked = []

    def revoke_own_key(url, key):
        asked.append((url, key))
        if isinstance(revoke, Exception):
            raise revoke
        return revoke or "revoked"

    monkeypatch.setattr(cli.hosted, "revoke_own_key", revoke_own_key)
    return path, queue, asked


def _logout_said(result):
    return " ".join(result.output.split())


def test_logout_revokes_the_key_then_removes_it_and_the_queue(monkeypatch, tmp_path):
    path, queue, asked = _signed_in_machine(monkeypatch, tmp_path)

    result = CliRunner().invoke(cli.main, ["logout"])

    assert result.exit_code == 0, result.output
    assert asked == [("https://api.example", "of_live_x")]
    assert "Signed out." in _logout_said(result) and "revoked on the service" in _logout_said(result)
    assert "1 queued trace deleted" in _logout_said(result)
    # Only the key goes: nothing the environment set is written into the file.
    assert json.loads(path.read_text()) == {"foamd_url": "https://api.example", "model": "m1"}
    assert not list(queue.iterdir())
    assert "of_live_x" not in result.output


def test_logout_changes_nothing_when_the_service_cannot_revoke(monkeypatch, tmp_path):
    path, queue, _asked = _signed_in_machine(
        monkeypatch, tmp_path, revoke=cli.BackendError("cannot reach", code="unreachable"))
    before = path.read_text()

    result = CliRunner().invoke(cli.main, ["logout"])

    assert result.exit_code == 1
    assert "nothing was changed" in _logout_said(result) and "--here-only" in _logout_said(result)
    assert path.read_text() == before and list(queue.iterdir())


def test_logout_here_only_removes_the_key_without_asking_the_service(monkeypatch, tmp_path):
    path, _queue, asked = _signed_in_machine(monkeypatch, tmp_path)

    result = CliRunner().invoke(cli.main, ["logout", "--here-only"])

    assert result.exit_code == 0, result.output
    assert asked == [] and "stays valid on the service" in _logout_said(result)
    assert "foamd_api_key" not in json.loads(path.read_text())


def test_logout_against_a_service_that_cannot_revoke_says_the_key_still_works(monkeypatch, tmp_path):
    path, _queue, _asked = _signed_in_machine(monkeypatch, tmp_path, revoke="unsupported")

    result = CliRunner().invoke(cli.main, ["logout"])

    assert result.exit_code == 0, result.output
    assert "cannot revoke keys yet" in _logout_said(result) and "stays valid there" in _logout_said(result)
    assert "foamd_api_key" not in json.loads(path.read_text())


def test_logout_with_an_environment_key_too_does_not_claim_to_be_signed_out(monkeypatch, tmp_path):
    path, _queue, asked = _signed_in_machine(monkeypatch, tmp_path)
    monkeypatch.setenv("FOAMD_API_KEY", "of_live_env")

    result = CliRunner().invoke(cli.main, ["logout"])

    assert result.exit_code == 0, result.output
    assert asked == [("https://api.example", "of_live_x")], "the file's key is the one revoked"
    assert "Signed out" not in result.output and "Still signed in through FOAMD_API_KEY" in _logout_said(result)
    assert json.loads(path.read_text()) == {"foamd_url": "https://api.example", "model": "m1"}
    assert "of_live_env" not in path.read_text()


def test_logout_with_an_unreadable_config_changes_nothing_and_says_why(monkeypatch, tmp_path):
    path, queue, asked = _signed_in_machine(monkeypatch, tmp_path)
    path.write_text('{"foamd_api_key": "of_live_x",')

    result = CliRunner().invoke(cli.main, ["logout"])

    assert result.exit_code == 1
    assert "cannot be read" in _logout_said(result) and "nothing to remove" not in result.output
    assert asked == [] and path.read_text() == '{"foamd_api_key": "of_live_x",' and list(queue.iterdir())


def test_logout_prints_a_config_path_with_brackets_as_it_is(monkeypatch, tmp_path):
    folder = tmp_path / "[bold]work"
    folder.mkdir()
    path, _queue, _asked = _signed_in_machine(monkeypatch, folder)

    result = CliRunner().invoke(cli.main, ["logout"])

    assert result.exit_code == 0, result.output
    assert "[bold]work" in _logout_said(result)


def test_logout_with_no_key_saved_says_so_and_names_an_environment_key(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENREYNOLDS_CONFIG", str(tmp_path / "c.json"))
    monkeypatch.setenv("FOAMD_API_KEY", "of_live_env")
    monkeypatch.setattr(cli.hosted, "revoke_own_key", lambda url, key: pytest.fail("nothing to revoke"))

    result = CliRunner().invoke(cli.main, ["logout"])

    assert result.exit_code == 0, result.output
    assert "nothing to remove" in _logout_said(result) and "Still signed in through FOAMD_API_KEY" in _logout_said(result)
    assert not (tmp_path / "c.json").exists()


# -- the secret prompts ------------------------------------------------------------
#
# `config` asks for two secrets with hidden input. Giving those prompts a `default=` is
# a trap, because the default cannot be seen: pressing Enter keeps the old value and the
# command still prints "Saved", so a key the API has already rejected survives every
# attempt to replace it. These two tests pin both halves of the contract.


def _config_answers(*, service_key: str, model_key: str) -> str:
    """Stdin for the whole `config` prompt sequence, in order."""
    return "\n".join(["https://api.example.com", service_key, "anthropic", model_key,
                      "claude-sonnet-5-5"]) + "\n"


def _configured(tmp_path, monkeypatch, stored: dict) -> object:
    import json
    path = tmp_path / "c.json"
    path.write_text(json.dumps(stored), encoding="utf-8")
    monkeypatch.setenv("OPENREYNOLDS_CONFIG", str(path))
    for leaked in ("ANTHROPIC_API_KEY", "FOAMD_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(leaked, raising=False)
    monkeypatch.setattr(cli, "_can_prompt", lambda: True)
    return path


def test_pressing_enter_keeps_the_stored_key_and_says_which_one(tmp_path, monkeypatch):
    import json
    path = _configured(tmp_path, monkeypatch,
                       {"llm_api_key": "sk-ant-api03-keepme-0123456789", "provider": "anthropic",
                        "model": "claude-sonnet-5-5", "foamd_api_key": "of_live_keepme_0123"})

    result = CliRunner().invoke(cli.main, ["config"],
                                input=_config_answers(service_key="", model_key=""))

    assert result.exit_code == 0, result.output
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["llm_api_key"] == "sk-ant-api03-keepme-0123456789"
    assert saved["foamd_api_key"] == "of_live_keepme_0123"
    # The whole point: it has to be visible that Enter kept something, and which.
    assert "sk-ant-api03" in result.output, result.output
    assert "Enter keeps it" in result.output
    # Never the whole secret, in either prompt.
    assert "keepme-0123456789" not in result.output
    assert "of_live_keepme_0123" not in result.output


def test_a_pasted_key_replaces_the_stored_one(tmp_path, monkeypatch):
    import json
    path = _configured(tmp_path, monkeypatch,
                       {"llm_api_key": "sk-ant-api03-rejected-99", "provider": "anthropic",
                        "model": "claude-sonnet-5-5", "foamd_api_key": "of_live_old_0123"})

    result = CliRunner().invoke(
        cli.main, ["config"],
        input=_config_answers(service_key="of_live_new_4567", model_key="sk-ant-usr-fresh-01"))

    assert result.exit_code == 0, result.output
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["llm_api_key"] == "sk-ant-usr-fresh-01", "a typed key must win over the stored one"
    assert saved["foamd_api_key"] == "of_live_new_4567"


# -- the native workspace is not a sandbox -------------------------------------------
#
# `ENVIRONMENT.md` is written for the container: it opens by calling the workspace a
# sandbox and says the network is sealed. Both are false under `--native`, where the
# workspace is the user's own machine, and the difference is not cosmetic. A study on
# 2026-11-22 ran `find / -name nozzle.py` as an unconditional fallback for a file that
# was already in `/work/.toolbox/`, spent twenty-seven minutes walking a laptop's disk
# and was killed by its timeout before answering. In a container that search is free,
# which is exactly why an agent told it is in a container will reach for it.


def _staged_env(monkeypatch, value: str | None) -> str:
    """The ENVIRONMENT.md an OpenFOAM study would be given, for this workspace kind."""
    if value is None:
        monkeypatch.delenv("OPENREYNOLDS_LOCAL", raising=False)
    else:
        monkeypatch.setenv("OPENREYNOLDS_LOCAL", value)
    cli._staged_toolboxes.clear()   # the staging is cached per solver, per process
    staged = cli._toolbox_for(cli.solvers.OPENFOAM)
    return (staged / "ENVIRONMENT.md").read_text(encoding="utf-8")


def test_a_native_workspace_is_told_it_is_not_a_sandbox(monkeypatch):
    text = _staged_env(monkeypatch, "native")

    assert text.startswith("# Read this first: this workspace is not a sandbox"), text[:200]
    # The two corrections have to be present, and the root search has to be named,
    # because naming it is the whole point of the note.
    assert "find /" in text
    assert "/work/.toolbox/" in text
    assert "network is not sealed" in text
    # And the file it corrects must still be there underneath it, not replaced.
    assert "## Python (`python3`)" in text


def test_the_sandbox_note_is_absent_where_it_would_be_wrong(monkeypatch):
    """A hosted or Docker workspace really is a sealed container, so the note would be
    a false statement in the other direction."""
    for value in (None, "docker"):
        text = _staged_env(monkeypatch, value)
        assert "this workspace is not a sandbox" not in text, value
        assert text.lstrip().startswith("# What is on this instance"), (value, text[:120])


def test_the_note_does_not_accumulate_across_stagings(monkeypatch):
    """Staging twice in one process must not prepend it twice: the cache is keyed by
    solver, and a second native study in the same process re-reads the staged copy."""
    first = _staged_env(monkeypatch, "native")
    second = _staged_env(monkeypatch, "native")
    assert first == second
    assert second.count("# Read this first") == 1


# -- the whole-disk search guard -----------------------------------------------------
#
# A note in ENVIRONMENT.md was tried first and does not work, which is why there is a
# guard as well. A session looks for a script before it reads the file that says where
# the script is, so the correction never reaches the command that would have opened it:
# given the original prompt on the branch carrying only the note, a run still wrote
# `cd /work; ls .toolbox; find / -name nozzle.py -not -path "*/proc/*"` with the `ls`
# already successful ahead of it. These pin the guard that replaced it.


def _refuses(cmd: str) -> bool:
    from openreynolds.tools import _root_search_refusal
    return _root_search_refusal(cmd) is not None


def test_a_whole_disk_search_is_refused_on_a_native_workspace(monkeypatch):
    monkeypatch.setenv("OPENREYNOLDS_LOCAL", "native")
    # The command that actually happened, chain and all.
    assert _refuses('cd /work; ls .toolbox; find / -name nozzle.py '
                    '-not -path "*/proc/*" 2>/dev/null | head')
    for cmd in ("find / -name nozzle.py", "sudo find / -name x",
                "grep -r pattern /", "ls -R /"):
        assert _refuses(cmd), cmd


def test_a_search_that_names_a_directory_is_left_alone(monkeypatch):
    """The guard must cost nothing to ordinary work, or it will be worked around."""
    monkeypatch.setenv("OPENREYNOLDS_LOCAL", "native")
    for cmd in ("find /work -name nozzle.py", 'find /work/.toolbox -name "*.py"',
                "grep -r pattern /work/.toolbox", "ls -R /work", "ls /work/.toolbox",
                "python3 /work/.toolbox/nozzle.py --check"):
        assert not _refuses(cmd), cmd


def test_the_guard_is_native_only(monkeypatch):
    """In the image `/` is a small sealed filesystem: the same search is cheap there,
    and refusing it would be a rule for a problem that does not exist."""
    for workspace in ("docker", ""):
        monkeypatch.setenv("OPENREYNOLDS_LOCAL", workspace)
        assert not _refuses("find / -name nozzle.py"), workspace
    monkeypatch.delenv("OPENREYNOLDS_LOCAL", raising=False)
    assert not _refuses("find / -name nozzle.py")


def test_the_refusal_says_where_the_toolbox_is(monkeypatch):
    """A refusal that does not answer the question just gets retried another way."""
    monkeypatch.setenv("OPENREYNOLDS_LOCAL", "native")
    from openreynolds.tools import _root_search_refusal
    said = _root_search_refusal("find / -name nozzle.py")
    assert "ls /work/.toolbox" in said
    assert "README.md" in said


# -- references reach every study ----------------------------------------------------
#
# The toolbox is split by solver, because most of it writes or reads OpenFOAM cases and
# is useless to Felix. Published constants are not like that: Ghia's cavity profiles and
# the drag on a sphere are the same numbers whichever code produced the flow.
#
# Leaving them on the OpenFOAM side had a cost that showed up before the cause did.
# Study 20261122-143650-ce93 solved three spheres on Felix, needed the standard drag
# correlations, found nothing in its toolbox to read, and worked from memory -- saying so
# three times in its own write-up. A Felix study used to receive two files in total.


def _staged_for(solver):
    cli._staged_toolboxes.clear()
    return cli._toolbox_for(solver)


def test_a_felix_study_gets_the_published_references():
    staged = _staged_for(cli.solvers.FELIX)
    refs = staged / "references"
    assert refs.is_dir(), sorted(p.name for p in staged.iterdir())
    assert any(p.suffix in (".json", ".py") for p in refs.iterdir()), sorted(refs.iterdir())


def test_the_felix_references_are_the_same_files_as_the_openfoam_ones():
    """One set of references, not a Felix edition that can drift."""
    felix = {p.name for p in (_staged_for(cli.solvers.FELIX) / "references").iterdir()}
    foam = {p.name for p in (_staged_for(cli.solvers.OPENFOAM) / "references").iterdir()}
    assert felix == foam, (felix ^ foam)


def test_the_solver_split_itself_still_holds():
    """The point of the split is that a Felix study is not handed OpenFOAM machinery.
    Shipping references must not quietly ship the rest."""
    staged = _staged_for(cli.solvers.FELIX)
    top = {p.name for p in staged.iterdir() if p.is_file()}
    assert "render.py" not in top and "case_gen.py" not in top, top
    assert not (staged / "templates").exists()


def test_no_pycache_rides_along():
    refs = _staged_for(cli.solvers.FELIX) / "references"
    assert not (refs / "__pycache__").exists()


def test_single_model_on_the_command_line_wins_over_review(monkeypatch):
    """`--review` is two more models reading the answer; a run asked to use one model
    is not reviewed by them."""
    monkeypatch.setattr(Config, "load", classmethod(lambda cls: full_config()))
    seen = {}
    monkeypatch.setattr(cli, "session", lambda cfg, **kw: seen.update(cfg=cfg) or "ok")

    result = CliRunner().invoke(cli.main, ["-p", "go", "--review", "--single-model"])

    assert result.exit_code == 0, result.output
    assert seen["cfg"].single_model and not seen["cfg"].result_review
    assert not seen["cfg"].mesh_tool and not seen["cfg"].desk
