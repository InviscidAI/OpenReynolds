"""Watch mode: wake on facts, and the situation blurb a fresh thread starts from."""

from __future__ import annotations

import time

import pytest
from rich.console import Console

from openreynolds.backend.base import BackendError, JobStatus
from openreynolds.watch import (
    NOTHING,
    LineReader,
    NullReader,
    _collect_finished,
    _job_report,
    _tail,
    situation,
    watch,
)


from openreynolds.view import ConsoleView

from conftest import ScriptedReader  # noqa: E402

pytestmark = pytest.mark.usefixtures("fast_polling")


def start_job(backend, store, name="solve", cmd="simpleFoam"):
    job_id = backend.job_start(cmd, name=name)
    store.record_job(job_id, cmd=cmd, name=name)
    return job_id


# -- the tail ------------------------------------------------------------------


def test_tail_offsets_from_the_end(backend):
    """job_tail reads forward, so a tail has to be asked for by offset."""
    backend.logs["job-1"] = b"A" * 10_000 + b"THE-END"
    status = JobStatus(job_id="job-1", status="exited", log_size=10_007)

    tail = _tail(backend, status)

    assert tail.endswith("THE-END")
    assert len(tail.encode()) <= 2_000
    assert "A" * 3_000 not in tail


def test_tail_of_a_short_log_is_the_whole_thing(backend):
    backend.logs["job-1"] = b"short\n"
    assert _tail(backend, JobStatus("job-1", "exited", log_size=6)) == "short\n"


def test_tail_survives_an_unreadable_log(backend):
    class Broken:
        def job_tail(self, job_id, offset=0):
            raise BackendError("gone", code="not_found")

    assert _tail(Broken(), JobStatus("job-1", "exited", log_size=10)) == ""


# -- the wake message ----------------------------------------------------------


def test_wake_report_is_facts_only(backend):
    backend.logs["job-1"] = b"End\nFinalising\n"
    status = JobStatus(
        job_id="job-1",
        name="solve",
        status="exited",
        exit_code=0,
        end_reason="completed",
        log_size=14,
    )

    report = _job_report(backend, status)

    assert "name=solve" in report
    assert "exit_code=0" in report
    assert "end_reason=completed" in report
    assert "Finalising" in report
    for suggestion in ("should", "try", "next", "recommend", "consider"):
        assert suggestion not in report.lower()


def test_wake_report_carries_the_kill_on_line(backend):
    status = JobStatus(
        job_id="job-1",
        name="solve",
        status="killed",
        end_reason="kill_on_match",
        killed_by="--> FOAM FATAL ERROR: Maximum number of iterations exceeded",
        log_size=0,
    )
    report = _job_report(backend, status)
    assert "kill_on_match" in report
    assert "Maximum number of iterations exceeded" in report


def _diverging_log(steps: int = 200) -> bytes:
    """A pimpleFoam log whose Ux residual sits at 1e-4 and then climbs over the last
    few steps to a floating point exception -- long enough that the climb is far
    outside the 2 kB the wake shows."""
    lines = []
    for i in range(1, steps + 1):
        u = 1e-4 if i < steps - 4 else 1e-4 * 10 ** (2 * (i - steps + 5))
        co = 0.8 if i < steps - 4 else 0.8 * 3 ** (i - steps + 5)
        lines += [f"Courant Number mean: 0.1 max: {co:g}", f"Time = {i * 0.001:g}", "",
                  f"smoothSolver:  Solving for Ux, Initial residual = {u:g}, "
                  "Final residual = 1e-09, No Iterations 2",
                  "DICPCG:  Solving for p, Initial residual = 0.01, "
                  "Final residual = 1e-07, No Iterations 30",
                  "ExecutionTime = 1.5 s  ClockTime = 2 s", ""]
    lines += ["#0  Foam::error::printStack(Foam::Ostream&) at ??:?",
              "#1  Foam::sigFpe::sigHandler(int) at ??:?",
              "#2  ? in /lib/x86_64-linux-gnu/libc.so.6"] + ["#9  ? at ??:?"] * 30
    return ("\n".join(lines) + "\n").encode()


def test_wake_report_says_how_a_diverged_log_ends(backend):
    """The 2 kB tail shows the stack trace; the line above it carries what the tail
    cannot: the exception's time, the residual's climb and the Courant number's."""
    backend.logs["job-1"] = _diverging_log()
    size = len(backend.logs["job-1"])
    status = JobStatus(job_id="job-1", name="solve", status="exited", exit_code=136,
                       log_size=size)

    report = _job_report(backend, status)

    line = next(ln for ln in report.splitlines() if ln.startswith("how the log ends:"))
    assert "floating point exception at Time = 0.2" in line
    assert "Ux initial residual climbed from 0.0001" in line
    assert "Courant max went from 0.8 to" in line
    for suggestion in ("should", "try", "next", "recommend", "consider", "recover.py"):
        assert suggestion not in line.lower()


def test_wake_report_says_nothing_extra_for_a_log_that_ended_well(backend):
    backend.logs["job-1"] = (b"Time = 1\n\nsmoothSolver:  Solving for Ux, Initial residual "
                             b"= 1e-05, Final residual = 1e-09, No Iterations 2\nEnd\n")
    status = JobStatus(job_id="job-1", status="exited", exit_code=0,
                       log_size=len(backend.logs["job-1"]))
    assert "how the log ends" not in _job_report(backend, status)


def test_wake_report_reads_a_fatal_error_message(backend):
    backend.logs["job-1"] = (b"Time = 0.5\n\n--> FOAM FATAL ERROR: (openfoam-2512)\n"
                             b"    Maximum number of iterations exceeded\n\n"
                             b"    From Foam::thermo\n")
    status = JobStatus(job_id="job-1", status="exited", exit_code=1,
                       log_size=len(backend.logs["job-1"]))
    report = _job_report(backend, status)
    assert ("how the log ends: the log ends in a FOAM FATAL error at Time = 0.5: "
            "Maximum number of iterations exceeded") in report


BANNER = (b"/*---------------------------------------------------------------------------*\\\n"
          b"Build  : _1ab2c3d4-20251215 OPENFOAM=2512 version=2512\n"
          b"Exec   : simpleFoam\n"
          b"trapFpe: Floating point exception trapping enabled (FOAM_SIGFPE).\n"
          b"fileModificationChecking : Monitoring run-time modified files using timeStampMaster\n\n")


def test_the_trapfpe_banner_is_not_an_exception(backend):
    """Every v2512 log opens with this banner; a short healthy log is read from its
    start, so a pattern that matched the banner said every one had crashed."""
    steps = b"".join(
        b"Time = %d\n\nsmoothSolver:  Solving for Ux, Initial residual = 0.001, "
        b"Final residual = 1e-06, No Iterations 2\n\n" % i for i in range(1, 50))
    backend.logs["job-1"] = BANNER + steps + b"End\n\n"
    status = JobStatus(job_id="job-1", status="exited", exit_code=0,
                       log_size=len(backend.logs["job-1"]))
    assert "how the log ends" not in _job_report(backend, status)


def test_a_real_length_stack_trace_still_gets_its_line(backend):
    """Twenty frames of full signatures push the handler and the last `Time =` above
    the 2 kB tail; the line is read from the wider window regardless."""
    frame = (b"#%d  Foam::fvMatrix<Foam::Vector<double> >::solveSegregated(Foam::dictionary"
             b" const&) in /usr/lib/openfoam/openfoam2512/platforms/linux64GccDPInt32Opt/lib/"
             b"libfiniteVolume.so\n")
    trace = (b"#0  Foam::error::printStack(Foam::Ostream&) in /usr/lib/openfoam/openfoam2512/"
             b"platforms/linux64GccDPInt32Opt/lib/libOpenFOAM.so\n#1  Foam::sigFpe::sigHandler"
             b"(int) in /usr/lib/openfoam/openfoam2512/platforms/linux64GccDPInt32Opt/lib/"
             b"libOpenFOAM.so\n" + b"".join(frame % i for i in range(2, 22))
             + b"Floating point exception (core dumped)\n")
    backend.logs["job-1"] = BANNER + _diverging_log()[:-200] + trace
    size = len(backend.logs["job-1"])
    status = JobStatus(job_id="job-1", status="exited", exit_code=136, log_size=size)
    assert b"Time = " not in backend.logs["job-1"][-2000:]
    report = _job_report(backend, status)
    assert "how the log ends: the log ends in a floating point exception" in report


def test_a_parallel_fatal_error_drops_the_rank_prefix(backend):
    backend.logs["job-1"] = (b"Time = 13\n[5] \n[5] \n[5] --> FOAM FATAL ERROR: (openfoam-2512)\n"
                             b"[5] The device containing \"/work/case/processor5/13\" has no room\n"
                             b"[5] \n[5]     From Foam::mkDir\n")
    status = JobStatus(job_id="job-1", status="exited", exit_code=1,
                       log_size=len(backend.logs["job-1"]))
    report = _job_report(backend, status)
    assert "FOAM FATAL error at Time = 13: The device containing" in report


def test_expired_sandbox_is_reported_as_such(backend, store, view):
    """The volume survives this, so it is a fact the model needs, not a plain exit."""
    job_id = start_job(backend, store)
    backend.jobs[job_id] = JobStatus(
        job_id=job_id, name="solve", status="killed", end_reason="sandbox_expired", log_size=0
    )
    report = _collect_finished(backend, store, view)
    assert "sandbox_expired" in report


def test_a_job_the_service_stopped_on_purpose_keeps_why(backend, store, view):
    """The web app says "stopped: usage limit" from this, not "ended unexpectedly"."""
    job_id = start_job(backend, store)
    backend.jobs[job_id] = JobStatus(
        job_id=job_id, name="solve", status="killed", end_reason="sandbox_expired", log_size=0,
        killed_by="machine_stopped: study_paused. The study this job was for reached its "
                  "usage ceiling and nobody raised it, so this service stopped ...")
    report = _collect_finished(backend, store, view)
    assert "usage ceiling" in report, "the model reads the reason"
    assert store.session.jobs[job_id].stopped_for == "study_paused"


# -- the poll loop -------------------------------------------------------------


def test_idle_when_nothing_is_running(backend, store, view):
    assert watch(backend, store, view, NullReader()).kind == "idle"


def test_typed_input_interrupts_immediately(backend, store, view):
    start_job(backend, store)
    wake = watch(backend, store, view, ScriptedReader(["stop what you are doing"]))
    assert wake.kind == "user"
    assert wake.text == "stop what you are doing"


def test_blank_input_does_not_count_as_an_interruption(backend, store, view):
    job_id = start_job(backend, store)
    backend.jobs[job_id] = JobStatus(job_id=job_id, name="solve", status="exited", exit_code=0)
    wake = watch(backend, store, view, ScriptedReader(["   "]))
    assert wake.kind == "job"


def test_eof_ends_the_session(backend, store, view):
    start_job(backend, store)
    wake = watch(backend, store, view, ScriptedReader([None]))
    assert wake.kind == "eof"


def test_a_finished_job_wakes_with_its_outcome(backend, store, view):
    job_id = start_job(backend, store)
    backend.logs[job_id] = b"time step continuity errors\nEnd\n"
    backend.jobs[job_id] = JobStatus(
        job_id=job_id,
        name="solve",
        status="exited",
        exit_code=0,
        end_reason="completed",
        log_size=len(backend.logs[job_id]),
    )

    wake = watch(backend, store, view, NullReader())

    assert wake.kind == "job"
    assert "exit_code=0" in wake.text
    assert "End" in wake.text
    assert store.session.jobs[job_id].status == "exited"


def test_a_job_that_finishes_while_the_harness_watches_is_announced_as_job_state(
    backend, store, view
):
    """`view.jobs` was called from exactly one place -- `tools._announce_jobs`, i.e.
    only when the MODEL asked about a job -- so a job that ended during the harness's
    own watch loop produced `info("job solve -> exited")` and nothing else. A
    stream-json run of a 40 s job with `--max-wait 3` carried one `jobs` object, at
    t=2.9 s and `running`; at t=45.5 s the job ended and the stream said only
    `{"type":"info","message":"job solve -> exited"}`. The exit code and the end
    reason never reached it in structured form at all, so an agent that correctly
    treats `info` as free-form prose never learns that its four-hour solve finished,
    or whether it worked. The README promises "every job and its state, whenever any
    of it changes"."""
    job_id = start_job(backend, store)
    backend.logs[job_id] = b"End\n"
    backend.jobs[job_id] = JobStatus(
        job_id=job_id, name="solve", status="exited", exit_code=1,
        end_reason="completed", log_size=4,
    )

    _collect_finished(backend, store, view)

    assert view.job_reports, "the one state change an agent is waiting for"
    announced = [record for batch in view.job_reports for record in batch]
    ended = [r for r in announced if r.job_id == job_id]
    assert ended and ended[-1].status == "exited"
    assert ended[-1].exit_code == 1, "and with the exit code, which prose never carried"
    assert ended[-1].end_reason == "completed"


def test_an_unreadable_job_is_reported_rather_than_polled_forever(backend, store, view):
    job_id = start_job(backend, store)

    def broken(_job_id):
        raise BackendError("instance is deleted", code="conflict", status=409)

    backend.job_status = broken
    wake = watch(backend, store, view, NullReader())

    assert wake.kind == "job"
    assert "could not be read" in wake.text
    assert store.session.jobs[job_id].status == "unknown"


# -- the situation blurb -------------------------------------------------------


def test_blurb_states_the_facts_a_fresh_thread_needs(store):
    store.session.instance_id = "inst-42"
    assert "study" in situation(store)
    assert "inst-42" in situation(store)
    assert "No jobs have been started" in situation(store)


def test_blurb_separates_running_from_finished(backend, store):
    running = start_job(backend, store, name="solve")
    done = start_job(backend, store, name="mesh", cmd="snappyHexMesh")
    backend.jobs[done] = JobStatus(
        job_id=done, name="mesh", status="exited", exit_code=0, end_reason="completed"
    )

    blurb = situation(store, backend)

    assert "Jobs still running:" in blurb
    assert f"{running} (solve): simpleFoam" in blurb
    assert "Jobs that have finished:" in blurb
    assert "completed, exit_code=0" in blurb
    assert store.session.jobs[done].status == "exited"


def test_blurb_offers_no_next_step(backend, store):
    start_job(backend, store)
    blurb = situation(store, backend).lower()
    for suggestion in ("should", "you could", "recommend", "next step", "suggest"):
        assert suggestion not in blurb


def test_the_blurb_refreshes_a_job_whose_status_could_not_be_read(backend, store):
    """A resume after an outage starts from "unknown", and the blurb used to report
    that word to the model instead of the real end reason."""
    job_id = start_job(backend, store)
    store.update_job(job_id, status="unknown")
    backend.jobs[job_id] = JobStatus(
        job_id=job_id, name="solve", status="killed", end_reason="sandbox_expired"
    )

    blurb = situation(store, backend)

    assert "sandbox_expired" in blurb
    assert "unknown" not in blurb
    assert store.session.jobs[job_id].end_reason == "sandbox_expired"


def test_watch_gives_up_at_a_deadline_without_killing_anything(backend, store, view):
    """The bound ends the waiting, never the job -- it lives on the instance."""
    import time as _time

    start_job(backend, store)
    wake = watch(backend, store, view, NullReader(), deadline=_time.monotonic() - 1)

    assert wake.kind == "timeout"
    assert store.live_jobs(), "the job was left alone"


# -- a long solve is not a silent one ------------------------------------------


def test_watch_narrates_progress_facts_on_an_interval(backend, store, view):
    job_id = start_job(backend, store)
    backend.logs[job_id] = b"Time = 41\nTime = 42\n"
    backend.jobs[job_id] = JobStatus(
        job_id=job_id, name="solve", status="running",
        log_size=len(backend.logs[job_id]),
    )

    wake = watch(backend, store, view, NullReader(), narrate_every_s=0.001)

    assert wake.kind == "narrate"
    assert "solve" in wake.text
    assert "Time = 42" in wake.text
    assert "nothing has ended" in wake.text
    assert store.session.jobs[job_id].status == "running", "narrating ended nothing"


def test_a_narration_offers_no_next_step(backend, store, view):
    job_id = start_job(backend, store)
    backend.logs[job_id] = b"Time = 7\n"
    backend.jobs[job_id] = JobStatus(
        job_id=job_id, name="solve", status="running", log_size=9
    )

    wake = watch(backend, store, view, NullReader(), narrate_every_s=0.001)

    lowered = wake.text.lower()
    for suggestion in ("you should", "try ", "recommend", "next step", "consider"):
        assert suggestion not in lowered


def test_progress_facts_reach_the_stage_line_every_poll(backend, store, view):
    import time as _time

    job_id = start_job(backend, store)
    backend.logs[job_id] = b"Time = 7\n"
    backend.jobs[job_id] = JobStatus(
        job_id=job_id, name="solve", status="running", log_size=9
    )

    watch(backend, store, view, NullReader(), deadline=_time.monotonic() + 0.2)

    shown = " ".join(view.stages)
    assert "solve" in shown
    assert "Time = 7" in shown


def test_the_watch_deadline_is_not_replaced_by_the_poll_pause(backend, store, view):
    """--max-wait 60 used to become a thirty-second wait: the poll pause reused the
    deadline variable and clobbered the caller's bound."""
    import time as _time

    start_job(backend, store)
    began = _time.monotonic()
    wake = watch(backend, store, view, NullReader(), deadline=began + 0.35)

    assert wake.kind == "timeout"
    assert _time.monotonic() - began >= 0.3, "it waited to the caller's bound"


# -- one message, however many lines it has ------------------------------------


class FakeStdin:
    """Hands lines to the reader thread the way a terminal or a paste would."""

    def __init__(self, script):
        self._script = list(script)

    def readline(self):
        if not self._script:
            time.sleep(0.05)
            return ""
        delay, line = self._script.pop(0)
        if delay:
            time.sleep(delay)
        return line


def reader_over(monkeypatch, script):
    monkeypatch.setattr("openreynolds.watch.sys.stdin", FakeStdin(script))
    return LineReader()


def test_a_pasted_paragraph_is_one_message(monkeypatch):
    """A live run split four messages into six turns this way: the agent answered the
    first sentence while the rest of the paragraph landed on it as interruptions, and
    the user's actual question went unanswered."""
    reader = reader_over(
        monkeypatch,
        [
            (0, "Whoa - hang on, that is not what I asked for.\n"),
            (0, "\n"),
            (0, "Let's keep it simple: say 5 m/s, sharp mitre.\n"),
        ],
    )

    message = reader.get(timeout=5)

    assert message is not None
    assert "Whoa - hang on" in message
    assert "5 m/s" in message, "the second paragraph is part of the same message"
    assert message.count("\n") == 2, "and the blank line between them is kept"


def test_messages_typed_apart_stay_apart(monkeypatch):
    reader = reader_over(
        monkeypatch,
        [(0, "how many cells?\n"), (0.6, "actually, never mind\n")],
    )

    assert reader.get(timeout=5) == "how many cells?"
    assert reader.get(timeout=5) == "actually, never mind"


def test_end_of_input_is_still_end_of_input(monkeypatch):
    reader = reader_over(monkeypatch, [(0, "one last thing\n")])

    assert reader.get(timeout=5) == "one last thing"
    assert reader.get(timeout=5) is None


def test_an_end_of_input_arriving_mid_paste_is_kept_for_the_next_read(monkeypatch):
    """EOF ends the session, not the message that happened to be in flight."""
    reader = reader_over(monkeypatch, [(0, "first line\n"), (0, "second line\n")])

    assert reader.get(timeout=5) == "first line\nsecond line"
    assert reader.get(timeout=5) is None


def test_polling_coalesces_the_same_way(monkeypatch):
    """Between tool calls the reader is polled, not waited on -- a paste must not be
    half-delivered there either."""
    reader = reader_over(monkeypatch, [(0, "stop the fine one\n"), (0, "coarse is enough\n")])
    time.sleep(0.3)

    assert reader.poll() == "stop the fine one\ncoarse is enough"
    assert reader.poll() in (NOTHING, None)


# -- waiting on a job is still waiting on the user ------------------------------


def test_watch_mode_shows_a_prompt(backend, store, view, fast_polling):
    """Waiting on a job is still waiting on the user - they can speak at any moment
    and be heard. Without a prompt the screen looks locked, and a twenty-minute solve
    reads as a session that has stopped responding."""
    store.record_job("job-1", cmd="simpleFoam", name="solve")
    backend.jobs["job-1"] = JobStatus(job_id="job-1", status="running", name="solve")

    watch(backend, store, view, ScriptedReader(["how is it going?"]))

    assert view.prompts == 1, "the user was shown it is their turn"


def test_a_run_nobody_is_watching_is_not_invited_to_type(backend, store, view, fast_polling):
    """A prompt in a one-shot run is a lie: there is nobody there and no way in."""
    store.record_job("job-1", cmd="simpleFoam", name="solve")
    backend.jobs["job-1"] = JobStatus(
        job_id="job-1", status="exited", name="solve", end_reason="completed"
    )

    watch(backend, store, view, NullReader())

    assert view.prompts == 0


def test_the_watch_line_is_not_repeated_for_the_same_jobs(console):
    """Watch mode is re-entered after every local command, and repeating the line
    each time is how a screen fills up with nothing."""
    plain = ConsoleView(console)
    plain.watching(["solve"])
    plain.watching(["solve"])
    plain.watching(["solve", "mesh"])

    assert plain._watching == ["solve", "mesh"]
