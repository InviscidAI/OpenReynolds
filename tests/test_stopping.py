"""Stopping work, and confirming it stopped.

The service marks a job killed whether or not the signal reached anything, and a solver
launched through mpirun puts its ranks outside the job's process group. Both were true
at once in a live run: the wrapper died, the record said killed, and eight cores kept
going. Everything here exists because of that.
"""

from __future__ import annotations

import os

import pytest

from shellprobe import Machine, Process
from openreynolds.backend.base import BackendError, ExecResult, JobStatus
from openreynolds.stopping import (
    SOLVERS,
    StopReport,
    own_solvers,
    running_solvers,
    settle_after_shutdown,
    stop_everything,
)


@pytest.fixture(autouse=True)
def no_settling(monkeypatch):
    monkeypatch.setattr("openreynolds.stopping.SETTLE_S", 0.0)


def with_jobs(backend, store, *names):
    for name in names:
        job_id = backend.job_start(f"run {name}", name=name)
        store.record_job(job_id, cmd=f"run {name}", name=name)
    return store


def processes(backend, *names):
    """Make `ps -eo comm=` report these."""
    backend.exec_result = ExecResult(0, "\n".join(("bash", *names, "ps")), False, None)


# -- seeing what is actually running -------------------------------------------


def test_solvers_are_read_from_ps_not_a_pattern_search(backend):
    """`pgrep -f simpleFoam` also matches the shell doing the searching, which is how
    a killed solve looked alive."""
    processes(backend, "simpleFoam", "mpirun")
    assert running_solvers(backend) == ["simpleFoam", "mpirun"]


def test_unrelated_processes_are_not_reported(backend):
    processes(backend, "sshd", "python3", "grep")
    assert running_solvers(backend) == []


def test_an_unreachable_instance_reports_nothing_rather_than_raising(backend):
    def refuse(cmd, cwd=None, timeout_s=120):
        raise BackendError("gone", code="not_found")

    backend.exec = refuse
    assert running_solvers(backend) == []


# -- stopping ------------------------------------------------------------------


def test_it_stops_every_job_and_records_them_stopped(backend, store):
    with_jobs(backend, store, "solve", "mesh")
    processes(backend)

    report = stop_everything(backend, store)

    assert sorted(report.killed) == ["mesh", "solve"]
    assert report.clean
    assert store.live_jobs() == []
    assert all(j.end_reason == "killed_by_client" for j in store.session.jobs.values())


def test_a_job_that_had_already_crashed_keeps_its_ending_rather_than_reading_stopped(
    backend, store
):
    """The service answers a kill on an ended job with the job's real ending; writing
    `killed_by_client` over it showed a crash as a stop, and the report said it was
    stopped."""
    with_jobs(backend, store, "solve")
    processes(backend)
    (job_id,) = store.session.jobs
    backend.jobs[job_id] = JobStatus(job_id=job_id, status="exited", name="solve",
                                     exit_code=1, end_reason="failed")
    backend.job_kill = lambda jid, signal="TERM": backend.jobs[jid]

    report = stop_everything(backend, store)

    record = store.session.jobs[job_id]
    assert (record.status, record.end_reason) == ("exited", "failed")
    assert report.killed == []
    assert "solve had already ended (failed)" in report.lines()


def test_a_job_the_service_had_stopped_at_a_limit_keeps_why_when_the_study_ends(backend, store):
    """The person comes back and ends the study before the watch read the job's end:
    the kill answers with the service's stop, and the record keeps its reason."""
    with_jobs(backend, store, "render")
    processes(backend)
    (job_id,) = store.session.jobs
    backend.jobs[job_id] = JobStatus(
        job_id=job_id, status="killed", name="render", end_reason="sandbox_expired",
        killed_by="machine_stopped: study_paused. The study this job was for reached ...")
    backend.job_kill = lambda jid, signal="TERM": backend.jobs[jid]

    stop_everything(backend, store)

    record = store.session.jobs[job_id]
    assert (record.end_reason, record.stopped_for) == ("sandbox_expired", "study_paused")


def test_a_job_that_had_already_ended_is_not_sent_the_escalated_kill(backend, store):
    """Survivors bring a KILL to the jobs this stop signalled; sending it to one that
    had already crashed reported the crash as a stop that ignored its first signal."""
    with_jobs(backend, store, "solve")
    processes(backend, "simpleFoam")
    (job_id,) = store.session.jobs
    backend.jobs[job_id] = JobStatus(job_id=job_id, status="exited", name="solve",
                                     exit_code=1, end_reason="failed")
    sent = []
    backend.job_kill = lambda jid, signal="TERM": sent.append(signal) or backend.jobs[jid]

    report = stop_everything(backend, store)

    assert sent == ["TERM"]
    assert report.escalated == []


@pytest.mark.parametrize("answer", [
    {"status": "running", "end_reason": None},
    {"status": "exited", "end_reason": None},
])
def test_a_kill_answer_that_names_no_ending_is_recorded_as_the_stop_it_was(
    backend, store, answer
):
    """Still running a moment after TERM, or an answer with no end_reason: the kill was
    sent, so the record says stopped rather than running or a half-written ending."""
    with_jobs(backend, store, "solve")
    processes(backend)
    (job_id,) = store.session.jobs
    backend.job_kill = lambda jid, signal="TERM": JobStatus(job_id=jid, name="solve", **answer)

    report = stop_everything(backend, store)

    record = store.session.jobs[job_id]
    assert (record.status, record.end_reason) == ("killed", "killed_by_client")
    assert report.killed == ["solve"]
    assert store.live_jobs() == []


def test_nothing_running_is_not_a_failure(backend, store):
    processes(backend)
    report = stop_everything(backend, store)
    assert report.clean
    assert "nothing was running" in report.lines()


def test_a_survivor_is_reported_rather_than_assumed_dead(backend, store):
    """The whole point: the job says killed and the solver is still burning cores."""
    with_jobs(backend, store, "sweep")
    processes(backend, "simpleFoam", "mpirun")

    report = stop_everything(backend, store)

    assert report.killed == ["sweep"]
    assert not report.clean
    assert sorted(report.survivors) == ["mpirun", "simpleFoam"]
    joined = " ".join(report.lines())
    assert "still running after every job was signalled" in joined
    assert "how compute leaks" in joined


def test_force_kills_what_outlived_its_job(backend, store):
    with_jobs(backend, store, "sweep")
    commands: list[str] = []
    state = {"alive": True}

    def exec_(cmd, cwd=None, timeout_s=120, *, background=False):
        commands.append(cmd)
        if cmd.startswith("pkill"):
            state["alive"] = False
            return ExecResult(0, "", False, None)
        listing = ["bash"] + (["simpleFoam"] if state["alive"] else []) + ["ps"]
        return ExecResult(0, "\n".join(listing), False, None)

    backend.exec = exec_

    report = stop_everything(backend, store, force=True)

    assert any(c.startswith("pkill -9") and "-x simpleFoam" in c for c in commands)
    assert report.survivors == []
    assert report.clean


def test_without_force_nothing_is_pkilled(backend, store):
    with_jobs(backend, store, "sweep")
    commands: list[str] = []

    def exec_(cmd, cwd=None, timeout_s=120, *, background=False):
        commands.append(cmd)
        return ExecResult(0, "bash\nsimpleFoam\nps", False, None)

    backend.exec = exec_
    stop_everything(backend, store, force=False)

    assert not any(c.startswith("pkill") for c in commands)


def test_a_kill_that_fails_is_named_not_swallowed(backend, store):
    with_jobs(backend, store, "solve")
    processes(backend)

    def refuse(job_id, signal="TERM"):
        raise BackendError("job not found", code="not_found", status=404)

    backend.job_kill = refuse
    report = stop_everything(backend, store)

    assert report.failed and report.failed[0][0] == "solve"
    assert not report.clean
    assert any("could not stop solve" in line for line in report.lines())


def test_survivors_trigger_an_escalated_signal(backend, store):
    with_jobs(backend, store, "sweep")
    signals: list[str] = []
    original = backend.job_kill

    def record(job_id, signal="TERM"):
        signals.append(signal)
        return original(job_id)

    backend.job_kill = record
    processes(backend, "simpleFoam")

    stop_everything(backend, store)

    assert signals[0] == "TERM"
    assert "KILL" in signals, "a solver that ignored TERM gets one it cannot ignore"


# -- the report ----------------------------------------------------------------


def test_a_clean_report_says_the_instance_is_idle():
    report = StopReport(killed=["solve"])
    assert report.clean
    assert "the instance is idle" in report.lines()


def test_an_escalation_is_visible_in_the_report():
    report = StopReport(escalated=["sweep"])
    assert "ignored the first signal" in " ".join(report.lines())


# -- the force path itself ------------------------------------------------------


def busy(backend, *names):
    """The instance reports these solvers as running."""
    backend.exec_result = ExecResult(0, "\n".join(names) + "\n", False, None)


def test_force_kills_each_leftover_with_its_own_pkill(backend, store):
    """pkill takes exactly one pattern. A second `-x name` makes it exit 2 having
    killed nothing, which is how a stop that stops nothing reports success."""
    busy(backend, "mpirun", "simpleFoam")
    store.record_job("job-1", cmd="mpirun simpleFoam", name="solve")
    backend.jobs["job-1"] = JobStatus(job_id="job-1", status="running", name="solve")

    stop_everything(backend, store, force=True)

    pkills = [cmd for cmd in backend.execs if cmd.startswith("pkill")]
    assert set(pkills) == {"pkill -9 -x mpirun", "pkill -9 -x simpleFoam"}
    for command in pkills:
        assert command.count("-x") == 1, f"more than one pattern in {command!r}"


def test_a_name_is_only_killed_once_however_many_copies_are_running(backend, store):
    busy(backend, "simpleFoam", "simpleFoam", "simpleFoam")
    store.record_job("job-1", cmd="simpleFoam", name="solve")
    backend.jobs["job-1"] = JobStatus(job_id="job-1", status="running", name="solve")

    stop_everything(backend, store, force=True)

    assert set(c for c in backend.execs if c.startswith("pkill")) == {"pkill -9 -x simpleFoam"}


def test_pkill_finding_nothing_is_not_a_failure(backend, store):
    """Exit 1 means it was already gone, which is the outcome that was wanted."""
    busy(backend, "simpleFoam")
    backend.exec_results["pkill -9 -x simpleFoam"] = ExecResult(1, "", False, None)
    store.record_job("job-1", cmd="simpleFoam", name="solve")
    backend.jobs["job-1"] = JobStatus(job_id="job-1", status="running", name="solve")

    report = stop_everything(backend, store, force=True)

    assert not report.failed


def test_a_pkill_that_errors_is_reported_rather_than_swallowed(backend, store):
    busy(backend, "simpleFoam")
    backend.exec_results["pkill -9 -x simpleFoam"] = ExecResult(
        2, "pkill: only one pattern can be provided\n", False, None
    )
    store.record_job("job-1", cmd="simpleFoam", name="solve")
    backend.jobs["job-1"] = JobStatus(job_id="job-1", status="running", name="solve")

    report = stop_everything(backend, store, force=True)

    assert not report.clean
    assert any("only one pattern" in why for _name, why in report.failed)
    assert any("could not stop simpleFoam" in line for line in report.lines())


def test_without_force_nothing_is_pkilled(backend, store):
    busy(backend, "simpleFoam")
    store.record_job("job-1", cmd="simpleFoam", name="solve")
    backend.jobs["job-1"] = JobStatus(job_id="job-1", status="running", name="solve")

    stop_everything(backend, store, force=False)

    assert not [c for c in backend.execs if c.startswith("pkill")]


def quietening(backend, *names, after=1):
    """Report these solvers as running, then report the instance quiet."""
    calls = {"n": 0}

    def looking(cmd, cwd=None, timeout_s=120):
        backend.execs.append(cmd)
        if not cmd.startswith("ps "):
            return ExecResult(0, "", False, None)
        calls["n"] += 1
        running = "\n".join(names) if calls["n"] <= after else ""
        return ExecResult(0, running, False, None)

    backend.exec = looking


def test_stopping_stops_looking_once_the_instance_is_quiet(backend, store):
    quietening(backend, "simpleFoam", after=1)
    store.record_job("job-1", cmd="simpleFoam", name="solve")
    backend.jobs["job-1"] = JobStatus(job_id="job-1", status="running", name="solve")

    report = stop_everything(backend, store, force=True)

    assert report.clean
    assert report.passes == 0, "it did not keep hammering a quiet instance"
    assert len([c for c in backend.execs if c.startswith("pkill")]) == 1


def test_a_ladder_that_starts_the_next_solve_is_still_stopped(backend, store):
    """Killing the solver a driver script is running just frees it to start the next
    one, so a single look three seconds later finds a brand new simpleFoam and calls
    it a failure while everything did in fact die."""
    quietening(backend, "simpleFoam", after=3)
    store.record_job("job-1", cmd="./ladder.sh", name="ladder")
    backend.jobs["job-1"] = JobStatus(job_id="job-1", status="running", name="ladder")

    report = stop_everything(backend, store, force=True)

    assert report.clean, "it kept going until the instance was actually quiet"
    assert report.passes >= 1
    assert any("passes" in line for line in report.lines())


def test_something_that_never_dies_is_reported_rather_than_looped_on_forever(backend, store):
    quietening(backend, "simpleFoam", after=999)
    store.record_job("job-1", cmd="simpleFoam", name="solve")
    backend.jobs["job-1"] = JobStatus(job_id="job-1", status="running", name="solve")

    report = stop_everything(backend, store, force=True)

    assert not report.clean
    assert "simpleFoam" in " ".join(report.lines())


# -- staying inside this study's own work --------------------------------------
#
# The account is capped at one instance and `acquire()` joins the one already there,
# so "what is running on this instance" and "what this study started" are different
# questions. Everything below is the difference between them. A live run lost a
# 22-minute solve to a second terminal's ordinary `/exit`.


def own(backend, *pairs, home="/work/study-test"):
    """Make the /proc probe report these `(pid, name)` as working under `home`."""
    body = "\n".join(f"{pid} {name}" for pid, name in pairs)
    backend.exec_result = ExecResult(0, body, False, None)
    return home


def test_a_scoped_sweep_asks_where_a_process_is_working_not_just_what_it_is(backend, store):
    home = own(backend, ("101", "simpleFoam"))
    stop_everything(backend, store, home=home)
    probe = [c for c in backend.execs if "/proc" in c]
    assert probe, "it looked at ps instead of at working directories"
    assert "/work/study-test" in probe[0]
    assert not any(c.startswith("ps ") for c in backend.execs)


def test_a_scoped_sweep_kills_by_pid_never_by_name(backend, store):
    home = own(backend, ("101", "simpleFoam"), ("102", "mpirun"))
    store.record_job("job-1", cmd="simpleFoam", name="solve")
    backend.jobs["job-1"] = JobStatus(job_id="job-1", status="running", name="solve")

    stop_everything(backend, store, home=home)

    assert not any(c.startswith("pkill") for c in backend.execs), (
        "pkill -9 -x <name> reaches every copy on the instance, including other studies'"
    )
    kills = [c for c in backend.execs if c.startswith("kill -9")]
    assert kills and "101" in kills[0] and "102" in kills[0]


def test_a_scoped_sweep_needs_no_force_flag(backend, store):
    """Scoped, the kill cannot reach past this study, so it is safe by construction.
    `--force` stayed a flag only for the unscoped instance-wide sweep."""
    home = own(backend, ("101", "simpleFoam"))
    stop_everything(backend, store, home=home)
    assert any(c.startswith("kill -9") for c in backend.execs)


def test_another_session_solving_in_its_own_directory_is_not_touched(backend, store):
    """The whole finding, in one test: the probe is anchored on this study's home, so a
    solver working under a different one is never returned and never killed."""

    def only_ours(cmd, cwd=None, timeout_s=120):
        backend.execs.append(cmd)
        if "/proc" in cmd:
            # The real probe filters by cwd; nothing of ours is running.
            return ExecResult(0, "", False, None)
        return ExecResult(0, "ok", False, None)

    backend.exec = only_ours
    report = stop_everything(backend, store, home="/work/study-test")

    assert report.clean
    assert report.survivors == []
    assert not any(c.startswith(("pkill", "kill -9")) for c in backend.execs)


def test_a_session_with_no_jobs_of_its_own_still_swept_the_whole_instance(backend, store):
    """`survivors` was computed whether or not this study had killed anything, so a
    session that started zero jobs -- a question answered without solving, or a run that
    failed early -- still enumerated the instance and pkilled by name on the way out."""
    processes(backend, "pimpleFoam")
    assert store.live_jobs() == []

    unscoped = stop_everything(backend, store, force=True)
    assert any(c.startswith("pkill") for c in backend.execs), "the old, instance-wide path"
    assert unscoped.survivors  # somebody else's solver, reported as this study's leftover

    backend.execs.clear()
    own(backend)  # the /proc probe finds nothing of ours
    scoped = stop_everything(backend, store, force=True, home="/work/study-test")
    assert scoped.clean
    assert not any(c.startswith(("pkill", "kill -9")) for c in backend.execs)


def test_a_study_that_predates_homes_is_treated_as_unscoped(backend, store):
    """Studies resumed from before homes existed keep the volume root, where "under my
    home" is true of every study at once and so distinguishes nothing."""
    processes(backend, "simpleFoam")
    stop_everything(backend, store, force=True, home="/work")
    assert any(c.startswith("ps ") for c in backend.execs)
    assert not any("/proc" in c for c in backend.execs)


# -- the probe against a container shaped the way a real one is ----------------


VOLUME = "/__modal/volumes/vo-QLeP1IjwPg9DkyX8ENl2HW"
"""What `/work` actually is inside a Modal Sandbox: a symlink to the Volume's mount.
The path is from the production transcript that prints one case both ways --
`/__modal/volumes/vo-QLeP1IjwPg9DkyX8ENl2HW/onera_hisa` from getcwd (physical, which
is what `/proc/<pid>/cwd` answers) and `/work/onera_hisa` from `$PWD` (logical, which
is all a shell `cd` updates)."""


def sandbox(backend, *processes_, home="/work/study-test"):
    """Make `backend.exec` RUN the probe against a Sandbox-shaped container.

    Every other test here answers the probe with a canned string, which is how a probe
    whose `case` patterns matched nothing in production passed every test it had.
    """
    machine = Machine(
        links={"/work": VOLUME},
        processes=[Process(pid, comm, cwd) for pid, comm, cwd in processes_],
    )

    def run(cmd, cwd=None, timeout_s=120, *, background=False):
        backend.execs.append(cmd)
        if "/proc" in cmd:
            return ExecResult(0, machine.run(cmd), False, None)
        return ExecResult(0, "", False, None)

    backend.exec = run
    return home


def test_a_solver_is_found_through_the_symlink_that_work_actually_is(backend, store):
    """`own_solvers` matched `readlink /proc/<pid>/cwd` against the literal
    `/work/<study>`, and inside a Sandbox nothing is ever spelled that way -- foamd's
    own quota check measured `du -sm /work` at 1 MB against `du -sLm /work` at
    28633 MB on the same live Sandbox, and its jail check resolves the root with
    `realpath -m` rather than comparing the string. So this answered [] every time it
    ran in production."""
    home = sandbox(backend, ("101", "simpleFoam", f"{VOLUME}/study-test/case"))

    assert own_solvers(backend, home) == [("101", "simpleFoam")]


def test_an_escaped_mpirun_rank_is_killed_rather_than_reported_as_an_idle_instance(
    backend, store
):
    """The one leak this module exists to catch. With the probe blind, a scoped
    `stop_everything` reported "nothing was running / the instance is idle" while
    eight cores kept going -- which is the failure that was first noticed on a bill."""
    home = sandbox(backend, ("102", "mpirun", f"{VOLUME}/study-test/case"))

    report = stop_everything(backend, store, home=home)

    assert report.survivors == ["mpirun"], "it saw what outlived the job's group"
    assert not report.clean, "so it does not claim the instance is idle"
    kills = [c for c in backend.execs if c.startswith("kill -9")]
    assert kills and "102" in kills[0], "and it killed it, by pid"


def test_another_studys_solver_under_the_same_volume_is_still_out_of_reach(backend, store):
    """Resolving the root must not widen the sweep: every study on the instance lives
    under the same physical prefix, and a kill that reached them was the 22-minute
    solve this scoping was written to protect."""
    home = sandbox(backend, ("103", "simpleFoam", f"{VOLUME}/other-study/case"))

    report = stop_everything(backend, store, home=home)

    assert report.clean
    assert report.survivors == []
    assert not any(c.startswith(("pkill", "kill -9")) for c in backend.execs)


# The local backend signals a process group (`os.killpg`) and runs jobs under `bash -lc`,
# both POSIX only; the tests that start a real local job say so rather than failing Windows.
posix_only = pytest.mark.skipif(
    os.name != "posix", reason="the local backend runs jobs in a POSIX process group")


@pytest.mark.parametrize("script, ending", [
    ("exit 0", ("exited", "completed")),
    ("exit 1", ("exited", "failed")),
    ("exit 137", ("exited", "killed_externally")),
    ("kill -KILL $$", ("exited", "killed_externally")),
    ("kill -SEGV $$", ("exited", "failed")),
])
@posix_only
def test_a_local_job_ends_in_the_services_words(tmp_path, script, ending):
    """A signal death nobody asked for (an OOM kill, a segfault, reported by the
    `bash -lc` wrapper as 137) used to read as `killed_by_client` or `completed`, and a
    solver's own error as `completed`."""
    from openreynolds.backend.local import LocalBackend

    local = LocalBackend(root=tmp_path)
    job_id = local.job_start(script, name="solve")
    local._job(job_id).process.wait(timeout=30)
    status = local.job_status(job_id)
    assert (status.status, status.end_reason) == ending


@posix_only
def test_a_local_job_stopped_through_job_kill_reads_as_stopped(tmp_path):
    from openreynolds.backend.local import LocalBackend

    local = LocalBackend(root=tmp_path)
    job_id = local.job_start("sleep 30", name="solve")
    try:
        status = local.job_kill(job_id)
    finally:
        local._terminate(local._job(job_id), "KILL")
    assert (status.status, status.end_reason) == ("killed", "killed_by_client")


MACHINE_STOPPED = "machine_stopped: this service ended the workspace's compute on purpose"


def _undelivered(backend, store):
    """A stop whose one kill the service answered `kill_not_delivered`."""
    with_jobs(backend, store, "solve")
    processes(backend)
    (job_id,) = store.session.jobs

    def not_delivered(jid, signal="TERM"):
        raise BackendError("no process group to signal", code="kill_not_delivered")

    backend.job_kill = not_delivered
    return job_id, stop_everything(backend, store)


@pytest.mark.parametrize("answer, recorded", [
    ({"status": "killed", "end_reason": "sandbox_expired", "killed_by": MACHINE_STOPPED},
     ("killed", "killed_by_client")),
    ({"status": "running"}, ("killed", "killed_by_client")),
    ({"status": "exited", "end_reason": "failed", "exit_code": 1}, ("exited", "failed")),
    ({"status": "killed", "end_reason": "sandbox_expired", "killed_by": "container_gone: ..."},
     ("killed", "sandbox_expired")),
])
def test_a_job_the_ended_session_took_down_with_it_is_recorded_as_stopped(
    backend, store, answer, recorded
):
    """A job whose kill was not delivered (still starting) stayed running in the
    record after End put the workspace down, then read as ending unexpectedly."""
    job_id, report = _undelivered(backend, store)
    backend.job_status = lambda jid: JobStatus(job_id=jid, name="solve", **answer)

    stopped = settle_after_shutdown(backend, store, report)

    record = store.session.jobs[job_id]
    assert (record.status, record.end_reason) == recorded
    assert stopped == (["solve"] if recorded[1] == "killed_by_client" else [])
    assert store.live_jobs() == []


def test_a_job_that_cannot_be_asked_after_the_end_is_recorded_as_stopped(backend, store):
    job_id, report = _undelivered(backend, store)

    def refuse(jid):
        raise BackendError("gone", code="not_found")

    backend.job_status = refuse
    settle_after_shutdown(backend, store, report)
    assert store.session.jobs[job_id].end_reason == "killed_by_client"


def test_only_a_kill_that_was_not_delivered_is_settled_by_the_shutdown(backend, store):
    """A kill that failed any other way (a 503, a job a resumed local backend cannot
    see) is left as the record had it: nothing says the shutdown ended that job."""
    with_jobs(backend, store, "solve")
    processes(backend)

    def unavailable(jid, signal="TERM"):
        raise BackendError("try again", code="http_error")

    backend.job_kill = unavailable
    report = stop_everything(backend, store)

    assert settle_after_shutdown(backend, store, report) == []
    assert [r.name for r in store.live_jobs()] == ["solve"]


# -- names the kernel cuts short -----------------------------------------------

COMM_MAX = 15
"""Linux keeps 16 bytes for a process's name, the last for the NUL, so `ps -eo comm=` and
`/proc/<pid>/comm` both cut a longer one at 15 (proc(5), prctl(2))."""

LONG_SOLVERS = [name for name in SOLVERS if len(name) > COMM_MAX]


def test_the_list_has_a_solver_the_kernel_cuts_short():
    """If this fails the tests below have nothing to protect and can go."""
    assert "buoyantSimpleFoam" in LONG_SOLVERS


def test_every_solver_is_told_apart_by_the_name_the_kernel_keeps():
    """Two solvers sharing their first 15 bytes could not be told apart by `ps`, and
    the one that got the other's name would be killed for it."""
    assert len({name[:COMM_MAX] for name in SOLVERS}) == len(SOLVERS)


def test_a_solver_with_a_long_name_is_seen_under_the_name_ps_gives_it(backend):
    """`buoyantSimpleFoam` is 17 characters; on Linux `ps -eo comm=` prints
    `buoyantSimpleFo`, which matched nothing, so a running solve read as an idle
    instance."""
    processes(backend, "buoyantSimpleFo")
    assert running_solvers(backend) == ["buoyantSimpleFoam"]


def test_a_long_solver_name_is_still_seen_where_the_name_is_not_cut(backend):
    processes(backend, "buoyantSimpleFoam")
    assert running_solvers(backend) == ["buoyantSimpleFoam"]


@pytest.mark.parametrize("name", ["buoyantSimpleFoobar", "buoyantSimpleF", "simpleFoam2", "xsimpleFoam"])
def test_a_name_that_only_looks_like_a_solver_is_not_one(backend, name):
    processes(backend, name)
    assert running_solvers(backend) == []
    own(backend, ("101", name))
    assert own_solvers(backend, "/work/study-test") == []


@pytest.mark.parametrize("name", SOLVERS)
def test_every_solver_is_found_by_the_name_the_kernel_keeps(backend, name):
    processes(backend, name[:COMM_MAX])
    assert running_solvers(backend) == [name]
    own(backend, ("101", name[:COMM_MAX]))
    assert own_solvers(backend, "/work/study-test") == [("101", name)]


def test_own_solvers_sees_a_long_solver_by_its_proc_comm(backend):
    home = own(backend, ("4242", "buoyantSimpleFo"))
    assert own_solvers(backend, home) == [("4242", "buoyantSimpleFoam")]


def test_a_long_solver_is_killed_by_the_name_pkill_can_match(backend, store):
    """procps matches `pkill -x` against the 15 bytes the kernel keeps and refuses a
    longer pattern ("pattern that searches for process name longer than 15 characters
    will result in zero matches"), so the 17-character name killed nothing."""
    busy(backend, "buoyantSimpleFo")
    store.record_job("job-1", cmd="buoyantSimpleFoam", name="solve")
    backend.jobs["job-1"] = JobStatus(job_id="job-1", status="running", name="solve")

    stop_everything(backend, store, force=True)

    pkills = {cmd for cmd in backend.execs if cmd.startswith("pkill")}
    assert pkills == {"pkill -9 -x buoyantSimpleFo"}


def test_the_pkill_pattern_is_cut_even_where_ps_gives_the_whole_name(backend, store):
    busy(backend, "buoyantSimpleFoam")
    store.record_job("job-1", cmd="buoyantSimpleFoam", name="solve")
    backend.jobs["job-1"] = JobStatus(job_id="job-1", status="running", name="solve")

    stop_everything(backend, store, force=True)

    assert {c for c in backend.execs if c.startswith("pkill")} == {"pkill -9 -x buoyantSimpleFo"}


def test_a_failed_kill_of_a_long_solver_names_the_whole_solver(backend, store):
    busy(backend, "buoyantSimpleFo")
    backend.exec_results["pkill -9 -x buoyantSimpleFo"] = ExecResult(
        2, "pkill: boom\n", False, None
    )
    store.record_job("job-1", cmd="buoyantSimpleFoam", name="solve")
    backend.jobs["job-1"] = JobStatus(job_id="job-1", status="running", name="solve")

    report = stop_everything(backend, store, force=True)

    assert {name for name, _why in report.failed} == {"buoyantSimpleFoam"}
    assert "buoyantSimpleFoam" in report.survivors


def test_a_scoped_sweep_kills_a_long_solver_by_pid(backend, store):
    home = own(backend, ("4242", "buoyantSimpleFo"))
    store.record_job("job-1", cmd="buoyantSimpleFoam", name="solve")
    backend.jobs["job-1"] = JobStatus(job_id="job-1", status="running", name="solve")

    stop_everything(backend, store, home=home)

    assert any(c.startswith("kill -9 4242") for c in backend.execs)
    assert not any(c.startswith("pkill") for c in backend.execs)
