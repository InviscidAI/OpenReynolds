"""Stopping work, and making sure it actually stopped.

Killing a job signals its process group. A solver launched through `mpirun` puts its
ranks in a different group, so the wrapper dies, the service records the job as killed,
and eight cores keep running on a machine nobody is watching. That happened, and the
first anyone knew of it was the bill.

So stopping is a loop with a check in it: signal, look, escalate, look again, and report
what is still there rather than what was requested.
"""

from __future__ import annotations

import shlex
import time
from dataclasses import dataclass, field

from .backend.base import WORKSPACE_ROOT, Backend, BackendError
from .store import Store, stop_code

SOLVERS = ("simpleFoam", "pimpleFoam", "interFoam", "icoFoam", "buoyantSimpleFoam",
           "potentialFoam", "snappyHexMesh", "blockMesh", "mpirun", "reconstructPar")
"""Processes worth naming when they outlive the job that started them."""

_COMM_MAX = 15
"""Linux keeps 16 bytes for a process's name, the last for the NUL, so `ps -eo comm=` and
`/proc/<pid>/comm` cut a longer name at 15 (proc(5), prctl(2)). `buoyantSimpleFoam` is 17
and shows up as `buoyantSimpleFo`; `pkill -x` matches against the same 15 bytes and
refuses a longer pattern."""

_SOLVERS_BY_COMM = {name[:_COMM_MAX]: name for name in SOLVERS}


def _match_solver(comm: str) -> str | None:
    """The solver a process name belongs to, or None.

    A name is matched whole, and also as the first 15 bytes of a solver the kernel cut
    short: that answers with the full solver name, so reports still say
    `buoyantSimpleFoam`. `buoyantSimpleFoobar` is neither and matches nothing.
    """
    if comm in SOLVERS:
        return comm
    return _SOLVERS_BY_COMM.get(comm)

SETTLE_S = 3.0

STOP_PASSES = 4
"""How many times to look again before giving up and saying what is still there."""


KILL_NOT_DELIVERED = "kill_not_delivered"
"""foamd's code for a kill that found no process group to signal (app/jobs.py)."""

MACHINE_STOPPED = "machine_stopped:"
"""How foamd's `killed_by` begins for a job that ended because the service put its
workspace down on purpose (app/jobs.py MACHINE_STOPPED)."""


@dataclass
class StopReport:
    killed: list[str] = field(default_factory=list)
    ended: list[tuple[str, str]] = field(default_factory=list)
    """Jobs the record called running that had already ended on their own, with how."""
    escalated: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)
    undelivered: list[tuple[str, str]] = field(default_factory=list)
    """(job id, name) of the jobs whose kill the service answered `kill_not_delivered`:
    no process group to signal yet (a job still starting). Also in `failed`."""
    survivors: list[str] = field(default_factory=list)
    """Solver processes still running once every job was signalled."""
    passes: int = 0
    """Extra rounds needed, when something kept starting new work."""

    @property
    def clean(self) -> bool:
        return not self.failed and not self.survivors

    def lines(self) -> list[str]:
        out = []
        for name in self.killed:
            out.append(f"stopped {name}")
        for name, how in self.ended:
            out.append(f"{name} had already ended ({how})")
        for name in self.escalated:
            out.append(f"stopped {name} (it ignored the first signal)")
        for name, why in self.failed:
            out.append(f"could not stop {name}: {why}")
        if self.passes and not self.survivors:
            out.append(
                f"took {self.passes + 1} passes - something kept starting new work"
            )
        if self.survivors:
            out.append(
                "still running after every job was signalled: "
                + ", ".join(sorted(set(self.survivors)))
            )
            out.append("these outlived their job's process group, which is how compute leaks")
        if not out:
            out.append("nothing was running")
        elif self.clean:
            out.append("the instance is idle")
        return out


def running_solvers(backend: Backend) -> list[str]:
    """Solver processes on the instance, by name.

    Matched against `ps` output rather than `pgrep -f`, because a pattern search also
    matches the shell that is doing the searching.

    Instance-wide, and that is the problem with it: `acquire()` joins an existing
    workspace rather than making a second, so "what is running here" is not the same
    question as "what did this study start". (It used to be that the service capped an
    account at one instance, which made the sharing certain; the cap is no longer 1, so
    the sharing is merely the default -- which changes nothing here, because one shared
    container is all it takes.) Use
    `own_solvers` for anything that is about to kill something.
    """
    try:
        result = backend.exec("ps -eo comm=", timeout_s=30)
    except BackendError:
        return []
    matched = (_match_solver(line.strip()) for line in result.output.splitlines())
    return [name for name in matched if name]


_OWN_PROBE = r"""mine=%s
rmine=$(readlink -f "$mine" 2>/dev/null || echo "$mine")
for d in /proc/[0-9]*; do
c=$(cat "$d/comm" 2>/dev/null) || continue
w=$(readlink "$d/cwd" 2>/dev/null) || continue
case "$w" in "$mine"|"$mine"/*|"$rmine"|"$rmine"/*) printf '%%s %%s\n' "${d#/proc/}" "$c" ;; esac
done"""
"""Every process working inside one directory, as `pid name`.

`ps` says what is running and not where it is working, and where it is working is the
only thing that distinguishes this study's solver from somebody else's. `/proc/<pid>/cwd`
answers it for a process in any process group -- which matters, because the reason this
sweep exists at all is mpirun ranks that escape their job's group.

The home is resolved before it is compared, and that is not a nicety. Inside a Modal
Sandbox `/work` is not a directory: it is a symlink to `/__modal/volumes/vo-<id>`
(foamd's `quota.py` measured `du -sm /work` at 1 MB against `du -sLm /work` at 28633 MB
on the same live Sandbox, and its `files.py` resolves the root with `realpath -m`
rather than comparing the literal). `/proc/<pid>/cwd` is a kernel magic link and yields
the PHYSICAL path however the process got there, because a shell `cd` only updates the
logical `$PWD` -- one production transcript prints the same case as
`/__modal/volumes/vo-QLeP1IjwPg9DkyX8ENl2HW/onera_hisa` and as `/work/onera_hisa`. So
matching against the literal `/work/<study>` matched nothing in production ever:
`own_solvers` always answered [], and a scoped `stop_everything` reported "nothing was
running / the instance is idle" while the escaped mpirun ranks this module exists to
catch were neither seen nor killed. Both spellings are matched, because a backend that
does not symlink its workspace answers with the logical one."""


def own_solvers(backend: Backend, home: str) -> list[tuple[str, str]]:
    """`(pid, name)` for solver processes working inside this study's directory.

    This is the scoped replacement for `running_solvers` on every path that kills.
    A process is this study's if its working directory is under the study's home, which
    holds for a solver launched by a job here and cannot hold for one launched by
    another session in its own study directory.
    """
    probe = _OWN_PROBE % shlex.quote(home)
    try:
        result = backend.exec(probe, timeout_s=30)
    except BackendError:
        return []
    found = []
    for line in result.output.splitlines():
        pid, _, name = line.strip().partition(" ")
        solver = _match_solver(name)
        if pid.isdigit() and solver:
            found.append((pid, solver))
    return found


PKILL_MATCHED = 0
PKILL_NOTHING_MATCHED = 1
"""`pkill` exits 1 when nothing matched, which here means it was already gone."""


def _force_kill(backend: Backend, names: list[str], report: StopReport) -> None:
    """Kill each leftover process by exact name, one call per name.

    `pkill` takes exactly one pattern: a second `-x name` makes it exit 2 having killed
    nothing at all. Sending that to /dev/null and following it with `true` is how a stop
    that stops nothing reports success, which is worse than not having the flag -- the
    user reads "done" and walks away from eight busy cores.

    The pattern is the name as the kernel keeps it, 15 bytes: a longer one matches
    nothing. A failure is still reported under the whole solver name.
    """
    for name in dict.fromkeys(names):
        try:
            result = backend.exec(f"pkill -9 -x {shlex.quote(name[:_COMM_MAX])}", timeout_s=30)
        except BackendError as exc:
            report.failed.append((name, str(exc)))
            continue
        if result.exit_code not in (PKILL_MATCHED, PKILL_NOTHING_MATCHED):
            detail = (result.output or "").strip().splitlines()
            report.failed.append(
                (name, detail[0] if detail else f"pkill exited {result.exit_code}")
            )


def _kill_own(backend: Backend, leftovers: list[tuple[str, str]], report: StopReport) -> None:
    """Kill each leftover by pid, in one call.

    By pid rather than by name, because a name reaches every copy on the instance and
    the pids here were chosen by working directory. A pid that has already gone makes
    `kill` exit non-zero and that is not a failure -- the next sweep is what decides
    whether anything survived.
    """
    if not leftovers:
        return
    pids = " ".join(pid for pid, _ in leftovers)
    try:
        backend.exec(f"kill -9 {pids} 2>/dev/null || true", timeout_s=30)
    except BackendError as exc:
        for _, name in leftovers:
            report.failed.append((name, str(exc)))


def stop_everything(
    backend: Backend, store: Store, force: bool = False, home: str | None = None
) -> StopReport:
    """Stop every job this study started, and confirm the work actually ended.

    `home` is this study's own directory, and giving it is what keeps the sweep to this
    study's work. Without it the survivor check is `ps` across the whole instance and the
    escalation is `pkill -9 -x <name>` -- and because `acquire()` joins a workspace that
    is already there rather than making a second, "the whole instance" regularly means
    somebody else's solve. A session that had started no jobs at all still reached
    that branch and killed another study's mpirun; that is what this argument closes.

    With `home`, survivors are the solver processes whose working directory is under it
    and they are killed by pid. The check still happens and orphaned mpirun ranks are
    still caught -- that is why the sweep exists -- it just cannot reach past this study.

    `force` keeps its old meaning for an unscoped call (`openreynolds stop --force`): the
    instance-wide kill by name, a deliberate human escalation. Scoped, the kill is safe
    by construction and needs no flag.
    """
    report = StopReport()
    scoped = bool(home) and str(home).rstrip("/") != WORKSPACE_ROOT
    """A home of `/work` is every study's directory at once (studies that predate homes
    keep the volume root), so it distinguishes nothing and is treated as unscoped."""

    stopped = []
    for record in store.live_jobs():
        label = record.name or record.job_id[:8]
        try:
            ended = backend.job_kill(record.job_id)
        except BackendError as exc:
            report.failed.append((label, str(exc)))
            if exc.code == KILL_NOT_DELIVERED:
                report.undelivered.append((record.job_id, label))
            continue
        if ended.status in ("exited", "killed") and ended.end_reason not in (None, "", "killed_by_client"):
            # It had already ended on its own -- a solver that crashed a moment before
            # -- and the kill answered with that ending. Recorded as it is, and not
            # reported as stopped: writing `killed_by_client` over it showed a crash
            # as a stop.
            store.update_job(record.job_id, status=ended.status, end_reason=ended.end_reason,
                             stopped_for=stop_code(getattr(ended, "killed_by", None)))
            report.ended.append((label, ended.end_reason))
            continue
        report.killed.append(label)
        stopped.append(record)
        store.update_job(record.job_id, status="killed", end_reason="killed_by_client",
                         stopped_for=None)

    if report.killed:
        time.sleep(SETTLE_S)

    def look() -> tuple[list[str], list[tuple[str, str]]]:
        """(names to report, pids to kill). Scoped when this study has a home of its own."""
        if scoped:
            leftovers = own_solvers(backend, str(home))
            return [name for _, name in leftovers], leftovers
        return running_solvers(backend), []

    survivors, leftovers = look()
    if survivors:
        # A second signal, this time one that cannot be ignored.
        # Only the jobs this stop signalled: one that had already ended on its own is
        # not sent a KILL and reported as having ignored the first signal.
        for record in stopped:
            try:
                backend.job_kill(record.job_id, signal="KILL")
                report.escalated.append(record.name or record.job_id[:8])
            except BackendError:
                pass

        # One pass is not enough. A study is usually driven by a script working
        # through a mesh ladder, and killing the solver it is currently running just
        # frees it to start the next one -- so the check three seconds later finds a
        # brand new simpleFoam and reports failure while everything did in fact die.
        # Keep going until the instance is actually quiet.
        for _attempt in range(STOP_PASSES):
            if scoped:
                _kill_own(backend, leftovers, report)
            elif force:
                _force_kill(backend, survivors, report)
            time.sleep(SETTLE_S)
            survivors, leftovers = look()
            if not survivors:
                break
            report.passes += 1

    report.survivors = survivors
    return report


def settle_after_shutdown(backend: Backend, store: Store, report: StopReport) -> list[str]:
    """After a session's end has put its workspace down, record the jobs it took down
    with it that `stop_everything` could not signal (`report.undelivered`): a job still
    starting answers its kill `kill_not_delivered`, does not keep the workspace up, and
    went on reading running in the record, then as an unexpected `sandbox_expired`.

    Each is asked once, now that the service has closed its row. One that had ended on
    its own keeps that ending; one the stop ended (`machine_stopped`, still running, or
    unanswerable) is recorded as the stop it was. Returns the names recorded stopped.
    Only for a workspace that was really put down: a local one's shutdown stops nothing."""
    stopped = []
    live = {record.job_id for record in store.live_jobs()}
    for job_id, label in report.undelivered:
        if job_id not in live:
            continue
        try:
            status = backend.job_status(job_id)
        except BackendError:
            status = None
        if (status is None or status.status in ("running", "unknown")
                or (status.end_reason == "sandbox_expired"
                    and (status.killed_by or "").startswith(MACHINE_STOPPED))):
            # The person ended the study, and the service's own stop (if any) only
            # raced it: recorded as their stop, not as the limit's.
            store.update_job(job_id, status="killed", end_reason="killed_by_client",
                             stopped_for=None)
            stopped.append(label)
        else:
            store.update_job(job_id, status=status.status,
                             end_reason=status.end_reason, exit_code=status.exit_code,
                             stopped_for=stop_code(getattr(status, "killed_by", None)))
    return stopped
