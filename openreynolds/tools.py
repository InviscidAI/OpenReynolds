"""The tool surface: nine tools, thin handlers, everything delegating to `Backend`.

There is no `run_gate`, no `amend_spec`, no `ask_user` — asking is just talking. Nothing
here inspects what the model is doing or refuses it on policy grounds. The handlers cap
output and report facts; that is the whole job.

The eighth, `cad`, delegates to the CAD desk (`cad/`) rather than straight to the
backend: it is the one tool whose work is a model loop of its own — an agent with one
python cell a step, in a kernel on the same workspace — and this module still knows
nothing about how that loop reaches its model. What it does know is the one fact the
desk cannot check for itself in time: whether the `geometry` file it was pointed at is
there and readable. That is asked before the run starts, because a path that is wrong
is worth a sentence rather than nine steps and a model bill.

The ninth, `mesh_review`, is the desk's independent reviewer (`cad/review.py`) offered
on its own: a fresh model that did not build the mesh looks at it from several views
and says whether it is the shape that was asked for. It is a second opinion about any
`constant/polyMesh` under the workspace -- one built with bash, one the desk returned,
one somebody uploaded -- and it changes nothing. Like `cad`, it is in the list only when
there is a reviewer to serve it.

A tenth, `checkpoint`, is structured mode's (`modes.py`): there it puts a summary in
front of the person and waits for their answer, the person asking to be consulted
rather than the harness deciding to. It is in the list in every mode, because the list
may not change mid-conversation, and outside structured mode it answers that
checkpoints are structured mode's and puts nothing to anyone.

`send_to_agent` is in every list and is not the main agent's at all. It is the side
chat's (`desk.SideChat`): a `/btw` question is answered by the main agent's own last
request sent again with the question appended, and that request reads the whole
conversation from the prompt cache only if its tool list is this one, byte for byte. So
the one tool the side chat needs of its own -- passing the person's words on -- is here
from the first request of every session to the last, and called by the main agent it
answers that it is for side questions. One short definition in a cached prefix costs a
few hundred cache-read tokens a request; a tool list that differed between the two
requests would cost the whole conversation at the uncached rate on every side question.
"""

from __future__ import annotations

import os
import posixpath
import re
import shlex
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from . import ceiling, convergence, disknote, images
from . import solvers, trace
# `live_tool` imports pathlib and nothing else at module scope: the Warp import is
# behind `openreynolds.live.__getattr__`, and this module is imported by every session,
# every CLI command and the MCP server. If that ever changes, `openreynolds --help` on
# a machine with no GPU stops working, which `tests/test_live_optional.py` is for.
from . import live_tool
from .progress import (
    case_dir_from_cmd,
    felix_job_facts,
    felix_job_summary,
    is_felix_solve,
    parse_control_dict,
    phase_from_cmd,
)
from .backend.base import (
    Backend,
    BackendError,
    EXEC_MAX_TIMEOUT_S,
    EXEC_SYNC_WINDOW_S,
    JobStatus,
    WORKSPACE_ROOT,
)
from .store import Store, stop_code

SLOW_COMMAND_S = 10.0
"""Past this, how long a command took is worth saying."""

JOB_WAIT_MAX_S = 1800
"""Longest one `job_check` call will hold its answer.

Every answer is a model call, so the ceiling sets how often a solve that is going well
wakes the model. At 300 s it was the wait asked for most on hosted studies, so a healthy
solve woke the model up to twelve times an hour (InviscidAI/ui#179). 1800 s is about
the longest gap the default hosted model's prompt cache was seen to survive; past it,
a call mostly writes the cached context again, at several times the cost of reading it.
The tool description asks for an exponential back-off up to it.

The cost of the trade: the wait ends when the job ends, a `kill_on` pattern matches,
the disk fills or the person writes, and not when the log merely looks worse. A solve
that goes wrong without ending is seen at the next answer, up to this long after."""

JOB_WAIT_POLL_S = 5.0
"""How often a waiting `job_check` looks at the job."""

INPUT_POLL_S = 1.0
"""How often a held wait asks whether the person has written or left (`_hold`). A
message typed while the agent waits is read within this, not within `JOB_WAIT_POLL_S`."""

READ_TIMEOUT_S = 60.0
"""How long `read_file` waits on the workspace for one file before saying so.

The backend's own default is 300 s, and until 2026-09-07 it was *unbounded* -- one
`stat` was watched sitting for over ten minutes. Measured on a contended workspace,
two of three stats of a file another session was writing timed out at 40 s while the
same file settled answered in 2.8 s, so a read that is going to be slow is usually
going to be very slow, and the model is better told that in a minute than blocked for
five. It reads again if it wants to; a tool call it cannot escape is the expensive
part."""

READ_ATTEMPTS = 2
"""Retries inside one `read_file`. A contended read that failed twice inside a minute
is a fact worth reporting, not one worth waiting out."""

TAIL_HINT_BYTES = 4_000
"""How far back from the end a truncation marker points, so the offered offset lands on
the tail rather than another copy of the head."""


@dataclass
class ToolContext:
    backend: Backend
    store: Store
    max_output: int
    home: str = WORKSPACE_ROOT
    """Where a command runs unless told otherwise: this study's own directory."""
    view: Any = None
    """Optional: told whenever job state changes, so a panel can stay current."""
    on_fetch: Callable[[list[Any]], None] | None = None
    """Called with the local paths `fetch` produced, for artifact capture."""
    on_wait_input: Callable[[], bool] | None = None
    """Whether the person has said something for the model that it has not seen yet.

    A waiting `job_check` ends early on it, so a person who speaks
    during a held call is heard in seconds rather than when the wait runs out. The
    session loop answers it (`Loop.heard`): it drains the inbox as the loop does
    between tool calls, answers commands on the spot, and holds the words for the
    model to ride after this batch's results -- so what ended the wait is in the same
    message as the result that says so, and a line that is nobody's to deliver to the
    model (`/exit`, an EOF, a `/status`) ends nothing. It used to be the reader's
    `pending()`, a peek at the queue, and a put-back `/exit` made every wait for the
    rest of a turn answer at once with `waited 0s` (study 20260921-033019-e1b4)."""
    on_leaving: Callable[[], bool] | None = None
    """Whether the person has ended the session while this turn runs (`Loop.leaving`).

    The other question a held `job_check` asks once a second, after
    `on_wait_input`: a `/exit`, a `/quit` or an EOF met by the drain is nobody's to
    deliver to the model, so it is not "heard" -- but it is the person leaving, and a
    wait held for them is held for nobody. The wait returns at once, saying so, and
    the loop ends the turn after this batch's results rather than at the model's next
    reply. Measured before this (study 20260921-033019-e1b4): End pressed at 03:33:40
    into a turn was honoured when the turn ended on its own, thirty-seven minutes
    later. None when nobody is wired to answer, and then no wait ends on it."""
    cores: int | None = None
    """What `nproc` reported, once it has been asked: hardware threads. See `_core_count`."""
    physical_cores: int | None = None
    """Physical cores, from `lscpu`, asked in the same round trip as `cores`. Zero when
    the machine would not say; then only the thread count is spoken of."""
    started: float = field(default_factory=time.monotonic)
    """When this session began.

    The one quantity nothing in the harness has ever said out loud, and the one the
    person waiting actually cares about. Every cost this file reports -- ranks, write
    times, steps -- is about the run being launched; none of them says what the study
    has already spent. A model told a solve is 20,000 steps and not told the study is
    fifty minutes old will reinvest every saving in more simulated time, which is good
    physics and the wrong trade when somebody is waiting."""
    echoes: dict[str, int] = field(default_factory=dict)
    """Hash of a large tool output -> the call that first produced it.

    `bash` output is 78-82% of everything the model is sent, and the single most
    expensive call measured in one study was `cat .toolbox/notes/*.md | head -200`:
    4,177 tokens that then rode along in all 76 requests after it, 21% of that study's
    whole tool-derived context. It is re-read from scratch in every study, `checkMesh`
    ran three times in one and `--help` was read twice in two pages.

    This forbids nothing. The model may ask again as often as it likes and gets a true
    answer; a byte-identical repeat is answered with a pointer to where the bytes
    already are in the thread, which is the same information without the second copy."""
    calls: int = 0
    """How many tool calls this session has dispatched, so an echo can name one."""
    on_render: Callable[[str], None] | None = None
    """Called with the workspace path whenever the model looks at an image.

    A render the model just examined is exactly the file the user wants on their
    machine right now, not at the next mirror cycle. The hook must not block and
    must not fail the read -- it is a nudge, and the picture matters more."""
    cad: Any = None
    """The CAD desk (`cad.CadDesk`), when there is a model key to run one with.
    None means the `cad` tool answers with why not, and CAD and meshing are the
    caller's own work like any other command."""
    reviewer: Any = None
    """The independent geometry reviewer (`cad.Reviewer`), when there is a model key to
    run one with. None means the `mesh_review` tool is not offered: a reviewer is a
    model call with pictures in it, and there is nothing else it could be."""
    on_tokens: Callable[[dict], None] | None = None
    """Called with the model usage a tool spent on the session's behalf -- the CAD
    desk's steps, the reviewer's look -- so it lands in the same totals as the main
    loop's."""
    mode: str = "auto"
    """How much the person chose to be consulted (`modes.py`). Read at every tool call,
    so a `/mode` switch applies from the next one."""
    plan_approved: bool = False
    """Structured mode: whether a checkpoint has been approved since the session entered
    the mode. Until one has, `job_start` is held."""
    approved_stage: str = ""
    """Ask before compute: the stage, lowercased, whose jobs the person let through with
    "approve all <stage> jobs" (#217). Ended by a job in another stage or none, and by a
    mode switch (`Loop._consult`, `Loop.set_mode`)."""
    approver: Any = None
    """The `approval.Approver` that puts a question to the person. None when nobody can
    answer (a one-shot run), which is why a non-auto mode refuses to start there."""
    on_mode: Callable[[str], None] | None = None
    """Switches the session's mode (`Loop.set_mode`), for a checkpoint answered with
    "approve all"."""
    ceiling: Any = None
    """The study's spending ceiling on the hosted service (`ceiling.Ceiling`). None
    when no service is behind the session: then there is no ceiling to meet, and
    nothing is announced before the first solve."""
    estimated: bool = False
    """Whether the line before the first solve has been said this session."""
    stopped: str | None = None
    """Why the study stopped in this turn, when it met its ceiling and the ceiling was
    not raised (`ceiling.resolve`). The loop ends the turn after the call in flight
    and asks the model nothing more; cleared when the next turn starts."""
    on_ceiling_raised: Callable[[], None] | None = None
    """Called once a raise has lifted a pause (`ceiling.resolve`), before the paused
    call goes again. Set while the workspace's own start is what met the pause
    (`cli._bring_up`): the start is sent again, so the call goes to a workspace that
    is coming rather than to the start's stored refusal."""
    local: bool = False
    """Whether the workspace is a container on the person's own machine
    (`backend/docker.py`), which changes what the system prompt says about it."""
    earlier: Any = None
    """The person's earlier studies on the hosted service (`earlier.Earlier`), for
    `import_study`. None off the service, and then the tool is not offered."""
    solver: str = solvers.OPENFOAM
    """This study's solver (`solvers.py`): `openfoam` or `felix`. It decides the tool
    list (`tools_for`), how `job_start` reads a launch, and the system prompt the loop
    sends. Set once, before the first request: by the session for a study whose solver
    is known, and for one left to choose (`auto`) by the routing request that reads the
    person's first message (`desk.route`) -- never by the model in this conversation,
    because a session's system prompt and tool list do not change under it."""


def tools_for(ctx: ToolContext) -> list[dict[str, Any]]:
    """The tools this session can actually serve.

    `cad` and `mesh_review` are conditional: without a desk, or a reviewer, behind it
    the tool can do nothing but explain that, and a tool in the list that answers "not
    available" costs the model a call to find out. Taking it out of the list is also
    what makes the question answerable -- the same prompt run with the desk and without
    it, which is the only honest way to settle whether a slow natural-language
    sub-agent beats the bash the caller already has. With both wired the list is
    `TOOLS` itself, the same object every call, so the cache prefix does not move.

    `live_sim` is conditional on the same grounds and on a third thing: not a model key
    but an installed package. It runs a GPU lattice Boltzmann solver on the user's own
    machine (`live_tool.py`, and `DECISIONS_LIVE.md` D6 for why not in the workspace),
    which the optional `[live]` extra installs and most installs will not have. Offered
    where it can run and withheld where it cannot, by `live_tool.offered()`, for the
    reason above said once more: a tool whose only possible answer is `pip install
    'openreynolds[live]'` is a round trip spent learning what the harness already knew.
    The refusal text still exists -- `live_tool.handler` returns it -- because a call
    can arrive from a replayed transcript or another harness without passing this list.

    `import_study` is conditional on the hosted service (`ctx.earlier`, `earlier.py`):
    off it there are no earlier studies to copy, and it is not in `FELIX_TOOLS`.

    None of these can change during a session: the desk and the reviewer are built
    once, before the first request, the solver is fixed, nothing pip-installs Warp
    into a running interpreter, and `ctx.earlier` is set once from the configuration
    as the context is built. Nothing else is conditional. `checkpoint` used to be --
    offered only in structured mode, so a
    `/mode` switch into or out of it changed the tool list mid-conversation, which
    rewrote the prompt cache from position 0 and, worse, invalidated every thinking
    block in the thread: a thinking block is bound to the system prompt, the tool
    list and the messages before it, and a provider that checks the binding (Bedrock,
    or Anthropic's API with `prefix_mismatch_behavior: "error"`) refuses the next
    request with a 400. It is now in every list, in every mode, and answers outside
    structured mode that checkpoints are structured mode's (`_checkpoint`); the mode
    itself reaches the model as a harness note (`Loop.set_mode`).
    """
    withheld = set()
    if ctx.cad is None:
        withheld.add("cad")
    if ctx.reviewer is None:
        withheld.add("mesh_review")
    if not live_tool.offered():
        withheld.add("live_sim")
    if getattr(ctx, "earlier", None) is None:
        withheld.add("import_study")
    solver = getattr(ctx, "solver", solvers.OPENFOAM)
    # No `auto` branch. A study still choosing used to be offered `choose_solver`
    # alone and then, mid-conversation, the chosen solver's prompt and tools -- and a
    # thinking block's signature is bound to the system prompt and the tool list it
    # was made under, so the request after the swap was a 400 on Bedrock ("The block
    # is bound to a different conversation ... The `system` prompt and the `tools`
    # list both differ"), and the turn ended with nothing said. The solver is now
    # settled before the first request (`desk.route`), so the list is the solver's
    # from turn one; `auto` is never asked for here, and is OpenFOAM's if it were.
    # One object per distinct answer, remembered. It used to be a fresh list on every
    # request whenever anything was withheld, which was harmless while the only
    # withheld tools were `cad` and `mesh_review` -- those are absent from
    # `FELIX_TOOLS` too, so a Felix study got that list itself. `live_sim` is in both
    # lists and withheld by the environment rather than by the context, so on a machine
    # without the `[live]` extra every request would have built its own list; equal
    # bytes, but no longer the one object the comment on `FELIX_TOOLS` promises.
    key = (solver, frozenset(withheld))
    remembered = _OFFERED.get(key)
    if remembered is not None:
        return remembered
    whole = FELIX_TOOLS if solver == solvers.FELIX else TOOLS
    kept = [tool for tool in whole if tool["name"] not in withheld]
    # `whole` itself when nothing was actually taken out: a withheld name that this
    # list never had (`cad` in a Felix study) must not cost the identity.
    _OFFERED[key] = offered = whole if len(kept) == len(whole) else kept
    return offered


_OFFERED: dict[tuple[str, frozenset[str]], list[dict[str, Any]]] = {}
"""`(solver, withheld) -> the list handed back`, so that each answer is one object for
the life of the process. Keyed on what was withheld rather than on the context, so a
later call that can serve more tools gets a longer list rather than this one."""


FRESH_SHELL = (
    "Each call runs in a fresh shell: `cwd` carries between calls, nothing else does "
    "-- variables you export, files you source and shell options are gone by the next "
    "one. The OpenFOAM environment and the tutorials' `RunFunctions` helpers are "
    "loaded again for you on every call, `bash` and `job_start` alike. Pipes run "
    "under `set -o pipefail`: a stage cut off by `head` or `grep -q` exits 141."
)
"""The shell contract, said once and repeated verbatim in both tools that run one.

A fact about the environment, not an instruction: it says what is so and leaves what
to do about it entirely alone. It is here because the only other way to learn it is by
hitting it, and what that produces is `127 command not found` -- a message that reads
as a broken image and points diagnosis at the wrong layer.

The second half is a claim about the sandbox, and it is only true because the exec
wrapper and the job wrapper both source the OpenFOAM bashrc and `RunFunctions` before
anything else. `tests/test_shell_contract.py` checks that against the service rather
than taking it on trust: a description that promises something the environment does not
do is the same class of bug as a listing that does not say it was cut short.

Identical in both descriptions on purpose. They are read independently -- a model
looking at `job_start` alone must get the whole fact -- and one wording repeated is
cheaper to keep true than two that drift."""


JOB_STAGE: dict[str, Any] = {
    "type": "string",
    "description": (
        "The part of the study this job belongs to, such as `mesh` or `solve`. Give "
        "every job of one stage the same label: `mesh` for blockMesh, snappyHexMesh and "
        "checkMesh alike. Label a job with the stage it really belongs to. Shown to the "
        "person when a job waits for their yes. Optional."
    ),
}
"""`stage` on both `job_start` schemas. The agent's label and nothing more: the harness
does not work a stage out from the command (#217), it only shows the person the one it
was given, so they can approve the rest of that stage in one answer (`Loop._consult`).
One label per stage is asked for in words because the pipeline's own phases keep `mesh`
and `checkMesh` apart, and a retry labelled apart would end the approval each time."""


TOOLS: list[dict[str, Any]] = [
    {
        "name": "bash",
        "description": (
            "Run a shell command in the workspace and wait for it. "
            f"{FRESH_SHELL} Capped at {EXEC_MAX_TIMEOUT_S} seconds; use "
            "job_start for anything longer. A command still running at "
            f"{EXEC_SYNC_WINDOW_S} seconds may be moved by the workspace to a detached "
            "job that runs it again from the start (the hosted workspace does this; a "
            "local one runs the command to its timeout_s), and this call then waits on "
            "that job for what is left of timeout_s: a job that ends in time gives its "
            "exit code and log here as the command's own; one still running when the "
            "time is up comes back as `still running as job <id>` with the log so far, "
            "and job_check <id> follows it from there -- the command is running, so it "
            "is not one to run again. Returns the exit code and the output, "
            "with a pointer to the full log on disk if the output was long."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "cmd": {"type": "string", "description": "The command to run."},
                "cwd": {
                    "type": "string",
                    "description": (
                        "Directory to run in. Defaults to this study's own "
                        "directory, which your briefing names."
                    ),
                },
                "timeout_s": {
                    "type": "integer",
                    "description": f"Seconds to wait, up to {EXEC_MAX_TIMEOUT_S}. Default 120.",
                },
            },
            "required": ["cmd"],
        },
    },
    {
        "name": "cad",
        "description": (
            "Describe a geometry in words, or point at a CAD file already on the "
            "workspace, and get back an OpenFOAM mesh of it there. A separate agent "
            "does the work on this same machine — it builds or imports the shape, "
            "repairs and tags it, chooses the mesher (snappyHexMesh, cfMesh, gmsh "
            "body-fitted, blockMesh), renders the mesh and measures it, and revises "
            "until checkMesh passes and the shape measures up to what was asked for. "
            "You get the picture, the patch table with each patch's area and normal, "
            "checkMesh's verdict, the script that rebuilds it, and where the case is. "
            "It is a MESH only: no fields, no boundary conditions, no solver settings "
            "and no solve — those stay with you. Takes a few minutes."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "request": {
                    "type": "string",
                    "description": (
                        "The shape in words: its sizes with units, which end is the "
                        "inlet and which the outlet, whether it is a plane (2D) case "
                        "or a volume, and any property that has to be right — an "
                        "angle, a radius, a gap, a count. Anything you leave out is "
                        "the desk's to choose. With a `geometry` file it is what to "
                        "make of that file instead: which region is the fluid, what "
                        "to call each patch, what to leave out."
                    ),
                },
                "case": {
                    "type": "string",
                    "description": (
                        "Directory name for the case under the study (default 'mesh')."
                    ),
                },
                "geometry": {
                    "type": "string",
                    "description": (
                        "Absolute path to a .step, .stp, .iges or .igs file under "
                        f"{WORKSPACE_ROOT}, when the shape already exists as CAD and "
                        "the job is to prepare that part rather than to author one. "
                        "It is read on this machine; there is no upload here, so the "
                        "file has to be on the volume already. Checked for existence "
                        "and readability before anything starts."
                    ),
                },
                "inputs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Absolute paths under "
                        f"{WORKSPACE_ROOT} to anything else the desk should work "
                        "from: a floorplan or drawing to trace, a CSV of coordinates, "
                        "a spec sheet. Any file type -- the desk opens them itself and "
                        "sees what is in them. Use this rather than `geometry` "
                        "whenever the file is material to work from instead of the "
                        "part itself. Pass every file the person handed over; each is "
                        "checked before anything starts, and each is put back beside "
                        "the build script when it is replayed at the finish."
                    ),
                },
            },
            "required": ["request"],
        },
    },
    {
        "name": "fetch",
        "description": (
            "Copy files or directories out of the workspace onto the user's own "
            "machine, and print where they landed. Useful for renders and reports."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Workspace paths to copy out.",
                }
            },
            "required": ["paths"],
        },
    },
    {
        "name": "job_check",
        "description": (
            "Get a job's status together with whatever log has appeared since "
            "log_offset. With wait_s it holds the answer until the job ends or the "
            "wait runs out, ending early if the user says something (their words then "
            "follow this result in the same message; answer them and call again) - "
            "quieter than pacing with sleep in bash, which counts against the bash time "
            "cap. Every answer is a model call, so back off exponentially while a job "
            "is going well: a short first wait of about a minute, then double wait_s "
            f"at each check that finds it healthy, up to {JOB_WAIT_MAX_S}. Drop back to "
            "a short wait when something changes: a warning in the log, a residual "
            "climbing, a step slowing down. A held wait does not read the log; a "
            "failure you can name in advance is caught at once by job_start's kill_on."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "wait_s": {
                    "type": "integer",
                    "description": (
                        f"Seconds to hold the answer, up to {JOB_WAIT_MAX_S}, waiting "
                        "for the job to end. The wait is the harness's own and does "
                        "not count against any command timeout."
                    ),
                },
                "log_offset": {
                    "type": "integer",
                    "description": (
                        "Byte offset to read the log from. Defaults to where the last "
                        "check left off."
                    ),
                },
            },
            "required": ["job_id"],
        },
    },
    {
        "name": "job_kill",
        "description": "Stop a running job.",
        "input_schema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
        },
    },
    {
        "name": "job_start",
        "description": (
            "Start a long command detached and return a job id immediately. The job "
            "keeps running after your turn ends, and after this session closes. "
            f"{FRESH_SHELL} "
            "Do not redirect stdout or stderr to a file: the detached job already "
            "captures both, and `job_check` can only stream what the job captures. "
            "Commands that pipe into `tee` or use `>`, `>>`, `2>&1` are refused. "
            "A solver started serially holds one core for the whole run, however "
            "many the container has; a case put through `decomposePar` and started "
            "with `mpirun -np N` holds N. What the extra ranks return falls away as "
            "the cells each one holds get small, so there is an N past which they "
            "stop paying. The cells-per-core figures written for shared clusters sit "
            "well above it: those are about not tying up cores someone else could "
            "use, and these are rented, idle and billed either way. "
            "A decomposed run writes one set of files "
            "per rank per write time, and the workspace is a network filesystem that "
            "charges by the file: `-fileHandler collated`, passed to decomposePar, "
            "the solver and reconstructPar alike, writes one set instead of N, which "
            "reconstructs faster and leaves the solve unchanged. "
            "A solver launched into a case that already holds written time steps, with "
            "`startFrom startTime` in its controlDict, would start from t=0 again and "
            "write over them; this tool refuses that launch and says so. To carry a "
            "transient on -- more time, denser writes -- set `startFrom latestTime` "
            "(every write so far is kept and the run continues from the last one); "
            "to start over on purpose, pass overwrite=true or run in a fresh directory."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "cmd": {"type": "string"},
                "cwd": {
                    "type": "string",
                    "description": (
                        "Directory to run in. Defaults to this study's own "
                        "directory, which your briefing names."
                    ),
                },
                "name": {"type": "string", "description": "A label for your own reference."},
                "kill_on": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Regexes matched against log lines. The first match terminates "
                        "the job and the matching line is reported back. Optional. Do not "
                        "use a broad `Floating point exception` pattern: OpenFOAM prints "
                        "that phrase in its harmless trapFpe startup banner."
                    ),
                },
                "overwrite": {
                    "type": "boolean",
                    "description": (
                        "Allow a solver to restart from startTime in a case that already "
                        "holds written time steps, discarding them. Default false: the "
                        "launch is refused instead."
                    ),
                },
                "stage": JOB_STAGE,
            },
            "required": ["cmd"],
        },
    },
    live_tool.TOOL,
    {
        "name": "mesh_review",
        "description": (
            "Have an independent reviewer look at an OpenFOAM mesh that already exists "
            "-- one this session built with bash, one the cad tool returned, or one "
            "somebody uploaded -- from several views (2D: overview, cells, zoomed "
            "quadrants; 3D: four isometric corners, six orthographic faces, mid-plane "
            "cuts) and judge whether it is the shape that was asked for. It does not "
            "run checkMesh and does not judge mesh quality: it compares the pictures to "
            "the request and fails only for what changes the CFD answer -- wrong "
            "topology, sharp corners where curves were asked for, proportions, a gap "
            "one cell wide, inlet and outlet on the wrong ends. Returns PASS or FAIL "
            "with each problem and the view it was seen in, plus the first view as a "
            "picture. Takes about a minute. Not a substitute for checkMesh."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "case": {
                    "type": "string",
                    "description": (
                        "The case directory holding constant/polyMesh: relative to this "
                        f"study's own directory, or absolute under {WORKSPACE_ROOT}."
                    ),
                },
                "request": {
                    "type": "string",
                    "description": (
                        "What the geometry is supposed to be, with sizes and units, "
                        "which end is which, whether it is 2D or 3D, and every property "
                        "that has to be right. The reviewer judges the pictures against "
                        "this and nothing else."
                    ),
                },
                "notes": {
                    "type": "string",
                    "description": (
                        "What you or the desk believe was built and measured, so the "
                        "reviewer can check those claims against the pictures. Optional."
                    ),
                },
            },
            "required": ["case", "request"],
        },
    },
    {
        "name": "read_file",
        "description": (
            "Read a window of a file as text, or list a directory. Byte offsets, so "
            "arbitrarily large files are readable a piece at a time. A path ending in "
            ".png, .jpg, .gif or .webp comes back as the picture itself, whole, "
            "whatever offset or limit is given, so anything you render you can also "
            "look at."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "offset": {"type": "integer", "description": "Byte offset to start at."},
                "limit": {"type": "integer", "description": "Bytes to read."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "send_to_agent",
        "description": (
            "For a side question only (the harness says, in the message, when one is "
            "being asked). Passes what the person asked in that side question on to the "
            "work in progress, in their own words, at its next step -- the way a message "
            "they type reaches it -- with an optional short note of yours, labelled as "
            "yours. Use it when they asked for something to be done, changed or "
            "considered, rather than only for information. Outside a side question it "
            "sends nothing."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "note": {
                    "type": "string",
                    "description": (
                        "Optional, one or two sentences: context the side answer found "
                        "that the work in progress would want beside the person's words. "
                        "Not a rewrite of what they said; their words go as they are."
                    ),
                },
            },
        },
    },
    {
        "name": "write_file",
        "description": "Write text to a path in the workspace. Parent directories are created.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
    },
]



FELIX_FRESH_SHELL = (
    "Each call runs in a fresh shell: `cwd` carries between calls, nothing else does "
    "-- variables you export, files you source and shell options are gone by the next "
    "one."
)
"""`FRESH_SHELL` for a Felix workspace, which has no OpenFOAM environment to load."""

FELIX_ONLY = frozenset({"cad", "mesh_review"})
"""Withheld from a Felix study: the CAD desk and the reviewer build and judge OpenFOAM
meshes, and a Felix case needs a tagged `.vtu`.

`live_sim` is deliberately not one of them. What puts a tool in here is being tied to
OpenFOAM, and the live backend is tied to neither solver: it does not touch the
workspace, it writes its figures to the user's own machine, and a Felix study's
questions about a bluff body or a cavity are the same questions. Withholding it would
also make the backend selector `DECISIONS_LIVE.md` D2 argues for -- one case, two
backends, comparable -- unreachable from half the studies."""


def _felix_variant(tool: dict[str, Any]) -> dict[str, Any]:
    """One of `TOOLS` as a Felix study is offered it."""
    if tool["name"] == "bash":
        return {**tool, "description": tool["description"].replace(
            FRESH_SHELL, FELIX_FRESH_SHELL)}
    if tool["name"] == "job_start":
        return FELIX_JOB_START
    return tool


FELIX_JOB_START: dict[str, Any] = {
    "name": "job_start",
    "description": (
        "Start a long command detached and return a job id immediately. The job "
        "keeps running after your turn ends, and after this session closes. "
        f"{FELIX_FRESH_SHELL} "
        "Do not redirect stdout or stderr to a file: the detached job already "
        "captures both, and `job_check` can only stream what the job captures. "
        "Commands that pipe into `tee` or use `>`, `>>`, `2>&1` are refused. "
        "A solve is `felix run <case> --gpu G [--wall S]`: it uploads the case, runs "
        "it on one cloud GPU of type G (`felix gpus` lists them as JSON with "
        "`usd_per_hour`, for choosing and not for the user), billed per second while "
        "it runs. This job's log is its "
        "stderr: a `NOTE:` naming the solve, then the solver's lines as they are "
        "written -- `ERROR:`, `WARNING:` and `NOTE:` lines and one `step=` record per "
        "step. The results come back into `<case>/output/` (an earlier `output/` is "
        "moved to `output.previous/`), and stdout is the solve's final status as JSON "
        "(`state`, `gpu`, `billed_s`, `cost_usd`, `exit_code`, `error`). Exit 0: the "
        "solve succeeded; 1: it failed, was killed, or was refused by the service "
        "(one `ERROR:` line with the status, e.g. `402 allowance_exhausted`, "
        "`403 plan_limit` or `409 study_paused`); 2: refused "
        "here before anything was sent, with one `ERROR:` line -- a case whose "
        "`output.every` is 0 or unset (a solve writes snapshots so that it can be "
        "continued), one missing `case.yaml` or its mesh, or one holding a symlink. "
        "`--wall` caps the solve's wall time in seconds. `felix continue <case> --gpu "
        "G [--wall S]` points `io.yaml`'s `warm_start` at the newest snapshot and sets "
        "`nsteps` to the steps that remain, in place, and submits that. `job_kill` "
        "stops a solve on its GPU too, and what it wrote so far still comes back."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "cmd": {"type": "string"},
            "cwd": {
                "type": "string",
                "description": (
                    "Directory to run in. Defaults to this study's own "
                    "directory, which your briefing names."
                ),
            },
            "name": {"type": "string", "description": "A label for your own reference."},
            "kill_on": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Regexes matched against log lines. The first match terminates "
                    "the job and the matching line is reported back. Optional."
                ),
            },
            "stage": JOB_STAGE,
        },
        "required": ["cmd"],
    },
}
"""`job_start` in a Felix study: what `felix run` is, with none of the OpenFOAM
launch facts (ranks, collated files, the restart guard, the trapFpe banner) that
`_job_start` does not apply to it."""

FELIX_TOOLS: list[dict[str, Any]] = [
    _felix_variant(tool) for tool in TOOLS if tool["name"] not in FELIX_ONLY
]
"""What a Felix study is offered, sorted by name like `TOOLS` and the same object every
call, so the cache prefix does not move."""

CHECKPOINT_TOOL: dict[str, Any] = {
    "name": "checkpoint",
    "description": (
        "Put where the study stands in front of the person and wait for their answer. "
        "Only in structured mode, which the person chooses when they want to agree a "
        "plan and hear from you after each stage; in any other mode nothing is put to "
        "them and the result says so. The result says whether they approved, and "
        "carries their words when they asked for changes. In structured mode job_start "
        "calls are held until a checkpoint has been approved."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "stage": {
                "type": "string",
                "description": (
                    "What this checkpoint is about: plan, or a stage of the study "
                    "(geometry, preview, mesh, checkMesh, probe, solve, reconstruct, "
                    "render, animate, report)."
                ),
            },
            "summary": {
                "type": "string",
                "description": "What was done, or what is proposed, in plain words.",
            },
            "next": {
                "type": "string",
                "description": "What happens next if the person approves.",
            },
        },
        "required": ["stage", "summary", "next"],
    },
}
"""In every list, every mode (`tools_for`): a tool list that changed with `/mode` was a
mid-conversation change to what the thread's thinking blocks are bound to."""

IMPORT_STUDY_TOOL: dict[str, Any] = {
    "name": "import_study",
    "description": (
        "Bring an earlier study's files into this workspace. Every study starts on a "
        "fresh, empty workspace, so when the person refers to earlier work (\"continue "
        "from my tank study\", \"use the mesh from last time\") call this first. Without "
        "`study` it lists their earlier studies (id, date, title). With `study` it copies "
        "that study's files, or the file or folder at `path` in it, into "
        "<this study>/from-<id>/, each at its path relative to the earlier study's "
        "folder. The copy is as of that study's last checkpoint."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "study": {
                "type": "string",
                "description": "The earlier study's id, or words from its title. Leave out to list.",
            },
            "path": {
                "type": "string",
                "description": (
                    "A file or folder in the earlier study, relative to its folder "
                    "(e.g. case/constant/triSurface). Leave out for all of it."
                ),
            },
            "into": {
                "type": "string",
                "description": "Folder name to copy into, inside this study. Default from-<id>.",
            },
        },
    },
}
"""Hosted OpenFOAM studies only (`tools_for` withholds it without `ctx.earlier`)."""

TOOLS.append(IMPORT_STUDY_TOOL)
for _offered in (TOOLS, FELIX_TOOLS):
    # In place, so `TOOLS` and `FELIX_TOOLS` stay the objects `tools_for` hands back --
    # the same object every request -- and stay sorted by name.
    _offered.append(CHECKPOINT_TOOL)
    _offered.sort(key=lambda tool: tool["name"])
TOOL_NAMES = frozenset(tool["name"] for tool in TOOLS)


ToolResult = str | list[dict[str, Any]]
"""What a handler gives back: text, or content blocks when text cannot carry it."""


ECHO_MIN_BYTES = 2_000
"""Below this, the sentence explaining a repeat costs about what the repeat does."""


def _echo(ctx: ToolContext, body: str) -> str:
    """`body`, or a pointer to the call that already returned exactly these bytes."""
    if len(body) < ECHO_MIN_BYTES:
        return body
    import hashlib

    digest = hashlib.sha256(body.encode("utf-8", "replace")).hexdigest()
    first = ctx.echoes.get(digest)
    if first is None:
        ctx.echoes[digest] = ctx.calls
        return body
    head = body.strip().splitlines()[0][:120] if body.strip() else ""
    return (f"[identical, byte for byte, to what call #{first} returned — it is still "
            f"in this conversation, so it is not repeated here]\n{head}")


def _traced_size(result: ToolResult) -> int:
    """Roughly how much this result costs the next request, for the trace row.

    Cheap on purpose: it is read once per call and only when something is
    listening. A picture is counted as its own bytes rather than rendered, because
    `describe` base64s it and the number wanted here is what the transport carries.
    """
    if isinstance(result, str):
        return len(result)
    total = 0
    for block in result or ():
        if isinstance(block, dict):
            source = block.get("source") or {}
            total += len(block.get("text") or "") + len(source.get("data") or "")
    return total


def dispatch(ctx: ToolContext, name: str, tool_input: dict[str, Any],
             call_id: str | None = None) -> tuple[ToolResult, bool]:
    """Run one tool call. Returns (content, is_error).

    `call_id` is the model's own id for this call, passed through only so a trace
    row can be joined to the turn that asked for it. It is optional because the
    tool has no use for it: a trace with timings and no identity could say a tool
    took nine seconds and not which of the four calls in that turn it was.
    """
    ctx.calls += 1
    handler = _HANDLERS.get(name)
    if handler is None:
        return f"No such tool: {name}", True
    # Read the clock only when something is listening: the handlers below time
    # themselves off the same `time.monotonic`, and tests drive that with a fake.
    started = time.monotonic() if trace.on else 0.0
    ok, size = True, 0
    try:
        result = _handled(ctx, handler, tool_input)
        if trace.on:
            size = _traced_size(result)
        # Only text is collapsed, and only when it repeats exactly. An image is already
        # handled by the eviction policy, and an error is never worth collapsing --
        # the same failure twice is a fact about the run, not a duplicate.
        return (_echo(ctx, result) if isinstance(result, str) else result), False
    except BackendError as exc:
        ok = False
        return str(exc), True
    except Exception as exc:  # a harness bug is a fact the model should see
        ok = False
        return f"{type(exc).__name__}: {exc}", True
    finally:
        if trace.on:
            trace.event(
                "tool",
                tool=name,
                seconds=round(time.monotonic() - started, 3),
                cmd=str(tool_input.get("cmd") or tool_input.get("path") or "")[:200],
                tool_use_id=call_id,
                result={"ok": ok, "bytes": size},
            )


def _handled(ctx: ToolContext, handler: Callable[[ToolContext, dict[str, Any]], Any],
             tool_input: dict[str, Any]) -> Any:
    """Run `handler`, putting a `409 study_paused` to the person and running it again
    once the ceiling is raised (`ceiling.resolve`).

    Again from the top, because the pause is the service refusing before it did
    anything: a new sandbox, a model call or a GPU solve that never began. A pause
    left standing is raised as it came, and the model reads it as any failed call."""
    for _ in range(ceiling.MAX_RAISES_PER_CALL):
        try:
            return handler(ctx, tool_input)
        except BackendError as exc:
            if ceiling.paused(exc) is None or not ceiling.resolve(ctx, exc):
                raise
    return handler(ctx, tool_input)


# -- handlers ------------------------------------------------------------------


_ROOT_SEARCH = re.compile(
    r"(?:^|[;&|]\s*)(?:sudo\s+)?"
    r"(?:find\s+(?:-[A-Za-z]+\s+)*/(?=\s|$)"
    r"|grep\s+-[A-Za-z]*[rR][A-Za-z]*\s+(?:[^;&|]*\s)?/(?=\s|$)"
    r"|ls\s+-[A-Za-z]*R[A-Za-z]*\s+/(?=\s|$))"
)
"""A recursive search anchored at `/`, at the start of a command or just after a separator.

Anchored so that `find /work -name x` and `grep -r thing /work/.toolbox` are untouched:
only a walk of the whole disk matches. The separator alternative is what catches the
real case, which arrived as the third command of a one-line chain."""

ROOT_SEARCH_REFUSED = """refused: this would search the whole filesystem.

This workspace is not a container. It is the machine the person is sitting at, and `/`
is their own disk, so a search from there walks every file they have. It is not slow
the way a large mesh is slow: a study on 2026-11-22 ran `find / -name nozzle.py` as a
fallback, spent twenty-seven minutes inside it, and was killed before it answered
anything at all.

Nothing the toolbox ships needs finding. It is all in one directory:

    ls /work/.toolbox              every script, including the one you are after
    cat /work/.toolbox/README.md   what each of them is for

That is the search you wanted and it costs nothing. If you do need to look outside
`/work`, name the directory you mean rather than the root of the disk."""


def _root_search_refusal(cmd: str) -> str | None:
    """The refusal for a whole-disk search on a native workspace, or None.

    A guard rather than a line in `ENVIRONMENT.md`, and the difference was settled by
    testing rather than taste. The note was written first and does not work: a session
    looks for the script before it reads the file that says where the script is, so a
    correction sitting in that file never reaches the command that would have opened
    it. Given the original prompt on the branch carrying the note, a run still wrote
    `cd /work; ls .toolbox; find / -name nozzle.py -not -path "*/proc/*"`, with the
    `ls` already successful ahead of it. This lands at the moment of the mistake
    instead, and answers the question the search was asking.

    Native only. In the image `/` is a small sealed filesystem where the same search
    costs nothing and is sometimes the right move.
    """
    if os.environ.get("OPENREYNOLDS_LOCAL", "").strip().lower() != "native":
        return None
    return ROOT_SEARCH_REFUSED if _ROOT_SEARCH.search(cmd) else None


def _bash(ctx: ToolContext, args: dict[str, Any]) -> str:
    refusal = _root_search_refusal(args["cmd"])
    if refusal:
        # Before `exec`, deliberately. The cost of this command is paid the moment it
        # starts, so a note attached to its output arrives half an hour too late.
        return refusal
    asked = int(args.get("timeout_s") or 120)
    started = time.monotonic()
    result = ctx.backend.exec(_pipefail(args["cmd"]), cwd=args.get("cwd") or ctx.home,
                              timeout_s=asked)
    elapsed = time.monotonic() - started
    if getattr(result, "promoted", False) or getattr(result, "job_id", ""):
        # The command belongs to a job now, and nothing below applies to it: there is
        # no exit code to print, and the output is the job's log.
        return _promoted(ctx, args, result, asked=asked, window=elapsed)
    notes = []
    if elapsed >= SLOW_COMMAND_S:
        # A four-minute command and a two-second one read identically otherwise, so
        # the cost of what was just done is invisible to whoever chose to do it.
        notes.append(f"[took {elapsed:.0f}s]")
    mesher = _mesher_note(ctx, args)
    if mesher:
        notes.append(mesher.strip())
    ran_with = min(asked, EXEC_MAX_TIMEOUT_S)
    if asked > EXEC_MAX_TIMEOUT_S:
        # Say so rather than clamping quietly: a command cut off at a ceiling the
        # caller did not know about reads as a command that finished.
        notes.append(
            f"[timeout_s={asked} exceeds the {EXEC_MAX_TIMEOUT_S}s ceiling for a "
            f"synchronous command; it ran with {EXEC_MAX_TIMEOUT_S}s. job_start has "
            "no such limit.]"
        )
    if result.exit_code == -1:
        # The same trap one step further on: a command killed at its timeout reports
        # no status, and a bare "exit_code: -1" reads like a command that merely
        # produced nothing.
        notes.append(
            f"[exit_code -1 means no exit status was reported, which is what happens "
            f"when a command outruns its timeout_s (this one ran with {ran_with}s). "
            "job_start has no time limit.]"
        )
    sigpipe = _sigpipe_note(result.exit_code, args["cmd"])
    if sigpipe:
        notes.append(sigpipe)
    pause = ceiling.output_pause(ctx, args["cmd"], result.output or "")
    if pause.note:
        # A `felix run` refused at the study's ceiling answers in seconds, so it
        # usually finishes inside this window and never becomes a job: the question
        # has to be put to the person from the command's own output, or not at all.
        notes.append(pause.note)
    if getattr(result, "stderr", "").strip():
        # The workspace itself, not the command: a working directory that is gone, a
        # capture-sync that failed. Surfaced so a platform failure is legible as one
        # instead of reading like a command that merely produced nothing and being
        # retried into the same wall.
        notes.append(f"[workspace: {result.stderr.strip()[:300]}]")
    total = None
    if result.truncated and result.log_path:
        try:
            total = ctx.backend.stat(result.log_path).size
        except BackendError:
            total = None

    body, clipped = _clip(result.output, ctx.max_output)
    lines = [f"exit_code: {result.exit_code}"]
    lines.extend(notes)
    if result.truncated or clipped:
        lines.append(_truncation_marker(len(body.encode("utf-8")), total, result.log_path))
    lines.append("")
    lines.append(body)
    return "\n".join(lines)


def _promoted(ctx: ToolContext, args: dict[str, Any], result: Any, *, asked: int,
              window: float) -> str:
    """A `bash` whose command the workspace moved to a detached job, waited out.

    The caller asked for `asked` seconds and the workspace held the command for
    `window` of them before starting it again from scratch as job `result.job_id`
    (`ExecResult.promoted`). What the caller wanted was the command's result, so this
    follows the job for the rest of the time it asked for -- the same held wait a
    `job_check` with `wait_s` makes, ended by the same three things: the job ending,
    the time running out, the person writing or leaving -- and hands back the job's
    exit code and log as the command's own when the job ends in time. When it does
    not, the first line says so, `still running as job <id>`, and never `exit_code`.

    Measured before this (production, 2026-09-21, study 20260921-033019-e1b4): `bash
    sleep 240`, `sleep 200` and `sleep 180`, each with `timeout_s=300`, came back
    after the 120 s window as `exit_code: 0` with the service's note beneath it, and
    the model read three commands that had finished with no output. It polled the
    first job once, two seconds in, and none of them again; the rows stayed `running`
    for 46, 35 and 20 minutes, until the reaper read the exit codes off the store
    (fixed on the service's side by watching the job it makes -- `jobs.watch_job`).

    The job is recorded as the session's, the way `job_start` records one: a
    `job_check` on it continues the log from where this left off instead of sending
    it again, the jobs panel shows it, and a job handed back still running is polled
    by the watch loop, which wakes the model when it ends -- the poll that never
    happened above. The transport can fail between the promotion and the answer, and
    the promotion is the fact that must not be lost behind that: a status or a log
    that could not be read is a note, and the first line stands.
    """
    job_id = str(result.job_id)
    cwd = args.get("cwd") or ctx.home
    ctx.store.record_job(job_id, cmd=args["cmd"], name=None, cwd=cwd)
    _announce_jobs(ctx)
    budget = min(asked, EXEC_MAX_TIMEOUT_S)
    notes: list[str] = []
    if asked > EXEC_MAX_TIMEOUT_S:
        notes.append(
            f"[timeout_s={asked} exceeds the {EXEC_MAX_TIMEOUT_S}s ceiling for a "
            f"synchronous command; this call holds for {EXEC_MAX_TIMEOUT_S}s at most]"
        )
    if getattr(result, "stderr", "").strip():
        notes.append(f"[workspace: {result.stderr.strip()[:300]}]")
    mesher = _mesher_note(ctx, args)
    if mesher:
        # A snappyHexMesh that outran its window on a one-cell-thick mesh is the very
        # stall this note describes, so it is worth its round trip here too.
        notes.append(mesher.strip())

    status: JobStatus | None = None
    remaining = max(0.0, budget - window)
    waited = 0.0
    heard = left = False
    data, next_offset, eof = "", 0, False
    trouble = ""
    try:
        status = ctx.backend.job_status(job_id)
        if remaining > 0 and status.running:
            status, waited, heard, left = _hold(ctx, job_id, status, remaining)
        data, next_offset, eof = ctx.backend.job_tail(job_id, offset=0)
    except BackendError as exc:
        trouble = f"[the job could not be read just now: {exc}]"
    if status is not None:
        ctx.store.update_job(
            job_id,
            status=status.status,
            end_reason=status.end_reason,
            exit_code=status.exit_code,
            stopped_for=stop_code(getattr(status, "killed_by", None)),
            log_offset=next_offset,
        )
        _announce_jobs(ctx)

    first_run = (result.output or "").strip()
    output = data
    if first_run:
        # Two runs of one command: what the synchronous run printed before it was
        # moved, then the job's log from the start. Labelled, so the repeat of a
        # command's opening lines reads as what it is.
        output = (f"[what the command printed in its first run, before it was moved:]\n"
                  f"{first_run}\n[the job's log, from the start:]\n{data}")
    body, clipped = _clip(output, ctx.max_output)
    log_line = f"log: bytes 0–{next_offset}, eof={eof}"
    if clipped:
        log_line += (f" (this window clipped at {ctx.max_output} bytes; job_check from "
                     f"{len(body.encode('utf-8'))})")

    ended = status is not None and not status.running
    if ended:
        # The command's own result, arrived at the long way: the job's exit code where
        # the exit code goes, and the job's log where the output goes.
        first = (f"exit_code: {status.exit_code}" if status.exit_code is not None
                 else describe_job(status))
        lines = [first]
        if window + waited >= SLOW_COMMAND_S:
            lines.append(f"[took {window + waited:.0f}s]")
        lines.append(
            f"[moved to job {job_id} at {window:.0f}s: the command was still running "
            f"at the synchronous window, so the workspace started it again from the "
            f"start as a detached job, and this call waited {waited:.0f}s more for it. "
            f"The exit code and output here are the job's]"
        )
        lines.extend(notes)
        sigpipe = _sigpipe_note(status.exit_code, args["cmd"])
        if sigpipe:
            lines.append(sigpipe)
        if trouble:
            lines.append(trouble)
        if status.exit_code is not None:
            lines.append(describe_job(status))
        lines.append(log_line)
        lines.append("")
        lines.append(body)
        return "\n".join(lines)

    lines = [f"still running as job {job_id} (promoted after {window:.0f} s; "
             f"{waited:.0f} s waited)"]
    lines.append(
        f"[the command was still running at the synchronous window, so the workspace "
        f"started it again from the start as detached job {job_id}, and this call "
        f"followed the job for {waited:.0f}s of the {remaining:.0f}s left of its "
        f"timeout_s={asked}. It is running now: job_check {job_id} follows it (wait_s "
        f"holds the answer until it ends), and it is not a command to run again]"
    )
    lines.extend(notes)
    if left:
        lines.append(_left_note())
    elif heard:
        # Remembered from the wait rather than asked again: the question drains the
        # inbox, and a second asking would drop the one sentence that explains a wait
        # cut short. Not `_heard_note`'s usual "call this again" -- calling `bash`
        # again would run the command a third time.
        lines.append(_heard_note("job_check", "the command is still running as that job",
                                 then=f"follow it with job_check {job_id}"))
    if trouble:
        lines.append(trouble)
    if status is not None:
        lines.append(describe_job(status))
        lines.append(log_line)
    lines.append("")
    lines.append(body)
    return "\n".join(lines)


def _write_file(ctx: ToolContext, args: dict[str, Any]) -> str:
    data = args["content"].encode("utf-8")
    ctx.backend.put_file(args["path"], data)
    return f"wrote {len(data)} bytes to {args['path']}{_written_run_shape(args)}"


def _written_run_shape(args: dict[str, Any]) -> str:
    """How many times a `controlDict` just asked to be written to disk.

    `endTime` over `writeInterval` is the cheapest number in a study to get wrong: it
    is two tokens in a dictionary and it sets how much disk the run needs, how long a
    later `reconstructPar` walks -- that part is serial, however many ranks solved --
    and how much of the workspace the mirror has to carry home. A live run chose 900
    over 0.2, and the four and a half thousand write times that implies cost more in
    reconstruction than the eight extra ranks had saved in solving.

    Said here rather than at `job_start` because this is where the number is chosen,
    and here it costs nothing to say: the content is already in hand, so there is no
    round trip. Arithmetic on two declared values, not a forecast."""
    path = str(args.get("path") or "")
    if not path.endswith("system/controlDict"):
        return ""
    control = parse_control_dict(args.get("content") or "")
    end, every = control.get("endTime"), control.get("writeInterval")
    if end is None or not every:
        return ""
    span = end - (control.get("startTime") or 0.0)
    adjusts = bool(_ADJUST_DT.search(args.get("content") or ""))
    unit, count = _write_count(control, adjusts)
    if count is None:
        parts = [f"a write every {unit}"]
    elif control.get("writeControl") in _SIM_TIME_WRITES:
        parts = [f"endTime {end:g} / writeInterval {unit} = {count} write times"]
    else:
        parts = [f"endTime {end:g} / writeInterval {unit} of deltaT {control['deltaT']:g} "
                 f"= {count} write times"]
    step = control.get("deltaT")
    if step and not adjusts:
        # The number that actually sets what this run costs, and the one nobody
        # writes down. A live case chose endTime 300 at deltaT 0.005 -- sixty
        # thousand steps, two hours -- with its Courant number already at 0.69, so
        # there was no larger timestep to be had and no way to spend less once the
        # solve began. The write count was visible at this moment and the step
        # count was not, and it was the step count that decided.
        parts.append(f"deltaT {step:g} = {int(span / step)} steps at that timestep")
    return f" [{', '.join(parts)}]"


def _read_file(ctx: ToolContext, args: dict[str, Any]) -> str | list[dict[str, Any]]:
    path = args["path"]
    info = ctx.backend.stat(path, timeout=READ_TIMEOUT_S, max_attempts=READ_ATTEMPTS)
    if info.is_dir:
        listing = "\n".join(info.entries) if info.entries else "(empty)"
        return f"{path} — directory, {len(info.entries)} entries\n\n{listing}"

    # An image is always the picture, whatever window was asked for. Its bytes tell a
    # model nothing the picture's own line does not (format, dimensions, size), and GPT
    # fills in every optional argument: it read a 250 KB render with `offset: 0` and a
    # 48 KB limit and reported the plot "not visually inspected", and on prod
    # (2026-10-30) a `limit: 1000` read of a PNG sent NUL bytes into the transcript.
    media = images.media_type(path)
    if media is not None:
        return _read_image(ctx, path, info, media)

    offset = max(0, int(args.get("offset") or 0))
    limit = int(args.get("limit") or ctx.max_output)
    raw = ctx.backend.get_file(path, offset=offset, limit=limit,
                               timeout=READ_TIMEOUT_S, max_attempts=READ_ATTEMPTS)
    raw, size, moving = _read_again_if_it_moved(ctx, path, info.size, raw, offset, limit)
    text = raw.decode("utf-8", errors="replace")
    body, clipped = _clip(text, ctx.max_output)

    end = offset + len(raw)
    header = f"{path} — bytes {offset}–{end} of {size}"
    if clipped:
        header += f" (shown to {offset + len(body.encode('utf-8'))}; raise offset for more)"
    elif end < size:
        header += f"; {size - end} bytes remain past this window"
    return f"{header}{moving}\n\n{body}"


def _size_now(ctx: ToolContext, path: str) -> int | None:
    """What the path measures at this moment, or nothing if it cannot be asked.

    A file that vanished between the read and the check is a race worth surviving
    quietly: the bytes are in hand and they were real when they were fetched. Turning
    that into a failed tool call would trade a rare inaccuracy for a common one."""
    try:
        return ctx.backend.stat(path, timeout=READ_TIMEOUT_S,
                                max_attempts=READ_ATTEMPTS).size
    except Exception:  # noqa: BLE001 - a check that cannot run makes no claim
        return None


def _read_again_if_it_moved(ctx: ToolContext, path: str, size: int, raw: bytes,
                            offset: int, limit: int) -> tuple[bytes, int, str]:
    """Read once more when the file grew under the read, and say so if it is still growing.

    `_read_file` stats the path, asks for exactly that many bytes and is handed exactly
    that many, so the short-read guard that covers pictures -- `len(data) < info.size`
    in `_read_image` -- cannot fire on anything else. A `postProcessing` forces file, a
    `.dat`, a `.csv` or a solver log read while OpenFOAM is still appending to it comes
    back agreeing with itself all the way up, and a file cut short is a number the model
    will happily average (F-64). Images were given their own answer after a half-written
    PNG ended two sessions -- `images.incomplete` refuses one with no end marker -- and
    the text that the conclusions are actually drawn from had nothing.

    A second stat is the whole check. If the size moved, the writer was mid-flight while
    the bytes were being fetched, and one more read usually lands on a finished file; it
    costs one round trip on a path that already makes several. If the size is still
    moving after that, no number of reads will settle it, so what comes back says which
    of the two it is rather than looking whole either way.
    """
    grown = _size_now(ctx, path)
    if grown is None or grown == size:
        return raw, size, ""
    raw = ctx.backend.get_file(path, offset=offset, limit=limit,
                               timeout=READ_TIMEOUT_S, max_attempts=READ_ATTEMPTS)
    settled = _size_now(ctx, path)
    if settled is None or settled == grown:
        return raw, grown if settled is None else settled, ""
    return raw, settled, (
        f"\nStill being written: {size} bytes when it was measured, {grown} after the "
        f"first read, {settled} after the second. What follows is a snapshot of a file "
        "something is still appending to, so it may stop part-way through a line or a "
        "record; the path read again once the writer has finished gives the whole of it."
    )


def _read_image(ctx: ToolContext, path: str, info: Any, media: str) -> str | list[dict[str, Any]]:
    """Hand back a render as a picture rather than as a description of one.

    An oversized one is reported as a size, not silently dropped: a picture that never
    arrives and a picture of nothing look identical from the inside.
    """
    if info.size > images.MAX_ATTACH_BYTES:
        return (
            f"{path} — {media}, {info.size} bytes. Images are returned as pictures up "
            f"to {images.MAX_ATTACH_BYTES} bytes; this one is larger, so only its size "
            "is reported here."
        )
    # Ask for the whole thing by name. A backend answering an unbounded read with its
    # own page size is the normal case, and a picture cut off at that boundary is not
    # a smaller picture -- it is a corrupt one that still passes every check here.
    data = ctx.backend.get_file(path, limit=info.size, timeout=READ_TIMEOUT_S,
                                max_attempts=READ_ATTEMPTS)
    if len(data) < info.size:
        return (
            f"{path} — {media}, {info.size} bytes, but only {len(data)} came back. "
            "A part of an image is not a smaller image, so it is not attached."
        )
    # The check above catches a read the transport cut short. This one catches a file
    # that was whole when it was measured and half-written when it was made: a figure
    # read back while matplotlib is still saving it stats at its current size, reads
    # back exactly that many bytes, and agrees with itself all the way to the API,
    # which refuses it with a 400 and ends the session. images.incomplete carries the
    # incident. Saying so as text is strictly better than attaching it: the model finds
    # out the picture is not ready and can simply look again.
    why = images.incomplete(data, media)
    if why is not None:
        return (
            f"{path} — {media}, {len(data)} bytes, but not a whole image: {why}. "
            "Nothing is attached, because a partial image is refused by the model API "
            "rather than shown. If something is still writing this file, wait for it "
            "to finish and read the path again."
        )
    if ctx.on_render is not None:
        try:
            ctx.on_render(path)
        except Exception:  # noqa: BLE001 - a nudge may not cost the model its picture
            pass
    shape = images.dimensions(data)
    described = f"{shape[0]}x{shape[1]} " if shape else ""
    # Scaled for transport only. The description keeps the real dimensions and the real
    # size, so what the model is told about the file stays true to the file on disk.
    sent = images.downscale(data, media)
    note = "" if sent is data else f", sent at {images.ATTACH_MAX_EDGE}px"
    return [
        images.attachment(sent, media),
        {"type": "text", "text": f"{path} — {described}{media}, {len(data)} bytes{note}"},
    ]


def _pipefail(cmd: str) -> str:
    """`cmd` with `set -o pipefail` ahead of it, when it has a pipe in it.

    Without it a pipeline's status is its last stage's, and `blockMesh | tail -40`
    returned exit_code 0 from a FOAM FATAL ERROR because `tail` succeeded (#48). The
    model read the text that time and recovered; nothing that trusts the exit code
    would have. Both workspaces hand commands to `bash -lc`. A command without a pipe
    goes as written."""
    if not _PIPE.search(cmd):
        return cmd
    return f"set -o pipefail\n{cmd}"


_PIPE = re.compile(r"(?<!\|)\|(?!\|)")
"""A `|` or `|&` that is not half of `||`."""

SIGPIPE_EXIT = 141
"""128 + SIGPIPE: what `pipefail` makes of `grep ... | head` when `head` stops reading
first and `grep` is killed for writing on."""


def _sigpipe_note(exit_code: int | None, cmd: str) -> str:
    """What a 141 from a piped command is, where its exit code is shown.

    The same thing happens inside a condition, where nothing shows it:
    `if cat log | grep -q OK` takes the else branch when `grep -q` stops reading a
    long log first. `FRESH_SHELL` states that for the model ahead of time."""
    if exit_code != SIGPIPE_EXIT or not _PIPE.search(cmd):
        return ""
    return (f"[exit_code {SIGPIPE_EXIT} is SIGPIPE: piped commands run with "
            "`set -o pipefail`, and a stage was cut off when the one after it stopped "
            "reading (as `head` and `grep -q` do).]")


def _stdio_redirected(cmd: str) -> bool:
    """Whether `cmd` hides stdout/stderr from the job capture that `job_check` reads.

    Measured: `interFoam > log.interFoam 2>&1` completed with a 310 KB log on disk
    while `job_check` reported `log_size=0` (C-03, C-07, C-08)."""
    if re.search(r"(?:^|[\s;|&])(?:>>?|2>>?|&>)\s", cmd):
        return True
    if "2>&1" in cmd or ">&2" in cmd:
        return True
    if re.search(r"\|\s*tee\b", cmd):
        return True
    return False


def _job_start(ctx: ToolContext, args: dict[str, Any]) -> str:
    felix = getattr(ctx, "solver", solvers.OPENFOAM) == solvers.FELIX
    # The restart guard, the trapFpe check and the launch notes read OpenFOAM cases
    # (controlDict, time directories, a mesher's dictionaries); a Felix solve has none.
    refusal = None if felix else _restart_guard(ctx, args)
    if refusal:
        return refusal
    cmd = args["cmd"]
    if _stdio_redirected(cmd):
        return (
            "not started: this command redirects stdout/stderr (or pipes into tee). "
            "The detached job already captures both; `job_check` can only stream "
            "what the job captures. Drop the redirect and call again."
        )
    trapfpe_banner = "trapFpe: Floating point exception trapping enabled"
    for pattern in args.get("kill_on") or []:
        if felix:
            try:
                re.compile(pattern)
            except re.error as exc:
                return f"not started: invalid kill_on regex {pattern!r}: {exc}"
            continue
        try:
            matches_banner = re.search(pattern, trapfpe_banner)
        except re.error as exc:
            return f"not started: invalid kill_on regex {pattern!r}: {exc}"
        if matches_banner:
            return (
                f"not started: kill_on regex {pattern!r} also matches OpenFOAM's harmless "
                f"startup line `{trapfpe_banner}`. Anchor or narrow the regex so the job "
                "is killed only by an actual crash line."
            )
    job_id = ctx.backend.job_start(
        _pipefail(cmd),
        cwd=args.get("cwd") or ctx.home,
        name=args.get("name"),
        kill_on=args.get("kill_on") or None,
    )
    ctx.store.record_job(
        job_id, cmd=args["cmd"], name=args.get("name"), cwd=args.get("cwd") or ctx.home
    )
    _announce_jobs(ctx)
    label = f" ({args['name']})" if args.get("name") else ""
    if felix:
        return f"started job {job_id}{label}"
    return f"started job {job_id}{label}{_solve_shape(ctx, args)}{_mesher_note(ctx, args)}"


_TIME_DIR = re.compile(r"/(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)/?$")
"""A time directory's name at the end of a path: `0.8`, `100`, `1e-05`. Anything else
under a case or a `processors*` directory -- `constant`, `system`, `log.x` -- is not."""


def _written_times(ctx: ToolContext, case: str) -> list[float]:
    """The time steps a case already holds on disk, decomposed or not.

    One `ls` covers the three places OpenFOAM writes them: the case itself, one
    `processorN/` per rank (the default decomposed layout) and `processorsN/` (the
    collated layout, one directory for all ranks). An unreadable case -- no directory,
    a workspace that did not answer -- yields no times, and the guard that reads this
    then does not fire: a guard on bad information would refuse first launches."""
    listing = (
        f"ls -d {shlex.quote(case)}/[0-9]* {shlex.quote(case)}/processor*/[0-9]* "
        f"{shlex.quote(case)}/processors*/[0-9]* 2>/dev/null"
    )
    try:
        out = ctx.backend.exec(listing, timeout_s=30).output or ""
    except Exception:  # noqa: BLE001 - not knowing is not a reason to refuse
        return []
    times: set[float] = set()
    for line in out.splitlines():
        found = _TIME_DIR.search(line.strip())
        if found:
            try:
                times.add(float(found.group(1)))
            except ValueError:
                continue
    return sorted(times)


def _restart_guard(ctx: ToolContext, args: dict[str, Any]) -> str:
    """Refuse a solver launch that would write over a transient's results.

    The loss this stops, measured: a 2D transient had run 22 minutes to t=0.8 when
    the person asked for a gif. The agent raised `endTime`, tightened `writeInterval`
    and relaunched the same command in the same directory -- and the controlDict said
    `startFrom startTime`, so pimpleFoam began again at t=0 and rewrote the
    `processors4/` time directories it had spent those minutes on (study
    20260920-161908-c7ef). Nothing in the harness said a word.

    The rule is the smallest one that catches it: a solving command, a case that
    already holds time steps later than `startTime`, and a controlDict whose
    `startFrom` is not `latestTime` (`startTime` is OpenFOAM's usual choice, and an
    absent entry is refused too, because the dictionary does not parse without one).
    The refusal names the times at stake and the two honest ways forward; a launch that
    truly means to start over says `overwrite=true`. Meshers, post-processing, and the
    first launch of a case (no times yet) are never touched."""
    if args.get("overwrite"):
        return ""
    cmd = args.get("cmd") or ""
    if phase_from_cmd(cmd)[0] != "solving":
        return ""
    case = case_dir_from_cmd(cmd, args.get("cwd") or ctx.home)
    try:
        text = ctx.backend.get_file(f"{case}/system/controlDict").decode("utf-8", "replace")
    except Exception:  # noqa: BLE001 - no controlDict: the solver will say so itself
        return ""
    control = parse_control_dict(text)
    if control.get("startFrom") == "latestTime":
        return ""
    start = control.get("startTime") or 0.0
    later = [t for t in _written_times(ctx, case) if t > start]
    if not later:
        return ""
    return (
        f"not started: {case} already holds {len(later)} written time step(s), from "
        f"{later[0]:g} to {later[-1]:g}, and its controlDict says startFrom "
        f"{control.get('startFrom') or 'startTime'} (startTime {start:g}). This launch would "
        "start the solve again from there and write over them. To carry the run on from "
        f"t={later[-1]:g} -- more time, a different writeInterval -- set `startFrom "
        "latestTime;` in system/controlDict and start again (every write so far is kept). "
        "To start over on purpose, call job_start with overwrite=true, or copy the case to "
        "a new directory first so the finished results stay where they are."
    )


_EMPTY_PATCH = re.compile(r"^\s*type\s+empty\s*;", re.M)

_ADJUST_DT = re.compile(r"^\s*adjustTimeStep\s+(yes|on|true)\s*;", re.M | re.I)
"""Whether the solver sets its own timestep. When it does, `deltaT` is only where it
starts and a step count derived from it is a number about nothing -- a live case
wrote deltaT 0.001 under `maxCo 0.8`, and the 200,000 steps that implies was never
going to happen."""

_SIM_TIME_WRITES = frozenset({"runTime", "adjustableRunTime", "adjustable"})
_WALL_CLOCK_WRITES = frozenset({"clockTime", "cpuTime"})


def _write_count(control: dict[str, Any], adjusts_dt: bool) -> tuple[str, int | None]:
    """What `writeInterval` counts, in words, and how many writes it implies over the
    run -- None when that is not arithmetic on the dictionary.

    `writeInterval` is in the unit `writeControl` names, and OpenFOAM's default is
    `timeStep`. Divided into `endTime` as if it were always seconds, the cavity
    tutorial (deltaT 0.005, a write every 20 steps, 5 writes) was announced as "0 write
    times". Steps are only countable at a fixed timestep, and `clockTime` / `cpuTime`
    count the machine's seconds, not the flow's: neither gets a number."""
    every = control["writeInterval"]
    mode = control.get("writeControl") or "timeStep"
    span = control["endTime"] - (control.get("startTime") or 0.0)
    if mode == "timeStep":
        step = control.get("deltaT")
        count = None if adjusts_dt or not step else int(span / step / every + 1e-6)
        return f"{every:g} time steps", count
    if mode in _SIM_TIME_WRITES:
        return f"{every:g}", int(span / every + 1e-6)
    if mode in _WALL_CLOCK_WRITES:
        return f"{every:g} s of {mode}", None
    return f"{every:g} ({mode})", None


def _is_two_dimensional(ctx: ToolContext, case: str) -> bool:
    """Whether the case's mesh has an `empty` patch, i.e. is one cell thick.

    Read from `constant/polyMesh/boundary` rather than the blockMeshDict, because it
    is what the mesh actually is rather than what a dictionary asked for."""
    try:
        head = ctx.backend.get_file(f"{case}/constant/polyMesh/boundary", limit=8000)
    except Exception:  # noqa: BLE001 - no mesh yet is not a failed launch
        return False
    return bool(_EMPTY_PATCH.search(head.decode("utf-8", "replace")))


def _mesher_shape(ctx: ToolContext, cmd: str, case: str) -> str:
    """What `snappyHexMesh` is about to be asked to do on a one-cell-thick mesh.

    snappy is a three-dimensional mesher. Its snapping phase works by displacing
    points onto the surface and checking mesh quality after each move; in a case
    with an `empty` patch the third direction is pinned, so the displacement it
    wants is the displacement it may not make. It does not fail -- it scales the
    displacement back and tries again, over every cell, indefinitely.

    Observed on this workspace: a 245,805-cell 2D case where the snapping phase
    attracted 0 of 16,896 points to a feature edge, a feature point, or the nearest
    surface, and was still moving the mesh forty minutes later. The agent watching
    it read the phase wrong -- it blamed smoothing, which the log timed at 0.52 s --
    and let it run. So say which phase costs what, at the moment the job starts,
    while it is still cheap to choose the other mesher."""
    if "snappyHexMesh" not in cmd or not _is_two_dimensional(ctx, case):
        return ""
    return (
        " [this mesh has an empty patch, so it is one cell thick. snappyHexMesh is a "
        "3D mesher: in a pinned direction it scales its displacement back and retries "
        "rather than failing, so it stalls instead of stopping. blockMesh and cfMesh's "
        "cartesian2DMesh mesh 2D directly]"
    )


def _mesher_note(ctx: ToolContext, args: dict[str, Any]) -> str:
    """The mesher warning, for whichever tool launched it."""
    cmd = args.get("cmd") or ""
    return _mesher_shape(ctx, cmd, case_dir_from_cmd(cmd, args.get("cwd") or ctx.home))


def _solve_shape(ctx: ToolContext, args: dict[str, Any]) -> str:
    """What the solve that was just started is set to do, read back from its case.

    The same argument as the `[took Ns]` note on `bash`: a run that ends in ninety
    seconds and one that ends in nine hours read identically at the moment they are
    launched, and the choice that separates them was made several turns earlier in a
    file nobody looked at again. `endTime` and `writeInterval` are the two numbers
    that decide it, and the count of writes they imply is arithmetic on them rather
    than a guess about the future -- the bar's estimates stay with the bar
    (`progress.Tracker.facts_for_wake`), which sends the model facts and no forecast.

    Silent whenever it has nothing certain to say: not a solver, no controlDict, no
    `endTime` to speak of. A note that appears only sometimes is a note worth reading.
    """
    cmd = args.get("cmd") or ""
    phase, executable = phase_from_cmd(cmd)
    if phase != "solving":
        return ""
    # A steady solver's residuals on an unsteady flow level off and stay there, and a
    # model not told to expect that read the plateau as a failed run in four studies
    # of five (`convergence`). Said at the launch, because the residuals are the next
    # thing it reads; said for steady solvers only, because a transient's per-step
    # residuals do not have this shape.
    steady = f" [{convergence.STEADY_LAUNCH_NOTE}]" if convergence.is_steady_solver(executable) else ""
    case = case_dir_from_cmd(cmd, args.get("cwd") or ctx.home)
    try:
        text = ctx.backend.get_file(f"{case}/system/controlDict").decode("utf-8", "replace")
    except Exception:  # noqa: BLE001 - a missing dict is not a failed launch
        return steady
    control = parse_control_dict(text)
    parts = []
    end, every = control.get("endTime"), control.get("writeInterval")
    if end is not None:
        parts.append(f"endTime {end:g}")
        if every:
            unit, count = _write_count(control, bool(_ADJUST_DT.search(text)))
            parts.append(f"writeInterval {unit}" + (f" ({count} write times)" if count is not None else ""))
        step = control.get("deltaT")
        if step and not _ADJUST_DT.search(text):
            # Said here as well as at the `write_file` that chose it, because a
            # dictionary is as often written by a `bash` heredoc, and this reads the
            # file that is actually on disk rather than the one that went past.
            span = end - (control.get("startTime") or 0.0)
            parts.append(f"deltaT {step:g} ({int(span / step)} steps at that timestep)")
    # The two entries that decide whether a transient's results survive the NEXT
    # launch, said at this one while they are still cheap to change: `startFrom
    # latestTime` is what lets a run be carried on, and `purgeWrite N` throws away all
    # but the last N writes as it goes -- a gif made from the "written" times finds N
    # of them.
    if control.get("startFrom"):
        parts.append(f"startFrom {control['startFrom']}")
    purge = control.get("purgeWrite")
    if purge:
        parts.append(f"purgeWrite {purge} (only the last {purge} write times are kept on disk)")
    parts.append(_load_per_rank(ctx, cmd, case))
    parts.append(_study_age(ctx))
    shape = f" [{', '.join(p for p in parts if p)}]" if any(parts) else ""
    return shape + steady


def _study_age(ctx: ToolContext) -> str:
    """How long this study has taken so far. A fact, and the only one about the
    thing the person is actually waiting on. Said at the moment a long run is
    committed to, because that is when spending more of it is chosen."""
    minutes = (time.monotonic() - ctx.started) / 60.0
    if minutes < 1:
        return ""
    return f"this study is {minutes:.0f} min old so far"


_NCELLS = re.compile(r"nCells:\s*(\d+)")


def _cell_count(ctx: ToolContext, case: str) -> int:
    """The mesh's cell count, from the header `blockMesh` and `snappyHexMesh` write.

    `constant/polyMesh/owner` carries it in a `note` line just past the banner --
    around byte 690, and further on a build whose architecture string is longer -- so
    two kilobytes covers it with room to spare and still costs one small read rather
    than a parse of the mesh."""
    try:
        head = ctx.backend.get_file(f"{case}/constant/polyMesh/owner", limit=2000)
    except Exception:  # noqa: BLE001 - no mesh yet is not a failed launch
        return 0
    found = _NCELLS.search(head.decode("utf-8", "replace"))
    return int(found.group(1)) if found else 0


def _load_per_rank(ctx: ToolContext, cmd: str, case: str) -> str:
    """How much mesh each rank is carrying.

    Cells per rank is the number this decision turns on, and it is the one nobody
    has. Reporting cores instead invites an all-or-nothing reading: a live run saw
    "32 cores" against a 20,650-cell mesh, judged -- correctly -- that thirty-two
    ranks would spend more on halo exchange than they saved, and concluded from that
    that it should run on one. The choice was never between 1 and 32.

    So say what each rank would hold, and let the arithmetic be visible. Silent when
    the mesh has not been built yet, or when the machine has one core and there is no
    choice to describe."""
    cores = _core_count(ctx)
    if cores <= 1:
        return ""
    ranks = _ranks_in(cmd)
    cells = _cell_count(ctx, case)
    machine = _machine_line(ctx, ranks)
    if not cells:
        return f"{ranks} rank(s), {machine}"
    return f"{cells} cells on {ranks} rank(s) = {cells // ranks} each; {machine}"


def _machine_line(ctx: ToolContext, ranks: int) -> str:
    """Threads and cores, told apart.

    `nproc` counts hardware threads, and the sentence "8 cores on this machine" was
    built on it. On a machine with two threads a core that sentence is wrong by half,
    and it cost a launch: told 8 cores, an agent decomposed for 6 ranks and Open MPI
    refused the run -- "not enough slots" -- because its default slot count is the
    PHYSICAL cores, four (study 20260920-161908-c7ef, c7i.2xlarge). The agent then
    re-decomposed for 4. So both numbers are said, and what MPI will accept without
    being told otherwise; the extra ranks a thread would add are named for what they
    are, because a CFD solve is bound by memory bandwidth and two ranks on one core
    share it.

    The refusal is not universal, and the sentence says `usually` for that reason.
    Open MPI's slot count comes from the topology it detects, and a cgroup CPU quota
    is not part of that topology: inside a container `nproc` reports the quota while
    Open MPI still sees the host's cores. Measured twice on this corpus, `mpirun -np
    12` ran unrefused on a container whose `nproc` answered 4 (study
    20260830-164816-eee0's own 12-way run, and twelve foreign ranks sharing the
    container in 20260830-032052-6fe9). Both observations hold; which one applies
    depends on whether the cores reported here are the machine's or a quota's. The
    bandwidth point survives either way, and is the reason the number is worth
    saying at all."""
    threads = ctx.cores or 0
    physical = ctx.physical_cores or 0
    if physical and physical < threads:
        line = (f"{threads} hardware threads = {physical} physical cores on this machine; "
                f"mpirun usually accepts up to {physical} ranks as it is (more has needed "
                "--use-hwthread-cpus on a bare machine, though a container's quota is not "
                "what Open MPI counts; ranks that share a core gain little in CFD)")
        if ranks > physical:
            line += f" -- {ranks} ranks is more than the {physical} cores"
        return line
    return f"{threads} cores on this machine"


_MPIRUN_NP = re.compile(r"\bmpirun\b[^|;&]*?-np\s+(\d+)")


def _ranks_in(cmd: str) -> int:
    """How many ranks the command asked for. One, unless `mpirun -np N` says otherwise."""
    found = _MPIRUN_NP.search(cmd)
    return int(found.group(1)) if found else 1


CORES_PROBE = (
    "nproc; lscpu -p=CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -u | wc -l"
)
"""Two numbers in one round trip: hardware threads, then distinct (core, socket) pairs
from lscpu -- the physical cores. The second is 0 where lscpu is missing or refuses."""


def _core_count(ctx: ToolContext) -> int:
    """What `nproc` says, asked once per session, with the physical core count beside it.

    The count is a property of the container and does not change under us, so paying
    a round trip for it on every launch would be paying repeatedly for the same
    answer. Zero means it could not be established, and nothing is said. Returns the
    thread count (what `nproc` has always meant here); `ctx.physical_cores` holds the
    other number for `_machine_line`."""
    if ctx.cores is None:
        try:
            result = ctx.backend.exec(CORES_PROBE, timeout_s=30)
            fields = (result.output or "").split()
            ctx.cores = int(fields[0])
            ctx.physical_cores = int(fields[1]) if len(fields) > 1 and fields[1].isdigit() else 0
        except Exception:  # noqa: BLE001 - not knowing is not a failed launch
            ctx.cores = 0
            ctx.physical_cores = 0
    return ctx.cores


def _job_check(ctx: ToolContext, args: dict[str, Any]) -> str:
    job_id = args["job_id"]
    record = ctx.store.session.jobs.get(job_id)
    offset = args.get("log_offset")
    offset = int(offset) if offset is not None else (record.log_offset if record else 0)

    status = ctx.backend.job_status(job_id)
    asked_wait = int(args.get("wait_s") or 0)
    wait_s = min(asked_wait, JOB_WAIT_MAX_S)
    waited_note = ""
    if wait_s > 0 and status.running:
        status, waited, heard, left = _hold(ctx, job_id, status, wait_s, disk=True)
        waited_note = f"[waited {waited:.0f}s]"
        if asked_wait > JOB_WAIT_MAX_S:
            waited_note += (
                f" [wait_s={asked_wait} exceeds the {JOB_WAIT_MAX_S}s ceiling for "
                "one call; waiting again is free]"
            )
        if left:
            waited_note += " " + _left_note()
        elif heard:
            # Remembered from the loop rather than asked again here: the question
            # drains the inbox, so a second asking would find it empty and drop the
            # one sentence that explains a wait of 0 s.
            waited_note += " " + _heard_note("job_check", "the job is still running")
    data, next_offset, eof = ctx.backend.job_tail(job_id, offset=offset)
    ctx.store.update_job(
        job_id,
        status=status.status,
        end_reason=status.end_reason,
        exit_code=status.exit_code,
        stopped_for=stop_code(getattr(status, "killed_by", None)),
        log_offset=next_offset,
    )
    _announce_jobs(ctx)

    body, clipped = _clip(data, ctx.max_output)
    header = describe_job(status)
    if waited_note:
        header += " " + waited_note
    if status.running and status.disk_note:
        header += "\n[disk] " + status.disk_note
        disknote.mark(status)
    header += _running_on(ctx, record, status)
    if record is not None:
        sigpipe = _sigpipe_note(status.exit_code, record.cmd)
        if sigpipe:
            header += "\n" + sigpipe
        facts = felix_job_facts(ctx.backend, record.cmd, job_id, status.log_size)
        felix = felix_job_summary(ctx.backend, record.cmd, record.cwd or ctx.home,
                                  job_id, status.log_size, facts=facts)
        if felix:
            header += "\n" + "\n".join(felix)
            pause = ceiling.handle_finished_felix_job(ctx, record, status, facts)
            if pause.note:
                header += "\n" + pause.note
    header += f"\nlog: bytes {offset}–{next_offset}, eof={eof}"
    if clipped:
        header += f" (this window clipped at {ctx.max_output} bytes; call again from {offset + len(body.encode('utf-8'))})"
    return f"{header}\n\n{body}" if body else header


def _hold(ctx: ToolContext, job_id: str, status: JobStatus,
          wait_s: float, disk: bool = False) -> tuple[JobStatus, float, bool, bool]:
    """Watch a running job until it ends, `wait_s` runs out, or the person writes or
    leaves. Returns the last status read, the seconds spent, and those two answers.

    The one waiting loop behind a held `job_check` and a `bash` whose command became a
    job (`_promoted`): the job is looked at every `JOB_WAIT_POLL_S`, and before each
    pause the person is asked after. `_heard` drains the inbox, which is also how the
    loop learns of a `/exit`; asked second, the leaving question sees one the drain
    has just met. Both are handed back rather than asked again by the caller, because
    the question drains the inbox and a second asking would find it empty -- and drop
    the one sentence that explains a wait of 0 s. Leaving wins the caller's note:
    words typed in the same breath as End ride with the result, but are not answered.
    """
    began = time.monotonic()
    heard = left = False
    looked = began
    # With `disk`, a disk filling under the job (`disknote`) ends the wait, as the
    # person writing does: the agent may have to change the run before the disk is
    # full. Only `job_check` asks, because it is the caller that shows the note.
    while (status.running and not (disk and disknote.is_news(status))
           and time.monotonic() - began < wait_s):
        heard = _heard(ctx)
        left = _leaving(ctx)
        if heard or left:
            break
        # The person is asked after every `INPUT_POLL_S`, the job only every
        # `JOB_WAIT_POLL_S`: asking the loop costs nothing but a queue read, and a
        # status is a round trip to the workspace. They used to be asked together,
        # every five seconds -- now that nothing answers a message for the agent while
        # it waits (the front desk is gone, and `/btw` is a side question that never
        # reaches this thread), the seconds between a message and the agent reading it
        # are the whole of the reply time, and a second is the price of a queue read.
        remaining = wait_s - (time.monotonic() - began)
        until_look = JOB_WAIT_POLL_S - (time.monotonic() - looked)
        time.sleep(max(0.0, min(INPUT_POLL_S, until_look, remaining)))
        if time.monotonic() - looked >= JOB_WAIT_POLL_S:
            status = ctx.backend.job_status(job_id)
            looked = time.monotonic()
    return status, time.monotonic() - began, heard, left


def _running_on(ctx: ToolContext, record: Any, status: JobStatus) -> str:
    """How much of the machine a still-running solve is using.

    `_solve_shape` says this once, at launch, and a launch is a bad moment to hear
    it: nothing has been spent yet and the number is abstract. A `job_check` is the
    other moment -- the solve is real, the wait is being paid for, and killing it and
    starting again is still cheaper than finishing. So the fact is repeated where the
    decision is, and only while it can still be acted on.

    Reads the command off the job record rather than the workspace, so it costs
    nothing. Silent for a finished job (there is nothing to change), for anything
    that is not a solver, and when the core count could not be established."""
    if not status.running or record is None:
        return ""
    cmd = getattr(record, "cmd", "") or ""
    if phase_from_cmd(cmd)[0] != "solving" or is_felix_solve(cmd):
        # A Felix solve runs on a cloud GPU: the workspace's cores are not its cost.
        return ""
    load = _load_per_rank(ctx, cmd, case_dir_from_cmd(cmd, getattr(record, "cwd", "") or ctx.home))
    return f"\n{load}" if load else ""


def _job_kill(ctx: ToolContext, args: dict[str, Any]) -> str:
    status = ctx.backend.job_kill(args["job_id"])
    ctx.store.update_job(
        args["job_id"], status=status.status, end_reason=status.end_reason,
        stopped_for=stop_code(getattr(status, "killed_by", None)),
    )
    _announce_jobs(ctx)
    return describe_job(status)


def _fetch(ctx: ToolContext, args: dict[str, Any]) -> str:
    paths = list(args["paths"])
    from .browse import fetch_dated

    # Dated as the mirror dates its copies, which it then takes as current (ui#184).
    written, missed = fetch_dated(ctx.backend, paths, ctx.store.fetch_dir())
    unplaced = (
        f"\n{len(missed)} file(s) came back but could not be put in place: "
        + ", ".join(path.name for path in missed[:10])
        if missed else ""
    )
    if not written:
        return "nothing was copied out" + unplaced
    if ctx.on_fetch:
        ctx.on_fetch(written)
    listing = "\n".join(f"  {p}" for p in written)
    return f"copied {len(written)} file(s) to the user's machine:\n{listing}{unplaced}"


GEOMETRY_SUFFIXES = (".step", ".stp", ".iges", ".igs")
"""What the `geometry` property may name. B-rep, and nothing else: a `.stl` is
triangles somebody already chose the size of, and the desk's whole first act on an
imported file is choosing that size against the flow."""

GEOMETRY_PROBE_BYTES = 1
"""How much of the file is read to find out whether it can be read at all. The
question is whether the volume will hand the bytes over, not what is in them."""


def refuse_input(backend: Any, path: str, brep: bool = False) -> str | None:
    """Why this path cannot be handed over, or None to go ahead.

    Asked here rather than inside the desk, and before the desk is started, because
    everything the desk does costs model time: a path with a typo in it discovered on
    step nine is a refusal that took nine steps and a bill to write. This one costs a
    `stat` and one byte.

    **`brep` is about what is being asked for, not about what the file is.** A
    `geometry` is "this is the part, prepare it", and a drawing cannot be that, so the
    suffix list applies. An `input` is "here is something to work from", and nothing
    about a PNG, a CSV of coordinates or a spec sheet makes it unusable -- the desk
    opens it with a cell and finds out. A whitelist there would be the harness deciding
    which kinds of work are possible, which is how a floorplan could not be handed over
    at all.

    The one byte is not a read of the file. It asks whether the volume will hand bytes
    over, which a `stat` does not answer.
    """
    root = getattr(backend, "workspace_root", WORKSPACE_ROOT).rstrip("/")
    what = "geometry file" if brep else "file"
    if not path.startswith("/"):
        return (f"{path} is not an absolute path; the {what} is named by its "
                f"full path on the workspace, under {root}/")
    if not (path == root or path.startswith(root + "/")):
        return (f"{path} is not under {root}/, which is the only filesystem this "
                "session can reach; there is no upload from your machine here")
    suffix = path[path.rfind("."):].lower() if "." in path.rsplit("/", 1)[-1] else ""
    if brep and suffix not in GEOMETRY_SUFFIXES:
        return (f"{path} is not a CAD file this reads: the suffix is "
                f"{suffix or 'absent'} and it takes one of "
                f"{', '.join(GEOMETRY_SUFFIXES)}. A surface that is already triangles "
                "is work for bash and the toolbox, not for this. To hand it over as "
                "something to work from rather than as the part, pass it in `inputs`")
    try:
        info = backend.stat(path)
    except BackendError as exc:
        return f"{path} could not be read: {exc}"
    except Exception as exc:  # noqa: BLE001 - the workspace answered badly; say which
        return f"{path} could not be read: {type(exc).__name__}: {exc}"
    if info.type == "directory":
        return f"{path} is a directory, not a file"
    if not info.size:
        return f"{path} is empty (0 bytes), so there is nothing in it to work from"
    try:
        data = backend.get_file(path, offset=0, limit=GEOMETRY_PROBE_BYTES)
    except BackendError as exc:
        return f"{path} is there and could not be opened: {exc}"
    except Exception as exc:  # noqa: BLE001
        return f"{path} is there and could not be opened: {type(exc).__name__}: {exc}"
    if not data:
        return f"{path} is there and gave back no bytes when it was read"
    return None


def _heard(ctx: ToolContext) -> bool:
    """Whether the person has said something the model has not seen yet -- asked of the
    loop, which drains the inbox to answer and holds the words for this batch's results
    (`ToolContext.on_wait_input`, `Loop.heard`). False when nobody is wired to answer."""
    return ctx.on_wait_input is not None and bool(ctx.on_wait_input())


def _leaving(ctx: ToolContext) -> bool:
    """Whether the person has ended the session -- asked of the loop, which learned it
    from the same drain `_heard` runs (`ToolContext.on_leaving`, `Loop.leaving`). False
    when nobody is wired to answer, so a wait with no session behind it holds as it
    always did."""
    return ctx.on_leaving is not None and bool(ctx.on_leaving())


def _left_note() -> str:
    """Why a held answer came back before its time when the person ended the session.

    Says only what the tool knows: the wait ended because the person left, and the
    session is on its way down. Not what becomes of the job or the desk -- the
    close-down decides that (`cli._close_down`, `--keep-alive`), and the loop says the
    rest in its own line right after this result (`loop.LEFT_MID_TURN`). The model is
    not asked again, so this is for whoever reads the transcript."""
    return "[the person ended the session, so this answered early; the session is closing down]"


def _heard_note(again: str, still: str, *, then: str | None = None) -> str:
    """Why a held answer came back before its time, and what comes next.

    Three facts, because a wait cut short with fewer read as a tool that does not
    wait: the person wrote (the reason); their words are in this same message, after
    the tool results (where to look -- the loop puts them there, `Loop._turns`); and
    what was being waited on is still going, so the same call, made again after
    answering them, holds as it did. Measured without the last two (study
    20260921-033019-e1b4): three returns in nine seconds saying only "the user said
    something", no words following, and the model switched to `bash sleep 115` for
    the rest of the study.

    `then` replaces "call {again} again" where the same call is the wrong next step:
    a `bash` whose command became a job is followed with `job_check`, because `bash`
    again would run the command a third time."""
    then = then or f"call {again} again"
    return (f"[the person wrote, so this answered early; their words follow this result. "
            f"Answer them, then {then} -- {still}]")


def _cad(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    """The CAD desk's answer as one tool result: the picture first, the words second,
    so that when the picture is later evicted from the thread the caption still carries
    the patch table, the verdict and where the case is."""
    if ctx.cad is None:
        return (
            "the CAD desk is not available in this session (it needs a model key of "
            "its own to run); geometry and meshing here are yours to do with bash "
            "like anything else"
        )
    geometry = str(args.get("geometry") or "").strip()
    if geometry:
        refusal = refuse_input(ctx.backend, geometry, brep=True)
        if refusal:
            # Nothing has started: no kernel, no thread, no model call. The path and
            # what is wrong with it are the whole answer.
            return f"nothing was run: {refusal}"
    inputs: list[str] = []
    for item in (args.get("inputs") or []):
        path = str(item or "").strip()
        if not path or path == geometry:
            continue
        refusal = refuse_input(ctx.backend, path)
        if refusal:
            return f"nothing was run: {refusal}"
        inputs.append(path)
    result = ctx.cad.run(str(args.get("request", "")), case=args.get("case"),
                         geometry=geometry, inputs=inputs)
    if ctx.on_tokens and result.tokens:
        ctx.on_tokens(result.tokens)
    text = cad_text(result)
    # The picture: the desk's own when it drew one, else the reviewer's first view.
    # `CoreDesk` never draws at the finish, so without this the caller of the measured
    # desk got words about a shape and no shape.
    png = result.png
    if not png:
        review = getattr(result, "review", None)
        png = getattr(review, "png", None) if review is not None else None
    if png:
        return [images.attachment(images.downscale(png, "image/png"), "image/png"),
                {"type": "text", "text": text}]
    return text


BUDGET_STOPS = ("steps", "time", "provider")
"""The `CadResult.stopped` values that mean the desk did not finish on its own terms.
A mesh accepted at the end of one of those runs was checked and never reviewed, and
`cad_text` says so rather than leaving the review line out as if nobody had one."""

NOT_REVIEWED_BUDGET = "not reviewed: the desk ran out of budget before it could be reviewed"


def cad_text(result: Any) -> str:
    """The words of the CAD tool's answer: whether it is a mesh, what the mesh is,
    what an independent reviewer made of the shape, what the desk says it built,
    what is still to do, and how to change it.

    The order is deliberate. A tool result that opened with "case written" was once
    read as "meshed" and the solve that followed had nothing to solve, so the first
    line here is always the state of `constant/polyMesh` and never anything else. The
    review comes second, because it is the one judgement about the *shape* -- and a
    mesh that passed checkMesh and did not pass review is the case the reviewer
    exists for (`cad/review.py`).
    """
    check = result.check
    lines: list[str] = []
    if result.error and not result.ok:
        lines.append(f"the CAD desk stopped: {result.error}")
    elif result.error:
        lines.append(f"the CAD desk stopped ({result.error}) -- but the mesh it had "
                     "already built is there and passes:")
    if result.ok and check is not None:
        lines.append(f"meshed: {result.case_rel}/constant/polyMesh is an OpenFOAM mesh "
                     "and checkMesh passes on it.")
    elif check is not None and check.unreachable:
        # Nothing is known: the workspace did not answer. Three runs had a finished
        # mesh described as missing because a container recycled while it was being
        # checked, and the caller believed it.
        lines.append(
            f"the mesh in {result.case_rel} could NOT BE CHECKED -- the workspace did "
            f"not answer ({result.check.error}). This is not a statement about the "
            "mesh: a container that recycles mid-run comes back and the Volume under "
            f"it keeps the files, so look for yourself with `python3 "
            f"{WORKSPACE_ROOT}/.toolbox/mesh_look.py {result.case_rel} --out look.png` "
            "before building anything again.")
    elif check is not None and check.missing:
        why = "; ".join(check.missing)
        lines.append(f"NOT a usable mesh yet in {result.case_rel}: {why}")
    else:
        lines.append(f"nothing was meshed in {result.case_rel}")
    review = getattr(result, "review", None)
    if review is not None:
        lines.extend(review.lines())
    elif result.ok and getattr(result, "stopped", "") in BUDGET_STOPS:
        # The end-of-run check accepted what was there; nobody but the desk looked at
        # the shape. Said, because a missing line reads as a clean bill.
        lines.append(NOT_REVIEWED_BUDGET)
    if getattr(result, "remarks", None):
        lines.append("")
        lines.append("while this ran, the user said this to the CAD desk directly, and it "
                     "worked to it:")
        lines.extend(f'  "{remark}"' for remark in result.remarks)
    if result.summary:
        lines.append("")
        lines.append("the CAD desk says:")
        lines.extend(f"  {line}" for line in result.summary.splitlines())
    if check is not None and check.lines():
        lines.append("")
        lines.extend(check.lines())
    lines.append("")
    lines.append(_cad_accounting(result))
    lines.append(
        f"this is a mesh and nothing else: no 0/ fields, no boundary conditions, no "
        f"solver settings, nothing solved. Look at it again yourself with "
        f"`python3 {WORKSPACE_ROOT}/.toolbox/mesh_look.py {result.case_rel} --out look.png`, "
        f"rebuild it after an edit with `cd {result.case_rel} && sh Allmesh`, call "
        "mesh_review to have it looked at again independently, or call this tool again "
        "with what to change."
    )
    return "\n".join(lines)


REVIEW_IS_AN_OPINION = (
    "this is an independent opinion about the shape and nothing else: no checkMesh ran "
    "here and nothing about the mesh was changed"
)

REVIEW_FAILED_NEXT = (
    "fix the shape and call this again, or hand the problems to the cad tool with what "
    "to change"
)


def _mesh_review(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    """A second pair of eyes on a mesh that already exists, wherever it came from.

    The same `Reviewer` the desk consults at its finish, reached without the desk: the
    caller names a case and says what the shape is meant to be, and gets back the
    verdict and the first view. Nothing here opens the mesh -- the rendering runs where
    the mesh is (`Reviewer._render`) -- and nothing here judges it; the words are the
    reviewer's, and the two lines after them say what kind of answer this is.

    The path is checked before anything is spent, on the `refuse_input` argument: a
    directory that is not there is worth a `stat`, not a render and a model call. It
    has to be under the workspace root, because that is the only filesystem the
    reviewer can render from; a relative name is under this study's own directory,
    which is where the desk puts what it builds.
    """
    if ctx.reviewer is None:
        return (
            "the independent reviewer is not available in this session (it needs a "
            "model key of its own to look with); look at the mesh yourself with "
            f"`python3 {WORKSPACE_ROOT}/.toolbox/mesh_look.py <case> --out look.png` "
            "and read_file the picture"
        )
    request = str(args.get("request") or "").strip()
    if not request:
        return ("nothing was reviewed: say what the geometry is supposed to be in "
                "`request` -- the reviewer compares the pictures to that and to nothing "
                "else")
    resolved = _case_under_workspace(ctx, str(args.get("case") or ""))
    if isinstance(resolved, str):
        return f"nothing was reviewed: {resolved}"
    case_dir, case_rel = resolved
    try:
        info = ctx.backend.stat(case_dir)
    except BackendError as exc:
        return f"nothing was reviewed: {case_dir} could not be read: {exc}"
    if not info.is_dir:
        return f"nothing was reviewed: {case_dir} is a file, not a case directory"
    try:
        ctx.backend.stat(f"{case_dir}/constant/polyMesh")
    except BackendError as exc:
        return (f"nothing was reviewed: {case_dir} holds no constant/polyMesh, so there "
                f"is no mesh to look at ({exc})")

    review = ctx.reviewer.review(case_dir, case_rel, request, said=None,
                                 summary=str(args.get("notes") or "").strip(),
                                 facts=None)
    if ctx.on_tokens and getattr(review, "tokens", None):
        ctx.on_tokens(review.tokens)
    text = mesh_review_text(review)
    png = getattr(review, "png", None)
    if png:
        return [images.attachment(images.downscale(png, "image/png"), "image/png"),
                {"type": "text", "text": text}]
    return text


def mesh_review_text(review: Any) -> str:
    """The reviewer's own report, then what kind of answer it is and what follows it."""
    lines = list(review.lines())
    lines.append("")
    lines.append(REVIEW_IS_AN_OPINION)
    blocks = getattr(review, "blocks_finish", None)
    if callable(blocks) and blocks():
        lines.append(REVIEW_FAILED_NEXT)
    return "\n".join(lines)


def _case_under_workspace(ctx: ToolContext, case: str) -> tuple[str, str] | str:
    """The case directory as an absolute workspace path, with its name relative to the
    study -- or the sentence saying why the path cannot be used.

    The rule is `refuse_input`'s: under the workspace root, or nowhere. A relative name
    is taken under this study's own directory (`ctx.home`), and a `..` that climbs out
    of the root is refused by the same test after `normpath` has folded it -- the check
    is on where the path lands, not on how it was spelled."""
    root = str(getattr(ctx.backend, "workspace_root", WORKSPACE_ROOT)).rstrip("/") or "/"
    raw = case.strip()
    if not raw:
        return ("say which case to look at in `case`: the directory holding "
                "constant/polyMesh, relative to this study or absolute under "
                f"{root}/")
    home = (ctx.home or root).rstrip("/") or root
    path = posixpath.normpath(raw if raw.startswith("/") else f"{home}/{raw}")
    if not (path == root or path.startswith(root + "/")):
        return (f"{path} is not under {root}/, which is the only filesystem this "
                "session can reach; there is no upload from your machine here")
    if path == home:
        case_rel = "."
    elif path.startswith(home + "/"):
        case_rel = path[len(home) + 1:]
    else:
        case_rel = path
    return path, case_rel


mesh_text = cad_text
"""The name this was called while the desk was called `mesher`. Kept because
`cad/check.py`'s tests render a `Check` through it, and a rename of a private
formatter is not worth a test edit in a file this chunk does not own."""


def _cad_accounting(result: Any) -> str:
    steps = len(getattr(result, "steps", []) or [])
    line = f"{steps} step{'s' if steps != 1 else ''}, {result.seconds / 60:.1f} min"
    if result.stopped == "steps":
        line += f"; it ran out of steps before it was finished, so this is where it got to"
    elif result.stopped == "time":
        line += "; it ran out of time before it was finished, so this is where it got to"
    elif result.stopped == "provider":
        line += "; the model call failed, so this is where it got to"
    return line

def _checkpoint(ctx: ToolContext, args: dict[str, Any]) -> str:
    """Ask the person, and hand back their answer as a fact.

    Approval is recorded on the context, because structured mode holds `job_start`
    until a plan has been approved (`Loop._consult`). Anything but an approval
    carries the person's own words back as the changes they asked for."""
    stage = str(args.get("stage") or "").strip() or "plan"
    summary = str(args.get("summary") or "").strip()
    after = str(args.get("next") or "").strip()
    if ctx.mode != "structured":
        return (f"Checkpoints apply only in structured mode, and this session is in "
                f"{ctx.mode} mode, so nothing was put to the person. They can switch "
                "with /mode structured.")
    if ctx.approver is None:
        return "Nobody is here to answer, so this checkpoint was not put to anyone."
    detail = summary + (f"\n\nnext: {after}" if after else "")
    decision = ctx.approver.ask("checkpoint", f"Checkpoint: {stage}", detail)
    if decision.approved:
        ctx.plan_approved = True
        text = f"The person approved the {stage} checkpoint. Carry on with: {after or 'the next stage'}"
        if decision.all and ctx.on_mode is not None:
            ctx.on_mode("auto")
            text += ("\nThey also asked not to be asked again: the session is now in full "
                     "auto mode and no further checkpoints are put to them.")
        return text
    if decision.note:
        return (f"The person did not approve the {stage} checkpoint. The changes they "
                f"asked for, in their words: {decision.note}")
    return f"The person did not approve the {stage} checkpoint and gave no reason."


def _import_study(ctx: ToolContext, args: dict[str, Any]) -> str:
    if ctx.earlier is None:
        return ("Earlier studies can be brought in only on the hosted service; this "
                "workspace is not one of its.")
    return ctx.earlier.run(args)


def _send_to_agent(ctx: ToolContext, args: dict[str, Any]) -> str:
    """`send_to_agent` called by the main agent itself, which has nobody to send to.

    The tool exists for the side chat (`desk.SideChat`), which answers a `/btw` question
    by sending the main agent's own last request again with one message appended. For
    that request to read the main conversation from the prompt cache, its tool list has
    to be the main one, byte for byte -- so the side chat's one tool of its own is in
    the main list from the start of every session, and stays there. Here, called in
    the main conversation, it is answered as what it is."""
    del ctx, args
    return ("send_to_agent is only for answering a side question (/btw), and none is "
            "being asked: nothing was sent. You are the agent it would send to.")


_HANDLERS: dict[str, Callable[[ToolContext, dict[str, Any]], ToolResult]] = {
    "bash": _bash,
    "cad": _cad,
    "checkpoint": _checkpoint,
    "fetch": _fetch,
    "import_study": _import_study,
    "job_check": _job_check,
    "job_kill": _job_kill,
    "job_start": _job_start,
    "live_sim": live_tool.handler,
    "mesh_review": _mesh_review,
    "read_file": _read_file,
    "send_to_agent": _send_to_agent,
    "write_file": _write_file,
}


# -- helpers -------------------------------------------------------------------


def _announce_jobs(ctx: ToolContext) -> None:
    """Job state changed; anything showing it should hear about it now."""
    if ctx.view is not None:
        ctx.view.jobs(list(ctx.store.session.jobs.values()))


def describe(content: ToolResult) -> str:
    """A text rendering of a tool result, for anything that has to store or print one.

    Base64 image data belongs in the request and nowhere else -- a megabyte of it in
    the message log makes the log unreadable and unsearchable for no gain.
    """
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if block.get("type") == "text":
            parts.append(block.get("text", ""))
        elif block.get("type") == "image":
            source = block.get("source", {})
            size = len(source.get("data", "")) * 3 // 4
            parts.append(f"[{source.get('media_type', 'image')}, {size} bytes]")
    return "\n".join(parts)


def describe_job(status: Any) -> str:
    """One factual line about a job. No interpretation."""
    parts = [f"job {status.job_id}"]
    if status.name:
        parts.append(f"name={status.name}")
    parts.append(f"status={status.status}")
    if status.exit_code is not None:
        parts.append(f"exit_code={status.exit_code}")
    if status.end_reason:
        parts.append(f"end_reason={status.end_reason}")
    if status.log_size is not None:
        parts.append(f"log_size={status.log_size}")
    running_for = _running_for(status)
    if running_for:
        parts.append(running_for)
    line = " ".join(parts)
    if status.killed_by:
        # Not "matched kill_on line" any more. That label was right for as long as
        # a `kill_on` regex was the only thing that ever wrote `killed_by`; F-48
        # made the service write it on every terminal state that is a kill, from
        # six producers, and only one of them is a log line. The others are
        # sentences: the container was gone, the process group was gone, the state
        # could not be read, a client sent a signal. Keeping the old label would
        # have told the model that a container which vanished was a regex match --
        # a wrong label on the one field that exists to stop it guessing why its
        # solve died, which is the whole of F-48.
        #
        # `end_reason` already says which kind this is (`kill_on_match` for the
        # log line), so this does not repeat it and does not parse the text: the
        # service's wording changes with what it can measure, and it is meant to
        # be read rather than matched on.
        line += f"\nwhy it ended: {status.killed_by.strip()}"
    return line


def _running_for(status: Any) -> str:
    """How long a job has been going, when the service says enough to work it out.

    Two hours in and one minute in are the same line otherwise, and which of those it
    is changes what anyone would do about it.
    """
    start = _moment(getattr(status, "started_at", None))
    if start is None:
        return ""
    end = _moment(getattr(status, "ended_at", None))
    if end is None:
        if not status.running:
            return ""
        end = time.time()
    seconds = end - start
    if seconds < 0:
        return ""
    verb = "running_for" if status.running else "ran_for"
    return f"{verb}={seconds / 60:.1f}min" if seconds >= 60 else f"{verb}={seconds:.0f}s"


def _moment(value: Any) -> float | None:
    """Seconds since the epoch, from whatever shape the service used."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace("Z", "+00:00")
    try:
        from datetime import datetime

        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def _clip(text: str, limit: int) -> tuple[str, bool]:
    """Cut text to a byte budget without splitting a character."""
    encoded = text.encode("utf-8")
    if len(encoded) <= limit:
        return text, False
    return encoded[:limit].decode("utf-8", errors="ignore"), True


def _truncation_marker(shown_bytes: int, total: int | None, log_path: str | None) -> str:
    """Say which end was kept and how to reach the other.

    The service returns the *head* of a command's log, so on a long solve the part that
    matters most is exactly the part that was cut. The marker has to be explicit about
    that, and hand over an offset that lands on the tail.
    """
    of_total = f" of {total}" if total else ""
    marker = f"[truncated — first {shown_bytes} bytes{of_total} shown"
    if log_path:
        marker += f"; full output at {log_path}"
        if total:
            tail = max(0, total - TAIL_HINT_BYTES)
            marker += f'; read_file(path="{log_path}", offset={tail}) for the tail'
        else:
            marker += "; read_file with an offset to window into it"
    marker += "]"
    return marker
