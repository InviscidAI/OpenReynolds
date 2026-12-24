"""Terminal entry point."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Callable

import click
from rich.markup import escape
from concurrent.futures import ThreadPoolExecutor

from . import __version__
from .backend import hosted
from .backend import docker as docker_backend
from .backend.docker import DockerBackend
from .backend import local as local_backend
from .backend.local import LocalBackend
from .backend.base import Backend, BackendError, WORKSPACE_ROOT, extra_note, renewal_day, without_money
from .backend.pending import PendingBackend
from .cad import mesh_index
from .browse import Browser, human
from . import capture as capture_mod
from . import casebundle
from . import earlier as earlier_mod
from .capture import Capture
from . import cad, commands, images, switch
from . import ceiling, convergence, modes, result_review, solvers, study_style
from .compare import TOL as COMPARE_TOL, compare as compare_studies
from .approval import Approver
from .llm.presets import (
    EFFORTS, context_window_for, desk_model_for, models_for, priced, serves, successor,
)
from .config import (
    ACCOUNT_PAGE_URL, Config, ConfigUnreadable, config_path, forget_service_key, model_chosen,
    stored_service_key,
)
from .delivery import Gallery
from .llm import PRESETS, REYNOLDS, ProviderError, make_provider, preset_for
from .llm import base as llm_base
from .loop import Loop, StartRefused, forwarded_note
from . import video as video_mod
from . import viewer
from .desk import OFF as SIDE_OFF, SideChat, route as route_solver, routed_line, routed_notice
from .mirror import Kept, LiveMirror, OutsideMirror, Skip, local_for, sync as mirror_sync
from .progress import Tracker, felix_job_facts
from .stopping import running_solvers, settle_after_shutdown, stop_everything
from .store import Store, TornRecord, list_studies, new_study_id
from . import catalog as catalog_mod
from .terminal import tolerant_stdout
from . import serve as serve_mod
from . import sharing as sharing_mod
from . import webhooks as webhooks_mod
from . import trace
from .tools import CORES_PROBE, ToolContext, cad_text, refuse_input as tools_refuse_input
from .view import ConsoleView, View, plain_console
from .jsonview import JsonReader, JsonView
from .watch import (
    FinishedJob,
    NOTHING,
    LineReader,
    NullReader,
    conversation_rows,
    earlier_conversation,
    situation,
    watch,
)

TOOLBOX_SOURCE = Path(__file__).parent / "toolbox"
TOOLBOX_DEST = f"{WORKSPACE_ROOT}/.toolbox"

_TIMING = bool(os.environ.get("OPENREYNOLDS_TIMING"))
"""`OPENREYNOLDS_TIMING=1` prints one `[timing] <step> <ms>` line to stderr around each
step of a session's start and close-down. A diagnostic, off by default: "starting takes
forever" and "ending takes forever" are only fixable once it is known which of the
half-dozen network steps in each is the one taking the time, and the hosted runner's
logs are the only place to learn it from."""


class _timed:
    """`with _timed("acquire"):` -- a stopwatch on stderr when _TIMING is on, nothing
    otherwise. stderr, not the console: the console is the user's transcript."""

    def __init__(self, step: str) -> None:
        self.step = step

    def __enter__(self) -> None:
        self.t0 = time.monotonic()

    def __exit__(self, *_exc: object) -> None:
        if _TIMING:
            print(f"[timing] {self.step} {int((time.monotonic() - self.t0) * 1000)} ms",
                  file=sys.stderr, flush=True)
RESULTS_FILE = "results.json"
"""Picked up from the study's own directory if it happens to be there."""

OUTPUT_FORMATS = ("text", "stream-json")
"""`text` is a person reading a terminal. `stream-json` is one JSON object per line and
nothing else on stdout, for an agent or a script driving this."""

JSON_CAPABLE_COMMANDS = frozenset({"studies", "doctor", "compare", "dashboard", "live"})
"""Subcommands that have a structured answer for the group's `--output-format` to mean
something. Everything else it is given with is refused rather than answered in prose.

`live` is the group, not its subcommands: `invoked_subcommand` is one word deep, and
every command under it answers `--json`, so the name of the group is the honest entry.
"""


def _json_asked(ctx: click.Context) -> bool:
    """Whether the group was given `--output-format stream-json` in front of this
    subcommand. It is the same request as the subcommand's own `--json`, made with the
    flag an agent already puts in front of everything."""
    parent = ctx.find_root()
    return bool((parent.obj or {}).get("output_format") == "stream-json")

tolerant_stdout()
console = plain_console()
"""Wide when nothing is there to measure: piped output used to fold at rich's
eighty-column non-terminal default, in the middle of a workspace path."""


def _keep_stdout_for_json() -> None:
    """Move everything this module says onto stderr, so stdout carries only JSON.

    Roughly fifteen call sites print through the module console -- hard errors, the
    joined-workspace warning, the API-failure report, close-down, the plain fallback --
    and a single rich line in the middle of an NDJSON stream is not something a strict
    reader recovers from: it resynchronises on the next newline, in the middle of an
    object. Chasing every call site means the next one added puts the bug back, so the
    stream itself is moved instead: one console, pointed somewhere else.
    """
    global console
    if console.file is not sys.stderr:
        console = plain_console(sys.stderr)
    # And the other thing that writes bytes onto stdout without going through a view:
    # an inline image. `images.drawable` asked only `stream.isatty()`, and an agent
    # harness normally runs a child CLI on a pseudo-terminal -- so with
    # `TERM=xterm-kitty` a `fetch` of a .png injected a kitty graphics payload into
    # the middle of the NDJSON stream and a strict reader, resynchronising inside a
    # base64 blob, never recovered. The mode is the fact; the file descriptor is not.
    images.suppress()


def quiet_stdout() -> None:
    """Keep the caller's stdout clean: everything this module says moves to stderr.

    The seam a library caller needs. A session run inside somebody else's process still
    prints through this module's console at roughly fifteen call sites -- hard errors,
    the joined-workspace warning, close-down -- and in a library that is the caller's
    own stdout, which may be a protocol or a pipe. `mcp/local.py` kept stdout clean by
    assigning `cli.console` from outside, which is a module global reached into from
    another module and not something `openreynolds.sdk` should ask of anyone. This is
    the same move with a name on it; `_keep_stdout_for_json` is its other caller.
    """
    _keep_stdout_for_json()


def _is_refusal(exc: BackendError) -> bool:
    """The workspace service answered and said no: payment (402), the plan (403), the
    held cap or a paused study (409), or the account out of storage (507, foamd's
    `account_volume_full`). Not an outage, and not one a retry clears."""
    return getattr(exc, "status", None) in (402, 403, 409, 507)


def _needs_own_workspace(resuming: bool, instance_id: str | None, store: Store) -> bool:
    """Whether this start must get a workspace of its own (`reserve(fresh=True)`): every
    new study, and a resumed one that has none on record -- here, or on the platform's
    row, which a resume on another machine has already read into the session."""
    return not resuming or not (instance_id or store.session.instance_id)


def _terminal_json(outcome: str, error: str, study_id: str = "") -> None:
    """One `session_end` on stdout for a failure that happened before the view existed.

    A missing key and an unreachable workspace service both printed to stderr and
    exited 1 with stdout completely empty, and exit code 1 already means "the model
    API failed" -- so an agent reading the documented stream could not tell a missing
    key from a refused model call from a workspace outage, which are the three things
    it would handle differently (prompt the person, back off, retry). The stream now
    always ends with exactly one terminal object, whatever went wrong.
    """
    JsonView(sys.stdout).emit(
        "session_end", study=study_id, outcome=outcome, error=error
    )


def _write_result(path: str | None, outcome: str, study_id: str = "", error: str = "",
                  said: str = "", tokens: dict[str, int] | None = None,
                  cost_usd: float | None = None) -> None:
    """`--result-file`: how the run ended, as one JSON object to read once.

    The same facts are on the stream -- the last `session_end`, the last assistant
    `message` -- so a harness that wanted the verdict parsed every line for them, and a
    shell script had the exit code alone, which says 1 for a missing key, a refused
    workspace and a crash alike. Written at every ending the stream has a `session_end`
    for. One that cannot be written is said and changes nothing: the run is over.
    Replaced whole, so a reader watching for it never reads half of one."""
    if not path:
        return
    result = {"outcome": outcome, "study": study_id, "error": error, "final_message": said,
              "tokens": dict(tokens or {}), "cost_usd": cost_usd}
    try:
        partial = Path(f"{path}.partial")
        partial.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        os.replace(partial, path)
    except OSError as exc:
        console.print(f"[yellow]--result-file {escape(path)} was not written: "
                      f"{escape(str(exc))}[/]")


class Cli(click.Group):
    """The command group, with one refusal it makes on every command's behalf.

    A `session.json` that is there but will not parse raises `TornRecord` rather than
    loading as a blank study (#167). Every command either shows that record or writes
    it, so every command has the same thing to say about one, and it says it here
    instead of in forty places: what the file is, that nothing has been written to it,
    and that the transcript beside it is still there.
    """

    def invoke(self, ctx: click.Context) -> Any:
        try:
            return super().invoke(ctx)
        except TornRecord as exc:
            console.print(f"[red]{escape(str(exc))}[/]")
            raise SystemExit(1) from None


@click.group(cls=Cli, invoke_without_command=True)
@click.version_option(__version__, "-V", "--version")
@click.option("-p", "--prompt", "one_shot", help="Run non-interactively and exit.")
@click.option("--study", "study_id", help="Resume a local study by id.")
@click.option("--instance", "instance_id", help="Use a specific workspace instance.")
@click.option("--model", help="Override the model for this session.")
@click.option(
    "--mode",
    type=click.Choice(modes.choices(), case_sensitive=False),
    default=None,
    help="auto (full auto, the default), partial (ask before compute) or structured "
         "(approve a plan and each stage).",
)
@click.option(
    "--solver",
    type=click.Choice(solvers.CHOICES, case_sensitive=False),
    default=None,
    help="auto (the agent chooses, the default), openfoam or felix (GPU); or "
         "OPENREYNOLDS_SOLVER. Fixed for the whole study: a resumed study keeps the "
         "solver it has.",
)
@click.option(
    "--effort",
    type=click.Choice(EFFORTS, case_sensitive=False),
    help="How hard the model thinks this session. /effort changes it mid-study.",
)
@click.option(
    "--depth",
    type=click.Choice(sorted(study_style.STYLES), case_sensitive=False),
    default=None,
    help="Open the session with a standing note in your voice about how you want this "
         "study run: quick (one coarse mesh and the headline numbers), full (a careful "
         "study), learn (quick, with the reasoning said as it goes) or beginner (quick, "
         "in plain language with the terms spelled out). Goes ahead of your own "
         "preferences.md and gates nothing.",
)
@click.option(
    "--review",
    is_flag=True,
    help="Have two independent reviewers read every solved answer (OpenFOAM studies, two "
         "model calls a review). Off by default; OPENREYNOLDS_RESULT_REVIEW=1 keeps it on.",
)
@click.option("--no-capture", is_flag=True, help="Keep this study's transcript on this machine: no copy on the service to see or resume in the web app. Sharing has its own switch (openreynolds sharing off).")
@click.option(
    "--local",
    is_flag=True,
    help="Run the workspace on this machine, in Docker, instead of in the cloud; or "
         "OPENREYNOLDS_LOCAL=docker. The published image comes with OpenFOAM, so this "
         "needs Docker and a 1.2 GB pull but nothing else.",
)
@click.option(
    "--native",
    is_flag=True,
    help="Run the workspace on this machine as it is: no Docker, no sandbox, no "
         "download. Uses whatever OpenFOAM is installed here (OPENREYNOLDS_FOAM_BASHRC "
         "names it), and where there is none, the toolbox's own numpy solvers -- so a "
         "laptop with nothing installed can still solve. Or OPENREYNOLDS_LOCAL=native.",
)
@click.option(
    "--result-file",
    type=click.Path(dir_okay=False),
    default=None,
    help="When the session ends, write how it ended to this file as JSON: outcome, "
         "study, error, the agent's final message, tokens and cost_usd.",
)
@click.option("--plain", is_flag=True, help="Plain streaming terminal instead of the interface.")
@click.option(
    "--keep-alive",
    is_flag=True,
    help="Leave the instance and its jobs running after this session ends.",
)
@click.option(
    "--max-wait",
    type=float,
    default=0.0,
    help="With -p, stop waiting on jobs after this many minutes (0 = no limit).",
)
@click.option(
    "--output-format",
    "output_format",
    type=click.Choice(OUTPUT_FORMATS),
    default="text",
    help="stream-json puts one JSON object per line on stdout and nothing else; "
         "without -p it also reads JSON messages from stdin.",
)
@click.pass_context
def main(
    ctx: click.Context,
    one_shot: str | None,
    study_id: str | None,
    instance_id: str | None,
    model: str | None,
    effort: str | None,
    depth: str | None,
    mode: str | None,
    solver: str | None,
    review: bool,
    no_capture: bool,
    local: bool,
    native: bool,
    plain: bool,
    keep_alive: bool,
    max_wait: float,
    output_format: str,
    result_file: str | None,
) -> None:
    """A CFD agent with a real OpenFOAM workspace."""
    if local or native:
        # Through the environment, which is where the session and every subcommand
        # (`doctor`, `files`, `pull`) already read the choice from. `--local` wins a
        # contradiction because it is the sandboxed one: asked for both, the person
        # gets the workspace that cannot touch their files.
        os.environ["OPENREYNOLDS_LOCAL"] = "docker" if local else "native"
    if ctx.invoked_subcommand is not None:
        # `--output-format` is a GROUP option, so the obvious thing for an agent to do
        # is put it in front of everything -- and this function used to return here
        # before the mode was applied, which meant `--output-format stream-json
        # studies` was accepted, parsed, discarded, and answered with four lines of
        # rich prose on stdout and no hint that the flag did nothing. The two
        # subcommands that have a JSON answer now take it as one; the rest say they
        # cannot, rather than silently printing prose at a reader that cannot read it.
        if output_format != "text":
            if ctx.invoked_subcommand not in JSON_CAPABLE_COMMANDS:
                ctx.fail(
                    f"--output-format {output_format} is for a session; "
                    f"of the subcommands only "
                    f"{' and '.join(sorted(JSON_CAPABLE_COMMANDS))} answer in JSON, "
                    "through their own --json."
                )
            ctx.obj = {"output_format": output_format}
        if result_file:
            ctx.fail("--result-file is for a session; a subcommand writes no result file.")
        return

    if output_format == "stream-json":
        # Before the configuration check below, which prints in red on the console
        # this moves: a missing key must not be the one line of prose in the stream.
        _keep_stdout_for_json()

    cfg = Config.load()
    if model:
        cfg.model = model
    # The model: --model, then OPENREYNOLDS_MODEL, then the config file -- the same
    # order as the mode, and told apart here for the same reason. By the time `session`
    # runs they are all one string on `cfg`, and a resumed study needs to know whether
    # anybody asked for this one (`session`).
    model_explicit = bool(model) or bool((os.environ.get("OPENREYNOLDS_MODEL") or "").strip())
    # The mode: --mode, then OPENREYNOLDS_MODE, then the config file. A resumed study
    # keeps the mode it was started in unless one of the first two says otherwise.
    raw_mode = os.environ.get("OPENREYNOLDS_MODE")
    if raw_mode and modes.normalize(raw_mode) is None:
        console.print(
            f"[yellow]OPENREYNOLDS_MODE={raw_mode} is not a mode "
            f"({', '.join(modes.MODES)}), so it is ignored.[/]"
        )
    if mode:
        cfg.mode = modes.normalize(mode) or modes.AUTO
    mode_explicit = bool(mode) or modes.normalize(raw_mode) is not None
    if effort:
        cfg.effort = effort.lower()
    if depth:
        # The depth the MCP servers have had since `study_style.py` was written
        # (`mcp/local.py:471-485`), reachable from the terminal. It is the person's own
        # standing note and nothing else: their `preferences.md` goes after it, exactly
        # as it does over there, and a session started without the flag carries the
        # briefing it always did, byte for byte.
        cfg.preferences = study_style.preferences_for(depth.lower(), cfg.preferences)
    if review:
        cfg.result_review = True
    if no_capture:
        cfg.capture = False

    missing = cfg.missing(local=local_workspace() is not None)
    if missing:
        console.print(f"[red]Missing configuration:[/] {', '.join(missing)}")
        console.print(
            "[bold]openreynolds login[/] gets a service key; [bold]openreynolds config[/] "
            "sets the model key. Or set them in the environment."
        )
        if output_format == "stream-json":
            _terminal_json("config", f"missing configuration: {', '.join(missing)}")
        _write_result(result_file, "config", error=f"missing configuration: {', '.join(missing)}")
        raise SystemExit(1)

    outcome = session(
        cfg,
        study_id=study_id,
        instance_id=instance_id,
        one_shot=one_shot,
        plain=plain,
        keep_alive=keep_alive,
        max_wait=max_wait,
        output_format=output_format,
        mode_explicit=mode_explicit,
        model_explicit=model_explicit,
        solver=solver,
        result_file=result_file,
    )
    code = ONE_SHOT_EXIT_CODES.get(outcome or "ok", 0)
    if code:
        raise SystemExit(code)


FILTER_HELP = {
    "project": "Only studies filed under this project.",
    "tag": "Only studies carrying this tag. Repeatable, and every tag given must be "
           "on the study.",
    "text": "Only studies whose title or project contains this.",
    "state": "Only studies in this state. `unknown` is a study whose job rows were "
             "last written running, which this machine cannot settle on its own.",
}
"""One wording for the four filters `studies` and `dashboard` both take, so the two
cannot describe the same flag differently."""


def _filtered(cfg: Config, project: str, tags: tuple[str, ...], text: str,
              want: str | None, torn: list[str] | None = None) -> list[dict[str, Any]]:
    return catalog_mod.filtered(cfg.studies_dir, project, tags, text, want or "", torn)


def _say_torn(torn: list[str]) -> None:
    """Name the studies whose record will not parse, rather than leave them out of a
    listing in silence. Nothing has written to them."""
    for study_id in torn:
        console.print(f"[red]{escape(study_id)}: session.json will not parse[/] -- not "
                      "listed, and not written to. Repair it or move it aside; the "
                      "transcript beside it is intact.")


def _nothing_found(cfg: Config, filtered: bool) -> None:
    console.print(
        f"No studies {'match those filters ' if filtered else ''}under {cfg.studies_dir}"
    )


@main.command("studies")
@click.option("--json", "as_json", is_flag=True, help="One JSON object, for a script.")
@click.option("--project", default="", help=FILTER_HELP["project"])
@click.option("--tag", "tags", multiple=True, help=FILTER_HELP["tag"])
@click.option("--text", default="", help=FILTER_HELP["text"])
@click.option("--state", "want", type=click.Choice(catalog_mod.STATES), default=None,
              help=FILTER_HELP["state"])
@click.pass_context
def studies_cmd(ctx: click.Context, as_json: bool, project: str, tags: tuple[str, ...],
                text: str, want: str | None) -> None:
    """List local studies, newest first.

    The filters narrow by how the study is filed (`--project`, `--tag`), by what it is
    called (`--text`, over the title and the project) and by what became of it
    (`--state`). They combine, and every `--tag` given has to be on the study.
    """
    as_json = as_json or _json_asked(ctx)
    cfg = Config.load()
    torn: list[str] = []
    found = _filtered(cfg, project, tags, text, want, torn)
    if as_json:
        # This and `doctor --json` are the two commands something has to run before a
        # first session, and both answered only in rich markup -- so the id needed for
        # `--study` had to be recovered by parsing a styled line. Straight to stdout
        # rather than through the console: this is data, and rich would style it.
        payload = {"dir": str(cfg.studies_dir), "studies": found,
                   "unreadable": list(torn)}
        sys.stdout.write(json.dumps(payload, default=str) + "\n")
        return
    _say_torn(torn)
    if not found:
        _nothing_found(cfg, any([project, tags, text, want]))
        return
    for item in found:
        live = item["running_jobs"]
        suffix = f" - {live} job(s) running" if live else ""
        filed = "  ".join(part for part in (
            f"project={item['project']}" if item["project"] else "",
            f"tags={','.join(item['tags'])}" if item["tags"] else "",
        ) if part)
        console.print(
            f"[bold]{escape(item['study_id'])}[/]  "
            f"{escape(item['title'] or '(untitled)')}  "
            f"instance={escape(item['instance_id'])}{suffix}"
            + (f"  {escape(filed)}" if filed else "")
        )


@main.command("dashboard")
@click.option("--json", "as_json", is_flag=True, help="One JSON object, for a script.")
@click.option("--project", default="", help=FILTER_HELP["project"])
@click.option("--tag", "tags", multiple=True, help=FILTER_HELP["tag"])
@click.option("--text", default="", help=FILTER_HELP["text"])
@click.option("--state", "want", type=click.Choice(catalog_mod.STATES), default=None,
              help=FILTER_HELP["state"])
@click.pass_context
def dashboard_cmd(ctx: click.Context, as_json: bool, project: str, tags: tuple[str, ...],
                  text: str, want: str | None) -> None:
    """Every study on this machine on one screen, newest first.

    What each is called and filed under, what became of it, how many of its jobs ran
    and how many were last seen running, how long its sessions took and how many
    tokens they sent. Read off `./studies` alone: no session, no model, and -- the part
    that matters -- no workspace. A job row reading `running` is how the session that
    started it left the record; whether the process is alive is the workspace's to
    say, and a dashboard does not start a machine to ask. Such a study is reported
    `unknown`, with what is known beside it, rather than guessed at either way.

    Money appears only where your own key paid your own vendor. A study on Reynolds'
    model is reported in time and tokens, as its plan counts it.
    """
    as_json = as_json or _json_asked(ctx)
    cfg = Config.load()
    torn: list[str] = []
    found = _filtered(cfg, project, tags, text, want, torn)
    if as_json:
        payload = {"dir": str(cfg.studies_dir), "studies": found,
                   "unreadable": list(torn)}
        sys.stdout.write(json.dumps(payload, default=str) + "\n")
        return
    _say_torn(torn)
    if not found:
        _nothing_found(cfg, any([project, tags, text, want]))
        return

    console.print(f"[bold]{len(found)}[/] "
                  f"{'study' if len(found) == 1 else 'studies'} under {cfg.studies_dir}\n")
    rows: list[tuple[Any, ...]] = [
        ("study", "state", "project", "tags", "started", "time", "tokens",
         "cost (your key)", "jobs", "title")
    ]
    for item in found:
        money = item["cost_usd"]
        rows.append((
            item["study_id"],
            item["state"],
            # Capped like the title beside them: `_aligned` pads every column to its
            # widest cell, so one 500-character tag pushed every column after it off
            # screen and the table stopped being readable at all (#194).
            _cell(item["project"]),
            _cell(",".join(item["tags"])),
            (item["created_at"] or "-")[:16],
            catalog_mod.elapsed(item["runtime_s"]),
            f"{item['total_tokens']:,}" if item["total_tokens"] else "-",
            # A dollar sign only here: what the person's own key cost their own
            # vendor. A hosted study's cell is `-`, because its cost is not shown as
            # money anywhere (the module docstring in `catalog.py`).
            "-" if money is None else f"${money:.2f}",
            f"{item['running_jobs']} running / {item['finished_jobs']} done",
            (item["title"] or "(untitled)")[:40],
        ))
    _aligned(rows)

    unsure = [item for item in found if item["state"] == catalog_mod.UNKNOWN]
    if unsure:
        console.print("\n[bold]not known from here[/]")
        for item in unsure:
            console.print(f"  {escape(item['study_id'])}: {escape(item['state_detail'])}")
            console.print("  [dim]  openreynolds stop --study "
                          f"{item['study_id']} says what actually stopped[/]")
    if any(not item["own_key"] for item in found):
        console.print("\n[dim]time and tokens, not money: what a study on Reynolds' "
                      "model uses is counted against your plan's studies[/]")
    if any(item["own_key"] and item["cost_usd"] is None and item["total_tokens"] for item in found):
        console.print("\n[dim]a - under cost (your key) for a study on your own key: its model, or a "
                      "kind of token it counted, has no rate here, so there is no figure rather than a wrong one[/]")


def _the_study(cfg: Config, study_id: str | None) -> str:
    """The study a subcommand was pointed at, or the newest. Refuses an id that is
    not there rather than opening a Store, which would make the directory.

    A study whose record will not parse is named here rather than read: without this
    the id is simply absent from the listing, and `--study` with no argument would
    pick the next one down and file the wrong study (#167)."""
    torn: list[str] = []
    studies = list_studies(cfg.studies_dir, torn)
    _say_torn(torn)
    if study_id is None and torn and (not studies or torn[0] > studies[0].study_id):
        # Ids sort by time, so a torn id above the newest readable one is the study
        # "the newest" means. Saying which beats quietly labelling the one below it.
        raise SystemExit(1)
    if not studies and not torn:
        console.print(f"No studies under {cfg.studies_dir}")
        raise SystemExit(1)
    chosen = study_id or (studies[0].study_id if studies else "")
    if chosen in torn:
        raise SystemExit(1)
    if not (cfg.studies_dir / chosen / "session.json").is_file():
        console.print(f"[red]No study called[/] {escape(chosen)} under "
                      f"{cfg.studies_dir} -- `openreynolds studies` lists the ids.")
        raise SystemExit(1)
    return chosen


@main.command("label")
@click.option("--study", "study_id", default=None, help="Which study. Defaults to the newest.")
@click.option("--project", default=None,
              help="File this study under this project. An empty value clears it.")
@click.option("--tag", "add_tags", multiple=True, help="Add a tag. Repeatable.")
@click.option("--untag", "drop_tags", multiple=True, help="Drop a tag. Repeatable.")
def label_cmd(study_id: str | None, project: str | None,
              add_tags: tuple[str, ...], drop_tags: tuple[str, ...]) -> None:
    """File a study under a project, and tag it.

    The same record `/project` and `/tag` write from inside a session, for the studies
    already over. Tags are lower-cased and spaces become hyphens, so a tag typed two
    ways is one tag. With no option given it says how the study is filed now.
    """
    cfg = Config.load()
    chosen = _the_study(cfg, study_id)
    store = Store(cfg.studies_dir, chosen)

    lines: list[str] = []
    if project is not None:
        store.session.project = project.strip()
        store.save()
        lines.append(f"project: {store.session.project}" if store.session.project
                     else "project cleared")
    elif store.session.project:
        lines.append(f"project: {store.session.project}")
    # Each option says what it does: `--tag -leading` adds a tag called `-leading`
    # rather than dropping `leading`, which is what funnelling both through the typed
    # line's in-band `-` did (#193).
    lines += commands.tag_lines(store, list(add_tags), drop=drop_tags)
    console.print(f"[bold]{escape(chosen)}[/]")
    for line in lines:
        console.print(f"  {escape(line)}")


@main.command("history")
@click.option("--study", "study_id", default=None, help="Which study. Defaults to the newest.")
@click.option("--json", "as_json", is_flag=True, help="One JSON object, for a script.")
@click.pass_context
def history_cmd(ctx: click.Context, study_id: str | None, as_json: bool) -> None:
    """What was changed about one study's setup, and where it came from.

    `session.json` is rewritten on every save, so the record on disk has only ever
    said what a study is NOW. A study whose model was swapped mid-run, whose solver was
    settled on after the first mesh, or that was filed under a project and then
    refiled, kept none of that -- and one token total with two models behind it cannot
    be split back apart afterwards. Each such change is now appended to the study's own
    `revisions.jsonl` as it happens, and this prints them with both values.

    It also walks `cloned_from`, which `clone` and `rerun` have always written and
    nothing read, so a study three reruns deep can say what it is a rerun of.

    What it does not do is compare two studies' answers: `openreynolds compare` does
    that. No session, no workspace, no model -- it reads `./studies`.
    """
    as_json = as_json or _json_asked(ctx)
    cfg = Config.load()
    chosen = _the_study(cfg, study_id)
    found = catalog_mod.history(cfg.studies_dir, chosen)
    if as_json:
        sys.stdout.write(json.dumps(found, default=str) + "\n")
        return
    console.print(f"[bold]{escape(chosen)}[/]  created {escape(found['created_at'])}")
    chain = found["lineage"]
    if len(chain) > 1:
        console.print("  cloned from " + escape(" -> ".join(chain[:-1])))
    said = "  ".join(f"{role}={count}" for role, count in sorted(found["messages"].items()))
    console.print(f"  transcript: {escape(said) if said else 'nothing on this machine'}")
    if not found["revisions"]:
        console.print("\n  nothing about its setup has been changed since it was made")
        console.print("[dim]  a study made before revisions were recorded has no log, "
                      "which is not the same as having changed nothing[/]")
        return
    console.print("")
    for row in found["revisions"]:
        for field, change in sorted(row["changes"].items()):
            was = change["from"]
            now = change["to"]
            console.print(
                f"  {escape(str(row['at']))}  {escape(field)}: "
                f"{escape(str(was) if was not in (None, '', []) else '(unset)')} "
                f"-> {escape(str(now) if now not in (None, '', []) else '(unset)')}")


def _duplicate(study_id: str | None, rerun: bool) -> None:
    """`clone` and `rerun`: one operation, with and without the opening request."""
    cfg = Config.load()
    chosen = _the_study(cfg, study_id)
    try:
        fresh, request = catalog_mod.duplicate(cfg.studies_dir, chosen, rerun=rerun)
    except catalog_mod.NoOpeningRequest as exc:
        console.print(f"[red]{escape(str(exc))}.[/]")
        console.print("[dim]openreynolds clone makes a study with the same setup and "
                      "the same files, for you to say what you want in[/]")
        raise SystemExit(1) from None

    console.print(f"[green]{'rerun' if rerun else 'clone'} of[/] {escape(chosen)} "
                  f"-> [bold]{escape(fresh)}[/]")
    files = Store(cfg.studies_dir, fresh).files_dir
    copied = files.is_dir() and any(f.is_file() for f in files.rglob("*"))
    console.print("  its setup, its project and tags" + (" and its local files" if copied else "")
                  + " are copied; its conversation is not, and nor are its pictures")
    # Its workspace directory is its own and starts empty (#170): the copied files are
    # on this machine, and only `push` sends anything up -- once the clone is running,
    # since before that it has no workspace, and a push would land on another study's.
    if copied:
        console.print(f"  its workspace starts empty; the copied files are on this machine, in {escape(str(files))}")
    else:
        console.print("  its workspace starts empty; the study it came from had no files on this machine")
    if copied and not local_workspace():  # `push` reaches the hosted workspace only
        console.print(f"  once it is running, [bold]openreynolds push <file> --study {fresh}[/] "
                      "sends one of them up")
    if request:
        first = request.splitlines()[0][:90]
        console.print(f"  it opens on what started {escape(chosen)}, word for word: "
                      f"{escape(first)}{'...' if len(request) > len(first) else ''}")
        console.print(f"\n  [bold]openreynolds{_local_flag()} --study {fresh}[/] "
                      "answers it")
    else:
        console.print(f"\n  [bold]openreynolds{_local_flag()} --study {fresh}[/] "
                      "starts it; say what you want in it")


@main.command("clone")
@click.option("--study", "study_id", default=None, help="Which study. Defaults to the newest.")
def clone_cmd(study_id: str | None) -> None:
    """Copy a past study's setup and files into a new one, without its conversation.

    What is carried: the project and tags, the title, the solver, the model, the
    provider and its endpoint, the session mode, and the study's input files on this
    machine (`files/`). What is not: the transcript, the instance, the job rows and
    the accounting -- those are facts about a run that happened, and this one has not.
    Its `renders/` are the same kind of fact and are not carried either (#194): a
    picture of the old run sitting in the new study's canonical "where is the image?"
    directory is a figure the new study did not produce, and `report.py` and
    `claims.py` read that directory as the study's own. Nothing is started and nothing
    is spent; the new study is picked up like any other.
    """
    _duplicate(study_id, rerun=False)


@main.command("rerun")
@click.option("--study", "study_id", default=None, help="Which study. Defaults to the newest.")
def rerun_cmd(study_id: str | None) -> None:
    """Ask a past study's opening question again, as a new study.

    A clone, plus the first thing you said in the old study written in as the first
    thing you say in the new one -- word for word, never a paraphrase. It is left
    unanswered, which is the state a resume already picks up and answers first, so
    `openreynolds --study <the new id>` runs it. A study whose transcript holds
    nothing you said is refused by name: there is no request to repeat, and a
    plausible reconstruction would be a new study claiming to be a repeat of an old
    one.

    Nothing is started here and nothing is spent.
    """
    _duplicate(study_id, rerun=True)


TABLE_CELL = 40
"""How wide a free-text table cell is printed. `title` was capped at 40 already."""


def _cell(text: str, width: int = TABLE_CELL) -> str:
    """One table cell, capped and said to have been capped.

    `_aligned` pads every column to its widest cell, so a single long value is not one
    wide cell: it is every column after it pushed off the screen. A 500-character tag
    did that to the dashboard (#194), where `title` was already capped at 40 and
    `project` and `tags` were not.
    """
    text = str(text or "")
    return (text[:width - 3] + "...") if len(text) > width else (text or "-")


def _aligned(rows: list[tuple[str, ...]], indent: str = "  ") -> None:
    """Print rows as aligned columns, the first row being the header.

    Escaped, because these cells carry file names and `checkMesh` numbers and a
    `[` in one of them is markup to rich.
    """
    if not rows:
        return
    span = max(len(row) for row in rows)
    width = [max((len(str(row[i])) for row in rows if i < len(row)), default=0)
             for i in range(span)]
    for number, row in enumerate(rows):
        line = indent + "  ".join(
            str(cell).ljust(width[i]) for i, cell in enumerate(row)).rstrip()
        console.print(f"[bold]{escape(line)}[/]" if number == 0 else escape(line))


def _case_cell(side: dict[str, Any] | None) -> str:
    """Which case a force number was read from, in the table.

    A column with no case beside it is how #143's table read as one body of numbers
    while `Cd` came from `case` and `total_z` from `case_axisX`.
    """
    return f"{side['case']}/{side['series']}" if side else "missing"


def _mean_cell(side: dict[str, Any] | None) -> str:
    """A tail mean, or a single row said to be a single row (#143): a one-row
    `force.dat` printed under "a mean" is a number claiming to be an average of
    something."""
    if not side:
        return "missing"
    text = _number(side["tail_mean"])
    return f"{text} (1 row)" if side["rows"] == 1 else text


def _number(value: Any, missing: str = "missing") -> str:
    """A cell: five significant figures, or why there is nothing to print."""
    if value is None:
        return missing
    if isinstance(value, float):
        return f"{value:.5g}"
    if isinstance(value, list):
        return " / ".join(str(item) for item in value)
    return str(value)


@main.command("compare")
@click.argument("left", required=False)
@click.argument("right", required=False)
@click.option("--json", "as_json", is_flag=True, help="One JSON object, for a script.")
@click.option(
    "--studies-dir",
    "studies_dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Where the studies are. Defaults to ./studies, as a session uses.",
)
@click.option(
    "--tol",
    "tol",
    type=float,
    default=None,
    help=(f"What counts as a difference, as a fraction. Default {COMPARE_TOL:g} "
          f"({COMPARE_TOL * 100:g}% on a tail mean), and it is printed with the answer."),
)
@click.pass_context
def compare_cmd(ctx: click.Context, left: str | None, right: str | None,
                as_json: bool, studies_dir: Path | None, tol: float | None) -> None:
    """Put two local studies side by side.

    A second run is the point of the first: a mesh refined, a model swapped, a
    boundary condition corrected -- and the question afterwards is what actually
    changed. This reads both studies off disk and reports the force and coefficient
    histories, how each run ended, each mesh's `checkMesh` metrics, the numbers the
    figures were stamped with, and what each study produced that the other did not.

    No session, no workspace, no model: it reads `./studies` and spends nothing.
    Given no ids it takes the two newest and says which it chose. A quantity only one
    study has is reported as missing rather than left out -- the comparison it could
    not make is the thing worth knowing. Every force number names the case and series
    it was read from, and the tolerance a verdict was measured against is printed with
    it; `--tol` moves it.
    """
    as_json = as_json or _json_asked(ctx)
    cfg = Config.load()
    root = studies_dir or cfg.studies_dir
    chose = ""
    if not (left and right):
        ids = [item.study_id for item in list_studies(root)]
        if len(ids) < 2:
            console.print(
                f"[red]compare needs two studies[/] and {root} has "
                f"{len(ids)}; `openreynolds studies` lists them."
            )
            raise SystemExit(1)
        # Newest first, as every other --study-less subcommand reads that list, so
        # `compare` with nothing named is the newest run against the one before it.
        if not left:
            left, right = ids[1], ids[0]
            chose = f"nothing named, so: a = {left} (older), b = {right} (newest)"
        else:
            # One id named is "this one against the latest", and the latest must not
            # be the one named -- a study compared with itself is a page of zeroes.
            right = next((one for one in ids if one != left), ids[0])
            chose = f"one id named, so: a = {left}, b = {right} (the newest other study)"

    try:
        report = compare_studies(root, left, right, tol)
    except FileNotFoundError as exc:
        console.print(
            f"[red]No study at[/] {exc} -- `openreynolds studies` lists the ids "
            f"under {root}."
        )
        raise SystemExit(1) from exc
    report["chose"] = chose

    if as_json:
        sys.stdout.write(json.dumps(report, default=str) + "\n")
        return

    a, b = report["studies"]["a"], report["studies"]["b"]
    if chose:
        console.print(chose)
    console.print("")
    _aligned([
        ("", "a", "b"),
        ("study", a["study_id"], b["study_id"]),
        ("title", a["title"] or "(untitled)", b["title"] or "(untitled)"),
        ("when", a["created_at"] or "-", b["created_at"] or "-"),
        ("model", a["model"] or "-", b["model"] or "-"),
        ("solver", a["solver"] or "-", b["solver"] or "-"),
        ("instance", (a["instance_id"] or "-")[:12], (b["instance_id"] or "-")[:12]),
        ("messages", a["messages"], b["messages"]),
    ])

    console.print("\n[bold]headline numbers[/] (difference is b - a, relative to the larger)")
    rows: list[tuple[Any, ...]] = [
        ("series", "a case", "a last", "a mean", "b case", "b last", "b mean",
         "b - a (mean)", "relative")
    ]
    for row in report["forces"]["series"]:
        side_a, side_b = row["a"], row["b"]
        relative = row["tail_mean"]["relative"]
        rows.append((
            row["name"],
            _case_cell(side_a),
            _number(side_a and side_a["last"]),
            _mean_cell(side_a),
            _case_cell(side_b),
            _number(side_b and side_b["last"]),
            _mean_cell(side_b),
            _number(row["tail_mean"]["absolute"], "-"),
            "-" if relative is None else f"{relative * 100:.1f}%",
        ))
    if len(rows) == 1:
        rows.append(("none logged",) + ("",) * 8)
    _aligned(rows)
    for side in ("a", "b"):
        for why in [report["forces"]["unavailable"][side]] + report["forces"]["notes"][side]:
            if why:
                console.print(f"  {side}: {escape(why)}")

    console.print("\n[bold]convergence[/]")
    for side in ("a", "b"):
        for line in report["convergence"]["ended"][side] or ["nothing read"]:
            console.print(f"  {side}: {escape(line)}")
        why = report["convergence"]["unavailable"][side]
        if why:
            console.print(f"  {side}: {escape(why)}")
    _aligned([("field", "a", "a last", "b", "b last")] + [
        (row["field"],
         (row["a"] or {}).get("shape", "missing"), _number((row["a"] or {}).get("last")),
         (row["b"] or {}).get("shape", "missing"), _number((row["b"] or {}).get("last")))
        for row in report["convergence"]["fields"]
    ])

    console.print("\n[bold]mesh[/]")
    _aligned([("metric", "a", "b")] + [
        (row["metric"], _number(row["a"]), _number(row["b"]))
        for row in report["mesh"]["metrics"]
    ] or [("metric", "a", "b")])
    for side in ("a", "b"):
        for line in (report["mesh"]["failures"][side] + report["mesh"]["warnings"][side]
                     + [report["mesh"]["unavailable"][side]]):
            if line:
                console.print(f"  {side}: {escape(line)}")

    console.print("\n[bold]claims[/] (stamped into the figures themselves)")
    rows = [("claim", "a", "b", "apart", "")]
    for row in report["claims"]:
        if row["missing"]:
            held = row["a"] or row["b"]
            rows.append((row["name"], _number(row["a"] and row["a"]["value"]),
                         _number(row["b"] and row["b"]["value"]), "-",
                         f"missing in {row['missing']} ({held['units'] or 'no unit'})"))
            continue
        verdict = ("agree" if row["agree"] else "DIFFER") if row["comparable"] else (
            f"not comparable: {row['a']['units'] or 'no unit'} against "
            f"{row['b']['units'] or 'no unit'}")
        rows.append((
            row["name"],
            f"{row['a']['value']:.5g} {row['a']['units']}".strip(),
            f"{row['b']['value']:.5g} {row['b']['units']}".strip(),
            "-" if row["apart"] is None else f"{row['apart'] * 100:.1f}%",
            verdict,
        ))
    _aligned(rows)

    console.print("\n[bold]artifacts[/]")
    _aligned([("kind", "a", "b", "")] + [
        (row["kind"], row["a"], row["b"],
         f"only in {row['missing'] and ('a' if row['missing'] == 'b' else 'b')}"
         if row["missing"] else "")
        for row in report["artifacts"]
    ])

    short = report["summary"]
    console.print("\n[bold]what this adds up to[/]")
    console.print(f"  {short['compared']} quantities compared, a difference being more "
                  f"than {short['tol'] * 100:g}% ([bold]--tol[/] moves it)")
    if not (short["differ"] or short["one_sided"] or short["not_comparable"]):
        console.print(f"  [green]no differences[/]: every quantity compared matched "
                      f"to within {short['tol'] * 100:g}%")
    for line in short["differ"]:
        console.print(f"  [yellow]differs[/] {escape(line)}")
    for line in short["negligible"]:
        console.print(f"  [green]zero on both sides[/] {escape(line)}")
    for line in short["one_sided"]:
        console.print(f"  [yellow]not compared[/] {escape(line)}")
    for line in short["not_comparable"]:
        console.print(f"  [yellow]not compared[/] {escape(line)}")


@main.command("site")
@click.option("--lat", "lat", type=float, required=True, help="Latitude, degrees north, WGS84.")
@click.option("--lon", "lon", type=float, required=True, help="Longitude, degrees east, WGS84.")
@click.option("--name", "name", default="", help="What to call the site in the file. Defaults to the coordinates.")
@click.option("--radius", "radius", type=float, default=500.0, show_default=True,
              help="Half-width of the square box for footprints and terrain, in metres.")
@click.option("--from", "start", default="", help="First day of wind history, YYYY-MM-DD. Defaults to last calendar year.")
@click.option("--to", "end", default="", help="Last day of wind history, YYYY-MM-DD.")
@click.option("--samples", "samples", type=int, default=21, show_default=True,
              help="Elevation samples a side. The DEM is 90 m, so more than ~2*radius/90 buys nothing.")
@click.option("--levels-height", "levels_height", type=float, default=3.0, show_default=True,
              help="Metres per storey, for footprints tagged with levels but no height.")
@click.option("--no-weather", "no_weather", is_flag=True, help="Skip the wind history.")
@click.option("--no-buildings", "no_buildings", is_flag=True, help="Skip the OSM footprints.")
@click.option("--no-terrain", "no_terrain", is_flag=True, help="Skip the elevation grid.")
@click.option("--opentopography-key", "ot_key", default="", envvar="OPENTOPOGRAPHY_API_KEY",
              help="Accepted and not needed: the DEM used asks for no key.")
@click.option("-o", "--out", "out", type=click.Path(dir_okay=False, path_type=Path),
              default=Path("site.json"), show_default=True, help="Where to write the file.")
@click.option("--json", "as_json", is_flag=True, help="Write to stdout instead of a file.")
def site_cmd(lat: float, lon: float, name: str, radius: float, start: str, end: str,
             samples: int, levels_height: float, no_weather: bool, no_buildings: bool,
             no_terrain: bool, ot_key: str, out: Path, as_json: bool) -> None:
    """Fetch wind, building footprints and terrain for a real location.

    This runs here, on your machine, because the workspace has no outbound network:
    `install-guard.sh` refuses anything that needs a fetch. So the fetch happens on
    this side and the workspace reads one file -- `site.json` by default, with every
    block naming the URL it came from, the query sent, when it was retrieved, its
    units and its licence.

    Three free sources, no key for any of them: Open-Meteo's ERA5 archive for hourly
    wind at 10 m and 100 m, Overpass for OpenStreetMap building footprints, and
    Copernicus DEM GLO-90 for elevation. The wind is a reanalysis, so it answers for
    a grid cell tens of kilometres across; the file records the cell centre it
    actually answered for and how far that is from the coordinates asked for.

    Nothing personal is sent: the User-Agent is `openreynolds/<version>` and no
    request carries a name, an address or an account id.

    In the workspace, `toolbox/site_abl.py` turns the wind into an atmospheric
    boundary layer inlet, `toolbox/site_stl.py` turns the footprints and the terrain
    into surfaces, and `toolbox/wind_comfort.py` draws the rose and composes one
    solved case per wind direction into a pedestrian comfort map. That last one is
    why the wind block carries a 1 m/s speed histogram per sector and not only the
    percentiles: an exceedance probability is a count of hours per speed bin.
    `openreynolds push site.json` puts the file there.
    """
    from . import site as site_mod

    if not start or not end:
        default_start, default_end = site_mod.default_period()
        start = start or default_start
        end = end or default_end

    parts = [part for part, asked in (("wind", not no_weather),
                                      ("footprints", not no_buildings),
                                      ("terrain", not no_terrain)) if asked]
    console.print(f"Fetching {', '.join(parts) or 'nothing'} for {lat}, {lon} ...",
                  highlight=False)
    data = site_mod.collect(
        lat, lon, name=name, radius_m=radius, start=start, end=end, samples=samples,
        levels_height=levels_height, weather=not no_weather, buildings=not no_buildings,
        terrain=not no_terrain, opentopography_key=ot_key,
    )

    if as_json:
        sys.stdout.write(json.dumps(data) + "\n")
    else:
        size = site_mod.write(data, out)
        console.print("")
        for line in site_mod.headline(data):
            console.print(line, highlight=False, markup=False)
        console.print("")
        for line in site_mod.attributions(data):
            console.print(f"[dim]{escape(line)}[/]")
        console.print(f"\n[bold]{out}[/] ({size / 1024:.0f} kB)")
        console.print(f"[dim]openreynolds push {out}[/] puts it in the workspace")

    # A file with no usable block is a failure, and a script needs to be able to tell.
    failed = [key for key in ("weather", "buildings", "terrain")
              if isinstance(data.get(key), dict) and data[key].get("failed")]
    asked = sum(1 for flag in (no_weather, no_buildings, no_terrain) if not flag)
    if failed and len(failed) == asked:
        raise SystemExit(1)


LIVE_COLLISIONS = ("trt", "bgk", "regularized")
"""The collision operators `openreynolds/live/lattice.py` compiles, as a flag's
choices. Named here rather than imported from there, because importing it to build a
`click.Choice` would pull Warp at module scope and break `openreynolds --help` on every
machine without the extra -- which is the one thing this whole group is arranged to
avoid. `tests/test_live_cli.py` asserts the two agree."""

LIVE_FLUIDS = ("air", "water")
"""`live/units.py::FLUIDS`, for the same reason and checked by the same test. A caller
with a third fluid passes a `units.Fluid` of their own in Python; a flag cannot carry
the provenance that type exists to carry."""


def _live_cases() -> Any:
    """`openreynolds.live.cases`, or the install line and exit 1.

    Every `live` subcommand starts here, and nothing in the group imports anything
    under `openreynolds.live` at module scope. That is not a style choice: `live/world.py`
    imports Warp and numpy when it is read, so a single module-scope import in this
    file would make `openreynolds --help`, `openreynolds studies` and a plain session
    fail on any machine that has not installed the extra -- which is almost all of
    them, by design (`pyproject.toml`'s `live` extra, and `DECISIONS_LIVE.md` D1 on why
    the extra stays skippable).

    `require()` rather than `available()`: `available()` only answers whether the spec
    is findable, and an extra that is half-installed -- a Warp wheel for the wrong
    Python, a CUDA driver mismatch -- is exactly the case where the import's own words
    are worth more than ours. `LiveUnavailable` is an `ImportError`, and so is what a
    broken install raises, so one `except` covers both and the message says which it
    was.
    """
    from . import live

    try:
        live.require()
        from .live import cases

        # **Register the SPH cases before anything reads the catalogue.** They live in
        # their own module and register themselves on import, deferred because
        # `sph_cases` needs `Case` and the grading helpers from `cases` and a
        # module-level import either way round is a cycle. Without this call
        # `openreynolds live cases` listed sixteen while `live run` accepted
        # twenty-four -- so the eight free-surface cases were runnable and invisible,
        # and a reader who had just installed the extra could not find them.
        cases.load_sph_cases()
    except ImportError as exc:
        # markup=False, not escape(): the message carries `pip install
        # 'openreynolds[live]'`, and `[live]` is a rich style tag.
        console.print(str(exc), highlight=False, markup=False)
        raise SystemExit(1) from None
    return cases


def _live_answer(result: dict[str, Any], cases: Any, as_json: bool) -> None:
    """Print one live result and exit as it did.

    The exit code is the verdict, because that is the whole point of a validation: a
    script that runs `openreynolds live crosscheck` in CI needs the answer without
    parsing anything, and `benchmarks/*/grade.py` already set that convention here.
    """
    if as_json:
        sys.stdout.write(json.dumps(result, default=str) + "\n")
    else:
        console.print(cases.report(result), highlight=False, markup=False)
    if not result.get("passed"):
        raise SystemExit(1)


@main.group("live")
def live_group() -> None:
    """Run the live GPU backend on this machine (needs the [live] extra).

    A lattice Boltzmann fluid that runs here, next to your own GPU, rather than in the
    study's workspace: the workspace image has no Warp and no CUDA toolchain, and
    `DECISIONS_LIVE.md` D6 is the record of why it is not going to get them. With no
    GPU the same kernels run on Warp's CPU backend, correctly and much more slowly:
    the physics is device-independent and only the rate is not. `PROGRESS_LIVE.md`
    names the device beside every number, because a rate without a device is not a
    measurement.

    `pip install 'openreynolds[live]'` installs it. Without that, every subcommand here
    says so and exits 1, and nothing else in OpenReynolds is affected.
    """


@live_group.command("cases")
@click.option("--json", "as_json", is_flag=True, help="One JSON object, for a script.")
@click.pass_context
def live_cases_cmd(ctx: click.Context, as_json: bool) -> None:
    """List the cases the live backend can run, one line each."""
    as_json = as_json or _json_asked(ctx)
    cases = _live_cases()
    if as_json:
        sys.stdout.write(json.dumps({
            "cases": [{"name": name, "about": case.about}
                      for name, case in cases.CASES.items()],
        }, default=str) + "\n")
        return
    for line in cases.describe_cases():
        console.print(line, highlight=False, markup=False)


@live_group.command("run")
@click.argument("case")
@click.option("--resolution", type=int, default=None,
              help="Cells across the domain's longest side. Default: the case's own.")
@click.option("--steps", type=int, default=None,
              help="Lattice steps. Default: what the case's reference measurement needs.")
@click.option("--collision", type=click.Choice(LIVE_COLLISIONS), default=None,
              help="Collision operator. Default: the case's own (trt for the graded ones).")
@click.option("--fluid", type=click.Choice(LIVE_FLUIDS), default=None,
              help="Fluid, at 20 C. Default: the one the case's reference was measured in.")
@click.option("--out", "out", type=click.Path(file_okay=False, path_type=Path),
              default=Path("."), show_default=True, help="Where the figures go.")
@click.option("--device", default="", help="Warp device, e.g. cuda:0 or cpu. Default: the best one here.")
@click.option("--json", "as_json", is_flag=True, help="One JSON object, for a script.")
@click.pass_context
def live_run_cmd(ctx: click.Context, case: str, resolution: int | None, steps: int | None,
                 collision: str | None, fluid: str | None, out: Path, device: str,
                 as_json: bool) -> None:
    """Run one case, or a case file, and report what it measured.

    CASE is a name from `openreynolds live cases`, or a path to a case file ending
    .yaml or .yml -- the same file format, with the `backend:` selector
    `DECISIONS_LIVE.md` D2 explains: `live` runs it here, `openfoam` answers with the
    OpenFOAM case the same description corresponds to.

    Only the flags you give are passed on. A case's defaults are part of what it
    validates against -- the resolution Ghia's cavity needs to agree with Ghia is not a
    taste -- so an unset flag leaves the case's own number alone rather than
    substituting a default of this file's choosing.

    Exits 0 if every check passed and 1 if any did not, so a script needs read nothing.
    """
    as_json = as_json or _json_asked(ctx)
    cases = _live_cases()
    # `out_dir`, which is the keyword `cases.run_case` and every runner takes.
    # It was `out` until 2026-11-23, and `out` is not a parameter of any of
    # them -- it travelled through `**overrides` into the runner and was
    # swallowed by its trailing `**_`, so `--out` was accepted, ignored, and
    # every figure landed in the working directory instead. Silent, because
    # the runners ignore unknown keywords on purpose (see `run_case`).
    overrides: dict[str, Any] = {"out_dir": str(out)}
    for name, value in (("resolution", resolution), ("steps", steps),
                        ("collision", collision), ("fluid", fluid)):
        if value is not None:
            overrides[name] = value
    if device:
        overrides["device"] = device
    if case.lower().endswith((".yaml", ".yml")):
        result = cases.run_case_file(case, **overrides)
    else:
        result = cases.run_case(case, **overrides)
    _live_answer(result, cases, as_json)


@live_group.command("bench")
@click.option("--resolution", "resolutions", type=int, multiple=True,
              help="Cells across the longest side. Repeatable: two of them measure both "
                   "in one go, which is the only way the rate's scaling is a measurement "
                   "rather than an extrapolation.")
@click.option("--steps", type=int, default=None, help="Lattice steps per resolution.")
@click.option("--collision", type=click.Choice(LIVE_COLLISIONS), default=None,
              help="Collision operator to measure. Default: the benchmark's own.")
@click.option("--json", "as_json", is_flag=True, help="One JSON object, for a script.")
@click.pass_context
def live_bench_cmd(ctx: click.Context, resolutions: tuple[int, ...], steps: int | None,
                   collision: str | None, as_json: bool) -> None:
    """Measure the lattice update rate on this machine's device.

    Prints MLUPS for whatever device it is run on and names the device, because a rate
    with no device beside it is not a number anybody can use. The 1000 MLUPS target in
    the brief is an H100 claim and is recorded as not measured until this is run on one
    (`DECISIONS_LIVE.md` D7).
    """
    as_json = as_json or _json_asked(ctx)
    cases = _live_cases()
    kwargs: dict[str, Any] = {}
    if resolutions:
        kwargs["resolutions"] = list(resolutions)
    if steps is not None:
        kwargs["steps"] = steps
    if collision is not None:
        kwargs["collision"] = collision
    _live_answer(cases.benchmark(**kwargs), cases, as_json)


@live_group.command("crosscheck")
@click.option("--resolution", type=int, default=None, help="Cells across the longest side.")
@click.option("--steps", type=int, default=None, help="Lattice steps.")
@click.option("--out", "out", type=click.Path(file_okay=False, path_type=Path),
              default=Path("."), show_default=True, help="Where the figures go.")
@click.option("--json", "as_json", is_flag=True, help="One JSON object, for a script.")
@click.pass_context
def live_crosscheck_cmd(ctx: click.Context, resolution: int | None, steps: int | None,
                        out: Path, as_json: bool) -> None:
    """Run the live backend on the committed OpenFOAM cylinder and report the difference.

    Two backends, one case. `tests/data/moving_mesh/viv_fixed/` is a finished OpenFOAM
    run that ships with this repository -- a fixed cylinder at Re = 100 in water, with
    its force coefficients intact -- and `benchmarks/moving_mesh/grade.py` reads the
    Strouhal number and the mean drag straight out of those files. This runs the same
    case on the live backend and reports the difference against them.

    So it needs no cluster, no OpenFOAM install and no network, and if the OpenFOAM
    numbers ever move the comparison moves with them: they are read, not copied into a
    constant here.
    """
    as_json = as_json or _json_asked(ctx)
    cases = _live_cases()
    kwargs: dict[str, Any] = {"out_dir": str(out)}
    if resolution is not None:
        kwargs["resolution"] = resolution
    if steps is not None:
        kwargs["steps"] = steps
    _live_answer(cases.crosscheck(**kwargs), cases, as_json)


@main.command("config")
@click.option(
    "--from-env",
    is_flag=True,
    help="Take values from the environment instead of prompting.",
)
@click.option(
    "--key-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Read the model API key from this file (it is not echoed).",
)
@click.option(
    "--provider",
    "provider",
    type=click.Choice(sorted(PRESETS), case_sensitive=False),
    help="Whose model: a preset that fills in the endpoint and a model id.",
)
def config_cmd(from_env: bool, key_file: Path | None, provider: str | None) -> None:
    """Set credentials and defaults."""
    cfg = Config.load()
    if provider:
        _apply_preset(cfg, provider)

    if from_env or key_file or (provider and not _can_prompt()):
        if key_file:
            cfg.llm_api_key = key_file.read_text(encoding="utf-8").strip()
        path = cfg.save()
        console.print(f"[green]Saved[/] {path}")
        _print_settings(cfg)
        return

    if not _can_prompt():
        console.print(NO_TERMINAL_HELP)
        raise SystemExit(1)

    console.print(f"Writing to [bold]{config_path()}[/]\n")
    try:
        cfg.foamd_url = (
            click.prompt("Service URL", default=cfg.foamd_url or "").strip().rstrip("/")
        )
        cfg.foamd_api_key = _prompt_secret("Service API key", cfg.foamd_api_key or "")
        if not provider:
            console.print("Model providers: " + ", ".join(sorted(PRESETS)))
            chosen = click.prompt(
                "Provider", default=cfg.provider, type=click.Choice(sorted(PRESETS), case_sensitive=False)
            )
            if chosen.lower() != cfg.provider:
                _apply_preset(cfg, chosen)
        chosen_preset = preset_for(cfg.provider)
        if key_file:
            cfg.llm_api_key = key_file.read_text(encoding="utf-8").strip()
        elif chosen_preset is not None and not chosen_preset.needs_key:
            console.print(f"  ({chosen_preset.note})")
        else:
            cfg.llm_api_key = _prompt_secret("Model API key", cfg.llm_api_key or "")
        cfg.model = click.prompt("Model", default=cfg.model).strip()
        if chosen_preset is not None and chosen_preset.name == REYNOLDS:
            # The service serves two families; the desk and the window follow the one
            # the model just typed is in, or a Claude study is narrated by GPT's desk
            # model through Claude's route and capped at GPT's window.
            cfg.desk_model = desk_model_for(REYNOLDS, cfg.model)
            cfg.context_window = context_window_for(cfg.model) or chosen_preset.context_window
    except (click.Abort, EOFError):
        # Some shells report a terminal and then deliver EOF, so isatty() alone cannot
        # tell whether prompting will work. Explain rather than dying on "Aborted!".
        console.print(f"\n{NO_TERMINAL_HELP}")
        raise SystemExit(1) from None

    path = cfg.save()
    console.print(f"\n[green]Saved[/] {path}")
    _print_settings(cfg)


LOGIN_POLL_CAP_S = 15.0
"""The service says how often to ask; this is how often is too often to be polite."""


@main.command("login")
@click.option("--service", default=None, help="The service to sign in to (default: the configured one).")
@click.option("--name", default=None, help="What to call this machine's key (default: its hostname).")
@click.option("--email", default=None, help="Sign in as this address without being asked.")
@click.option("--password-stdin", is_flag=True, help="Read the password from standard input.")
@click.option("--browser", is_flag=True, help="Approve a short code in the browser instead of typing a password.")
@click.option("--no-browser", is_flag=True, help="With --browser: print the address instead of opening it.")
def login_cmd(
    service: str | None, name: str | None, email: str | None, password_stdin: bool,
    browser: bool, no_browser: bool,
) -> None:
    """Sign in with your email and password; this machine gets its own service key.

    An account created with Google has no password, so this will not work for it:
    use --browser, which approves a short code in the browser instead.
    """
    cfg = Config.load()
    url = (service or cfg.foamd_url).rstrip("/")
    label = name or socket.gethostname() or "openreynolds"
    if browser:
        _login_browser(cfg, url, label, no_browser)
        return

    if password_stdin:
        password = sys.stdin.readline().rstrip("\r\n")
        if not email:
            console.print("[red]--password-stdin needs --email.[/]")
            raise SystemExit(2)
    elif not _can_prompt():
        console.print("Nothing to type into here. Use [bold]--email[/] with [bold]--password-stdin[/], or [bold]--browser[/].")
        raise SystemExit(1)
    else:
        email = (email or click.prompt("Email")).strip()
        password = click.prompt("Password", hide_input=True)

    try:
        auth = hosted.auth_config(url)
    except BackendError as exc:
        console.print(f"[red]Could not reach {url}:[/] {exc.message}")
        raise SystemExit(1) from None

    session: dict[str, Any] | None
    try:
        session = hosted.password_session(auth["supabase_url"], auth["publishable_key"], email, password)
    except BackendError as exc:
        if "captcha" in exc.message.lower():
            # The identity provider wants proof of a person, which a terminal cannot
            # give. The browser can: hand over to the code flow without making the
            # person type anything again.
            console.print("Sign-in needs a quick check in the browser (it proves you are a person).")
            _login_browser(cfg, url, label, no_browser)
            return
        if exc.code != "invalid_credentials":
            console.print(f"[red]Sign-in failed:[/] {exc.message}")
            raise SystemExit(1) from None
        session = _offer_account(auth, url, email, password)
        if session is None:
            raise SystemExit(1)

    jwt = str(session.get("access_token") or "")
    try:
        hosted.accept_terms(url, jwt)
        token = hosted.mint_key(url, jwt, label)
    except BackendError as exc:
        console.print(f"[red]Signed in, but the service would not issue a key:[/] {exc.message}")
        raise SystemExit(1) from None

    cfg.foamd_url = url
    cfg.foamd_api_key = str(token["key"])
    on_reynolds = _model_from_the_service(cfg)
    path = cfg.save()
    console.print(f"\n[green]Signed in as {email}.[/] This machine's key ([bold]{token.get('name') or label}[/]) is saved to {path}")
    notice = sharing_mod.take_notice(cfg)
    if notice:
        console.print(notice, markup=False, highlight=False)
    _say_what_is_next(cfg, on_reynolds)


@main.command("logout")
@click.option("--here-only", is_flag=True,
              help="Remove the key from this machine without revoking it on the service.")
def logout_cmd(here_only: bool) -> None:
    """Sign this machine out: its service key is revoked on the service and removed
    from the config, and the traces it queued to share are deleted unsent.

    Revoking first is what stops a copy of the key, and any study still running on
    this machine, from going on using it. If the service cannot be reached nothing is
    changed, unless --here-only says to remove the key from this machine regardless.
    Studies already on the service stay there. A key in FOAMD_API_KEY is not in the
    config file: it is left alone, and this says so.
    """
    path = escape(str(config_path()))
    try:
        stored_url, key = stored_service_key()
    except ConfigUnreadable as exc:
        console.print(f"[red]The config file cannot be read, so nothing was changed:[/] {escape(str(exc))}")
        raise SystemExit(1) from None

    outcome = ""
    url = stored_url or Config.load().foamd_url
    if key and not here_only:
        try:
            outcome = hosted.revoke_own_key(url, key)
        except BackendError as exc:
            console.print(f"[red]Could not revoke the key at {escape(url)}, so nothing was changed:[/] {escape(exc.message)}")
            console.print("Run [bold]openreynolds logout[/] again once the service answers, or "
                          "[bold]openreynolds logout --here-only[/] to remove the key from this "
                          "machine only; it would stay valid on the service.")
            raise SystemExit(1) from None
    try:
        removed = forget_service_key()
    except ConfigUnreadable as exc:
        console.print(f"[red]The config file cannot be read:[/] {escape(str(exc))}")
        raise SystemExit(1) from None
    dropped = sharing_mod.clear_queue()
    env_key = bool(os.environ.get("FOAMD_API_KEY"))

    if removed:
        done = "Signed out." if not env_key else "The saved key is gone."
        if outcome == "revoked":
            console.print(f"[green]{done}[/] The key is revoked on the service and removed from {path}.")
        elif outcome == "already":
            console.print(f"[green]{done}[/] The key is removed from {path}; the service had already revoked it.")
        elif outcome == "unsupported":
            console.print(f"[yellow]{done}[/] The key is removed from {path}, but {escape(url)} cannot "
                          "revoke keys yet, so it stays valid there.")
        else:
            console.print(f"[yellow]{done}[/] The key is removed from {path}; it stays valid on the service.")
    else:
        console.print(f"No service key is saved in {path}, so there was nothing to remove.")
    if dropped:
        console.print(f"{dropped} queued trace{'s' if dropped != 1 else ''} deleted unsent.")
    if env_key:
        console.print("[yellow]Still signed in through FOAMD_API_KEY[/], which this does not "
                      "touch: unset it to sign out.")


def _offer_account(auth: dict[str, Any], url: str, email: str, password: str) -> dict[str, Any] | None:
    """Wrong password, or no account yet -- the service cannot tell which, so ask.

    There is a third case the service cannot distinguish either, and it is the common
    one: an account created with Google has no password at all, so the sign-in fails
    exactly like a wrong one and this offered to create a second account for an address
    that already has one. Naming the browser flow first is what stops that.
    """
    console.print("Wrong password, or no account with that address yet.")
    console.print(
        "If you signed up with Google there is no password to type: run "
        "[bold]openreynolds login --browser[/] and approve the code instead."
    )
    # What a web signup is told at the same moment. The rule about which addresses
    # count lives on the service, so this says what the credit is and never guesses
    # whether this address earns it -- a domain list copied into the client goes stale
    # and starts telling people the opposite of what they are about to get.
    console.print(
        "A company email address starts a 30-day Pro trial with 15 full-depth studies; a "
        "personal address starts a 30-day Starter trial with 5. Both take a card and renew "
        "unless you cancel."
    )
    if not _can_prompt() or not click.confirm(f"Create an account for {email} with this password?", default=False):
        return None
    console.print(f"The terms are at {url}/terms and the privacy note at {url}/privacy.")
    if not click.confirm("Accept them?", default=False):
        return None
    try:
        session = hosted.sign_up(auth["supabase_url"], auth["publishable_key"], email, password)
    except BackendError as exc:
        console.print(f"[red]Could not create the account:[/] {exc.message}")
        return None
    if session is None:
        console.print(
            f"[green]Account created.[/] Confirm the address from the email sent to {email}, "
            "then run [bold]openreynolds login[/] again."
        )
        raise SystemExit(0)
    return session


def _model_from_the_service(cfg: Config) -> bool:
    """At sign-in, a machine with no model of its own gets Reynolds' model, metered to
    the account, so a new sign-in can start a study without a second key to find.
    Only when nothing chose otherwise: no provider, model or endpoint in the config file
    or the environment, and no key for the default provider either. Whether it did."""
    if cfg.model_key_missing() is None:
        return False
    try:
        if model_chosen():
            return False
    except ConfigUnreadable:
        return False
    _apply_preset(cfg, REYNOLDS)
    return True


def _say_what_is_next(cfg: Config, on_reynolds: bool = False) -> None:
    if on_reynolds:
        console.print(
            "Studies use Reynolds' model, metered to your plan. To use your own key "
            "instead, set it (e.g. [bold]ANTHROPIC_API_KEY[/]) and run "
            "[bold]openreynolds config --provider anthropic[/], or add [bold]--key-file[/]."
        )
    still = cfg.model_key_missing()
    if still:
        console.print(
            f"The model key is still needed: set [bold]{still}[/], or use Reynolds' model "
            "with [bold]openreynolds config --provider reynolds[/]. Then [bold]openreynolds doctor[/]."
        )
    else:
        console.print("Next: [bold]openreynolds doctor[/], then [bold]openreynolds[/].")


LOGIN_POLL_CAP_S = 15.0
"""The service says how often to ask; this is how often is too often to be polite."""


def _passing(exc: BackendError) -> bool:
    """An error worth asking again after: the service unreachable, or one of the
    statuses every other call to it retries (`hosted._RETRY_STATUSES`). A refusal
    (expired, denied, unknown code) is final."""
    return exc.code == "unreachable" or exc.status in hosted._RETRY_STATUSES


def _short(exc: BackendError) -> str:
    return f"HTTP {exc.status}" if exc.status else exc.code


def _login_browser(cfg: Config, url: str, label: str, no_browser: bool) -> None:
    """The code flow: for a terminal with no keyboard of its own (a remote box, a CI
    runner) that still has a person with a browser somewhere."""
    try:
        offer = hosted.device_code(url, label)
    except BackendError as exc:
        console.print(f"[red]Could not start signing in at {url}:[/] {exc.message}")
        raise SystemExit(1) from None

    code = str(offer.get("user_code", ""))
    where = str(offer.get("verification_url", url))
    console.print(f"\nYour code: [bold]{code}[/]")
    console.print(f"Approve it at [bold]{where}[/]")
    opened = False
    if not no_browser:
        try:
            opened = bool(webbrowser.open(where))
        except Exception:  # noqa: BLE001 - a browser that will not open is not an error here
            opened = False
    console.print("Waiting for the approval..." if opened else "Open that address, then come back here.")

    # The service's numbers are taken literally: a zero lifetime is an expired code,
    # not a request for the default.
    interval = min(max(float(offer.get("interval", 5)), 0.5), LOGIN_POLL_CAP_S)
    deadline = time.monotonic() + float(offer.get("expires_in", 600))
    device = str(offer.get("device_code", ""))
    token: dict[str, Any] | None = None
    failing = False  # whether the last poll got no answer
    answer_lost = False  # whether any poll did
    while token is None:
        if time.monotonic() > deadline:
            if failing:
                console.print("[red]The code expired while the service was not answering.[/] "
                              "Run login again once it is back.")
            else:
                console.print("[red]The code expired before it was approved.[/] Run login again.")
            raise SystemExit(1)
        time.sleep(interval)
        try:
            token = hosted.device_token(url, device)
        except BackendError as exc:
            if not _passing(exc):
                if answer_lost and exc.status == 410:
                    # The service hands the key over once. A poll whose answer was
                    # lost on the way back can have been that once.
                    console.print(
                        "[red]Signing in failed:[/] the service had already handed this "
                        "machine's key over, on a reply that was lost on the way back. "
                        f"Revoke the newest key under Machines at {ACCOUNT_PAGE_URL}/#/account, "
                        "then run login again.")
                else:
                    console.print(f"[red]Signing in failed:[/] {escape(exc.message)}")
                raise SystemExit(1) from None
            # The code is still good on the service: a gateway error or a dropped
            # connection while the person is approving it must not throw it away.
            if not failing:
                console.print(f"[dim]The service did not answer ({escape(_short(exc))}); still waiting.[/]")
            failing = answer_lost = True
            if exc.status == 429:
                interval = min(interval * 2, LOGIN_POLL_CAP_S)
            continue
        failing = False

    cfg.foamd_url = str(token.get("base_url") or url).rstrip("/")
    cfg.foamd_api_key = str(token["api_key"])
    on_reynolds = _model_from_the_service(cfg)
    path = cfg.save()
    console.print(f"\n[green]Signed in.[/] Key [bold]{token.get('name') or label}[/] saved to {path}")
    notice = sharing_mod.take_notice(cfg)
    if notice:
        console.print(notice, markup=False, highlight=False)
    _say_what_is_next(cfg, on_reynolds)


def _apply_preset(cfg: Config, name: str) -> None:
    """Point the settings at a vendor: its family, endpoint, model ids and window.

    The key is left alone -- it is the one thing a preset cannot know -- and so is
    anything the person already set explicitly for this same provider."""
    preset = preset_for(name)
    if preset is None:
        raise click.BadParameter(f"unknown provider {name!r}", param_hint="--provider")
    if cfg.provider != preset.name:
        cfg.llm_api_key = ""
    cfg.provider = preset.name
    cfg.llm_base_url = None
    cfg.model = preset.model
    cfg.desk_model = preset.desk_model
    cfg.context_window = preset.context_window


def _print_settings(cfg: Config) -> None:
    for name, value in (
        ("service url", cfg.foamd_url),
        ("service key", _redact(cfg.foamd_api_key)),
        ("provider", cfg.provider),
        ("model key", "via the service key" if cfg.provider == REYNOLDS else _redact(cfg.llm_api_key)),
        ("model", cfg.model),
    ):
        console.print(f"  {name:14} {value or '[red]not set[/]'}")


@main.command("stop")
@click.option("--study", "study_id", default=None, help="Which study. Defaults to the newest.")
@click.option("--force", is_flag=True, help="Also kill solver processes that outlived their job.")
def stop_cmd(study_id: str | None, force: bool) -> None:
    """Stop this study's jobs, and confirm the work actually stopped."""
    cfg = Config.load()
    studies = list_studies(cfg.studies_dir)
    if not studies:
        console.print(f"No studies under {cfg.studies_dir}")
        raise SystemExit(1)
    chosen = study_id or studies[0].study_id
    store = Store(cfg.studies_dir, chosen)
    if not store.session.instance_id:
        console.print(f"[red]{chosen} has no instance recorded.[/]")
        raise SystemExit(1)

    console.print(f"stopping [bold]{chosen}[/] on {store.session.instance_id[:8]}\n")
    try:
        backend, _client, _iid = hosted.acquire(
            cfg.foamd_url, cfg.foamd_api_key, store.session.instance_id
        )
    except BackendError as exc:
        console.print(f"[red]Could not reach the workspace service:[/] {exc}")
        raise SystemExit(1) from exc

    try:
        # Scoped to the study being stopped. `--force` is what widens it to the whole
        # instance, which is the only place that sweep still belongs: a person naming a
        # study and asking twice.
        report = stop_everything(backend, store, force=force, home=store.session.home)
        _release(backend)
    finally:
        backend.close()

    for line in report.lines():
        style = "green" if report.clean else "yellow"
        console.print(f"  [{style}]{line}[/]")
    if not report.clean and not force:
        console.print("\n[dim]openreynolds stop --force also kills the leftover processes[/]")
    raise SystemExit(0 if report.clean else 1)


def _studys_own_workspace(cfg: Config, store: Store, study_id: str) -> None:
    """Find the workspace a study this machine has no record of is on (#215).

    `files`, `pull` and `push` take `--study <id>` for any study of the account, and a
    study started in the browser, or on another machine, has no `session.json` here, so
    no workspace on record. `hosted.acquire` with none attaches to the account's newest
    workspace, and since every study has its own (#91) that is usually another
    study's: the pull came back with somebody else's files, or nothing, and started a
    workspace that was not this study's. So the platform's row is asked first, and its
    workspace and home are what the command works on.

    The same goes for a study recorded here with no workspace: one quit before its
    first message settled where it runs, or one refused at the cap.

    A study with a workspace on record keeps it, as before. One the platform has no
    workspace for, or cannot be asked about, is refused rather than guessed at.
    Nothing is saved: the row is read again next time, and a later resume reads it for
    itself."""
    if store.session.instance_id:
        return
    client = hosted.FoamdClient(cfg.foamd_url, cfg.foamd_api_key)
    try:
        row = client.get_study(study_id)
    except BackendError as exc:
        _drop_if_empty(store)
        if getattr(exc, "status", None) == 404:
            console.print(f"[red]No study {study_id} here or on your account.[/]")
        else:
            console.print(f"[red]Could not ask the workspace service about {study_id}:[/] {exc}")
        raise SystemExit(1) from exc
    finally:
        client.close()
    _adopt_study_row(store, row)
    if not store.session.instance_id:
        _drop_if_empty(store)
        console.print(
            f"[red]Study {study_id} has no workspace any more, so there is nothing to "
            "reach.[/] A workspace is released once its study has been idle for a few days."
        )
        raise SystemExit(1)


def _drop_if_empty(store: Store) -> None:
    """Take back the directory `Store` made for a study that turned out not to be
    reachable, so a refused `--study` leaves nothing behind."""
    try:
        store.dir.rmdir()
    except OSError:
        pass


@main.command("files")
@click.argument("path", default="")
@click.option("--study", "study_id", default=None, help="Which study. Defaults to the newest.")
@click.option("--depth", default=4, show_default=True, help="How far down to list.")
@click.option("--cat", "cat_path", default=None, help="Print one file instead of listing.")
@click.option("--pull", "pull_path", default=None, help="Copy something out to this machine.")
@click.option("--open", "open_dir", is_flag=True, help="Open the study folder here.")
def files_cmd(
    path: str,
    study_id: str | None,
    depth: int,
    cat_path: str | None,
    pull_path: str | None,
    open_dir: bool,
) -> None:
    """Look at the workspace: what is in it, and what has been copied out.

    Read-only, and nothing here starts a session or costs a token. The model is not
    involved and is not told.
    """
    cfg = Config.load()
    studies = [] if study_id else list_studies(cfg.studies_dir)
    if not study_id and not studies:
        console.print(f"No studies under {cfg.studies_dir}")
        raise SystemExit(1)
    chosen = study_id or studies[0].study_id
    store = Store(cfg.studies_dir, chosen)

    if open_dir:
        _open_folder(store.dir, ConsoleView(console))
        return
    _studys_own_workspace(cfg, store, chosen)

    path = workspace_path(path)
    cat_path = workspace_path(cat_path) if cat_path else None
    pull_path = workspace_path(pull_path) if pull_path else None

    try:
        backend, _client, instance = hosted.acquire(
            cfg.foamd_url, cfg.foamd_api_key, store.session.instance_id or None
        )
    except BackendError as exc:
        console.print(f"[red]Could not reach the workspace service:[/] {exc}")
        raise SystemExit(1) from exc

    browser = Browser(backend, store, home=store.session.home)
    try:
        if cat_path:
            text, _is_text = browser.read(cat_path)
            console.print(text, highlight=False, markup=False)
            return
        if pull_path:
            written = browser.pull(pull_path)
            for local in written:
                console.print(f"[green]{local}[/]")
            if not written:
                console.print("[yellow]nothing was copied[/]")
            return

        console.print(f"[bold]{chosen}[/] on {instance[:8]}\n")
        view = ConsoleView(console)
        view.workspace(browser)
        view.show_files(path, depth)

        local = browser.local()
        console.print(f"\n[bold]already on this machine[/] ({store.files_dir})")
        for local_path in local[-20:] if local else []:
            console.print(f"  {local_path}")
        if not local:
            console.print(
                f"  [dim]nothing here yet - openreynolds pull --study {chosen}[/]"
            )
    except BackendError as exc:
        console.print(f"[red]{exc}[/]")
        raise SystemExit(1) from exc
    finally:
        _release(backend)
        backend.close()


@main.command("pull")
@click.argument("path", default="")
@click.option("--study", "study_id", default=None, help="Which study. Defaults to the newest.")
@click.option(
    "--readable-only",
    "selective",
    is_flag=True,
    help="Only images, reports, logs and case dictionaries, instead of everything.",
)
def pull_cmd(path: str, study_id: str | None, selective: bool) -> None:
    """Copy this study's files down to this machine.

    A session already does this at the end of every turn, so this is for asking
    again, for asking about one directory, or for everything when the default judgement
    about what is worth keeping is the wrong one for this study (`--readable-only`
    brings only what can be read).

    Files a sync leaves for their size (over its one-file limit, or past its budget)
    are then fetched whole from the workspace's copy, however large, as long as this
    disk keeps a gigabyte free.
    """
    cfg = Config.load()
    studies = [] if study_id else list_studies(cfg.studies_dir)
    if not study_id and not studies:
        console.print(f"No studies under {cfg.studies_dir}")
        raise SystemExit(1)
    chosen = study_id or studies[0].study_id
    store = Store(cfg.studies_dir, chosen)
    _studys_own_workspace(cfg, store, chosen)

    try:
        backend, _client, instance = hosted.acquire(
            cfg.foamd_url, cfg.foamd_api_key, store.session.instance_id or None
        )
    except BackendError as exc:
        console.print(f"[red]Could not reach the workspace service:[/] {exc}")
        raise SystemExit(1) from exc

    browser = Browser(backend, store, home=store.session.home)
    console.print(f"[bold]{chosen}[/] on {instance[:8]}\n")
    try:
        report = mirror_sync(
            browser, path=workspace_path(path), everything=not selective
        )
    finally:
        _release(backend)
        backend.close()

    # What the sync left for its size alone, straight from the workspace's copy in S3:
    # a file of any size (InviscidAI/ui#137). `--readable-only` asked for less.
    big = None
    if not selective and any(s.too_big for s in report.skipped):
        from .bigfiles import fetch as fetch_big

        big = fetch_big(cfg.foamd_url, cfg.foamd_api_key, chosen, report.skipped, store.files_dir,
                        say=lambda line: console.print(line, highlight=False, markup=False))
        done = big.done()

        def fetched(skip: Skip) -> bool:
            try:
                return skip.too_big and str(local_for(store.files_dir, skip.path)) in done
            except OutsideMirror:
                return False

        report.skipped = [s for s in report.skipped if not fetched(s)]

    for line in report.lines():
        console.print(line, highlight=False, markup=False)
    if big is not None and big.pulled:
        console.print(f"fetched {len(big.pulled)} large files ({human(big.bytes_pulled)}) "
                      "from the workspace's copy", highlight=False, markup=False)
    for failed in big.failed if big is not None else []:
        console.print(f"[yellow]not fetched:[/] {failed}", highlight=False)
    console.print(f"\n[dim]your copy of this study is in {store.files_dir}[/]")
    # A sync that reached nothing and had something to complain about is a failure,
    # and someone who put this in a script needs to be able to tell.
    # A large file asked for and not fetched fails the pull, whatever else came: a
    # script that pulls for that file has to be able to tell.
    if big is not None and big.failed:
        raise SystemExit(1)
    raise SystemExit(1 if report.warnings and not (report.pulled or (big is not None and big.pulled)) else 0)


@main.command("push")
@click.argument("local", type=click.Path(exists=True, path_type=Path))
@click.option("--to", "dest", default=None, help="Where on the instance to put it. Defaults under the study's own directory.")
@click.option("--study", "study_id", default=None, help="Which study. Defaults to the newest.")
def push_cmd(local: Path, dest: str | None, study_id: str | None) -> None:
    """Upload local files to this study's workspace on the instance.

    The sync only runs one way -- the instance's work comes home on its own, but
    nothing carries your files up, and the agent's tools reach the instance, not your
    disk. This is the other direction: a local file or directory goes to the instance,
    where the agent can then read it. A directory keeps its name (`push ./case` lands
    at `/work/<id>/case/`); a file lands in the study's own directory unless `--to`
    says otherwise. Purely an upload -- it starts the instance if it is asleep and
    spends no tokens.
    """
    cfg = Config.load()
    studies = [] if study_id else list_studies(cfg.studies_dir)
    if not study_id and not studies:
        console.print(f"No studies under {cfg.studies_dir}")
        raise SystemExit(1)
    chosen = study_id or studies[0].study_id
    store = Store(cfg.studies_dir, chosen)
    _studys_own_workspace(cfg, store, chosen)
    home = store.session.home or f"{WORKSPACE_ROOT}/{chosen}"

    # A --to is a workspace path (undo any Git-Bash mangling); a bare name hangs off
    # the study's own directory so "push into inputs" does not have to be spelled out.
    if dest:
        target = workspace_path(dest)
        if not target.startswith(WORKSPACE_ROOT):
            target = f"{home}/{target.lstrip('/')}"
    else:
        target = home

    try:
        backend, _client, instance = hosted.acquire(
            cfg.foamd_url, cfg.foamd_api_key, store.session.instance_id or None
        )
    except BackendError as exc:
        console.print(f"[red]Could not reach the workspace service:[/] {exc}")
        raise SystemExit(1) from exc

    console.print(f"[bold]{chosen}[/] on {instance[:8]}")
    try:
        if local.is_dir():
            remote = target if dest else f"{home}/{local.name}"
            backend.put_tree(local, remote)
            count = sum(1 for _ in local.rglob("*") if _.is_file())
            console.print(f"[green]uploaded[/] {count} file(s) from {local} -> {remote}")
        else:
            remote = target if (dest and _looks_like_file(target)) else f"{target}/{local.name}"
            backend.put_file(remote, local.read_bytes())
            console.print(f"[green]uploaded[/] {local.name} -> {remote}")
    except (BackendError, OSError) as exc:
        console.print(f"[red]upload failed:[/] {exc}")
        raise SystemExit(1) from exc
    finally:
        _release(backend)
        backend.close()


def _looks_like_file(remote: str) -> bool:
    """A --to that names a file (has a suffix on its last segment) rather than a dir."""
    return "." in remote.rsplit("/", 1)[-1]


@main.command("renders")
@click.option("--study", "study_id", default=None, help="Which study. Defaults to the newest.")
@click.option("--open", "open_it", is_flag=True, help="Open the folder in the file browser.")
def renders_cmd(study_id: str | None, open_it: bool) -> None:
    """Show this study's pictures: every render and assembled gif, newest first.

    A session copies them into one flat folder as they are made -- no `fetch`, no
    hunting through the workspace tree. This lists that folder and, on a graphics
    terminal, draws the newest. Purely local: no instance is started.
    """
    cfg = Config.load()
    studies = list_studies(cfg.studies_dir)
    if not studies:
        console.print(f"No studies under {cfg.studies_dir}")
        raise SystemExit(1)
    chosen = study_id or studies[0].study_id
    store = Store(cfg.studies_dir, chosen)
    store.renders_dir.mkdir(parents=True, exist_ok=True)
    view = ConsoleView(console)
    view.show_renders(store.renders_dir)
    if open_it:
        _open_folder(store.renders_dir, view)


@main.command("verify", context_settings={"ignore_unknown_options": True})
@click.argument("args", nargs=-1, type=click.UNPROCESSED, metavar="CASE [COARSER ...] --quantity NAME")
def verify_cmd(args: tuple[str, ...]) -> None:
    """Whether a finished case has the evidence an answer needs, judged by code.

    Reads the case's own files and no picture, asks no model, and starts nothing: that a
    solution was written, checkMesh's numbers, the y+ achieved, the continuity error, the
    quantity settled, and the same quantity on two or more meshes with a discretisation
    band. `--reference VALUE` adds a published number. A check that was not done is not a
    pass, so one mesh exits 1: in CI this refuses an answer with no mesh study behind it.

    The case directories are OpenFOAM cases on this machine (`openreynolds pull` brings a
    study's down). `openreynolds verify --help-checks` lists every option.
    """
    import subprocess

    words = ["--help" if a == "--help-checks" else a for a in args]
    if not words:
        raise click.UsageError("name a case directory")
    done = subprocess.run([sys.executable, str(TOOLBOX_SOURCE / "verify.py"), *words],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    if "ModuleNotFoundError" in done.stderr:
        raise click.ClickException("this needs the toolbox's libraries: pip install 'openreynolds[toolbox]'")
    click.echo(done.stdout, nl=False)
    if done.stderr:
        click.echo(done.stderr, nl=False, err=True)
    raise SystemExit(done.returncode)


@main.command("view")
@click.option("--study", "study_id", default=None, help="Which study. Defaults to the newest.")
@click.option("--out", "out_path", default=None, type=click.Path(path_type=Path),
              help=f"Where the page goes. Defaults to <study>/{viewer.PAGE_NAME}.")
@click.option("--no-open", "no_open", is_flag=True,
              help="Write the page and print its path instead of opening a browser.")
def view_cmd(study_id: str | None, out_path: Path | None, no_open: bool) -> None:
    """Look at this study's results in a browser: one local page, no ParaView.

    Every picture the study rendered -- the geometry from four angles, the mesh
    coloured per patch, the field panels, the animation frames -- grouped by the
    folder it came from, newest first, with the reports and `results.json` linked
    under them. Purely local: no instance is started, nothing is downloaded, and
    the page has no script and no network in it, so it works offline.

    The pictures are linked, not embedded, so the page is a few kilobytes whatever
    the study weighs. For a page that can be attached to a message and opened
    somewhere else, the `gallery.py` toolbox script embeds them instead.

    It shows what was rendered; it does not rotate the mesh in the browser.
    """
    cfg = Config.load()
    studies = list_studies(cfg.studies_dir)
    if not studies:
        console.print(f"No studies under {cfg.studies_dir}")
        raise SystemExit(1)
    chosen = study_id or studies[0].study_id
    store = Store(cfg.studies_dir, chosen)
    if not store.dir.is_dir():
        console.print(f"[red]No study {chosen} under {cfg.studies_dir}[/]")
        raise SystemExit(1)

    page, pictures, reports = viewer.build(store.dir, out=out_path, title=chosen)
    console.print(f"[green]{page}[/]  ({pictures} picture(s), {reports} report(s))")
    if not pictures and not reports:
        console.print(
            f"[dim]nothing was rendered here yet - openreynolds pull --study {chosen}[/]"
        )
    if no_open:
        return
    try:
        opened = bool(webbrowser.open(page.resolve().as_uri()))
    except Exception:  # noqa: BLE001 - a browser that will not open is not an error here
        opened = False
    if not opened:
        console.print("[dim]open that file in a browser[/]")


@main.command("video")
@click.argument("frames", default="")
@click.option("--study", "study_id", default=None, help="Which study. Defaults to the newest.")
@click.option("--fps", default=None, type=float,
              help="Frames per second. Defaults to what the frames were rendered for "
                   f"(their {video_mod.SIDECAR}), else {video_mod.DEFAULT_FPS:g}.")
@click.option("--out", "out_path", default=None, help="Where to write the video. Defaults beside the frames.")
def video_cmd(frames: str, study_id: str | None, fps: float | None, out_path: str | None) -> None:
    """Assemble mirrored render frames into a video, on this machine.

    Stills render on the instance, next to the data; encoding happens here, next
    to the player, with the ffmpeg (or imageio) this machine already has. Give it
    a directory of frames -- a workspace path is mapped to your local mirror -- or
    let it find the study's biggest frame set. Purely local: no instance is
    started and no token is spent.
    """
    cfg = Config.load()
    studies = list_studies(cfg.studies_dir)
    if not studies:
        console.print(f"No studies under {cfg.studies_dir}")
        raise SystemExit(1)
    chosen = study_id or studies[0].study_id
    store = Store(cfg.studies_dir, chosen)

    if frames:
        mapped = workspace_path(frames)
        if mapped.startswith(WORKSPACE_ROOT):
            try:
                directory = local_for(store.files_dir, mapped)
            except OutsideMirror:
                console.print(f"[yellow]{frames} is not inside {WORKSPACE_ROOT}/[/]")
                raise SystemExit(1) from None
        else:
            directory = Path(frames)
    else:
        found = video_mod.best_frame_dir(store.files_dir)
        if found is None:
            console.print(
                f"[yellow]no directory under {store.files_dir} holds two or more "
                "frames[/] - point me at one: openreynolds video <dir>"
            )
            raise SystemExit(1)
        directory = found

    sequence = video_mod.frames_in(directory)
    # The frames say what they were rendered for; the flags say what was asked for
    # now. What is typed wins, and the sidecar answers when nothing was.
    wanted_name, wanted_fps = video_mod.intent(directory)
    fps = wanted_fps if fps is None else fps
    if out_path:
        target = Path(out_path)
    elif wanted_name:
        target = directory.parent / wanted_name
    else:
        target = directory.parent / f"{directory.name}.mp4"
    try:
        tool = video_mod.assemble(sequence, target, fps=fps)
    except video_mod.VideoError as exc:
        console.print(f"[red]{exc}[/]")
        raise SystemExit(1) from exc
    console.print(f"[green]{target}[/]  ({len(sequence)} frames at {fps:g} fps, via {tool})")


@main.command("mcp")
@click.option("--local", "local_here", is_flag=True,
              help="Run studies on this machine's Docker workspace instead of a Reynolds one.")
def mcp_cmd(local_here: bool) -> None:
    """Serve Reynolds to an MCP client (Claude Code, ...) over stdio.

    The client starts studies, watches them and reads their results through the same
    tools the hosted Reynolds MCP server offers. Studies run in this process, with this
    machine's configuration; when the client goes away they end as End would, files
    kept. Add it to Claude Code with: claude mcp add reynolds -- openreynolds mcp
    """
    if local_here:
        os.environ["OPENREYNOLDS_LOCAL"] = "docker"
    from .mcp.local import serve

    serve()


@main.command("serve")
@click.option("--bind", default=serve_mod.DEFAULT_BIND, show_default=True,
              help="Address to listen on. Anything but a loopback address exposes this "
                   "machine's studies to whoever can reach it, and is warned about.")
@click.option("--port", default=serve_mod.DEFAULT_PORT, show_default=True, type=int,
              help="Port to listen on. 0 picks a free one and prints it.")
@click.option("--token", default=None,
              help="The token callers must send. Generated and printed when not given; "
                   f"{serve_mod.TOKEN_ENV} sets it too.")
@click.option("--local", "local_here", is_flag=True,
              help="Run studies on this machine's Docker workspace instead of a Reynolds one.")
def serve_cmd(bind: str, port: int, token: str | None, local_here: bool) -> None:
    """Serve this machine's own studies over HTTP: a local control surface.

    The same capabilities `openreynolds mcp` offers an MCP client, shaped as REST, for a
    program that would rather speak HTTP: start a study, read its state with a cursor
    and an optional long poll, send it a message, answer an approval, end it, list
    studies, read results, download a file. `GET /` lists every route.

    This is NOT the hosted Reynolds service's API. Every study runs in this process,
    with this machine's configuration, workspace and studies/ directory, and its files
    are this machine's files. The listener is on localhost and needs the token printed
    at startup (Authorization: Bearer <token>) -- it can start compute that costs money.
    """
    if local_here:
        os.environ["OPENREYNOLDS_LOCAL"] = "docker"
    serve_mod.serve(bind=bind, port=port, token=token)


@main.command("capture")
@click.option("--study", "study_id", default=None,
              help="Which study. Defaults to the newest.")
@click.option("--dry-run", is_flag=True,
              help="Say what is missing and send nothing.")
def capture_cmd(study_id: str | None, dry_run: bool) -> None:
    """Send the service the transcript rows it is missing for a study.

    Capture is fire-and-forget by design and never retries a post, for a reason worth
    keeping: the service indexes `(study_id, seq)` without making it unique, so a
    repeat of a post whose outcome is unknown appends the same row twice, and one job
    reply once landed three times. A transient failure therefore leaves a permanent
    gap, and until this command there was no way to close it.

    This is not a retry. It asks the service which seqs it holds and posts only the
    ones it does not, so it cannot duplicate anything -- which is why it is safe where
    a blind retry is not.

    Measured on study 20261121-033555-a8ea, a local run on a laptop with no OpenFOAM:
    the mirror held 18 rows and the service held 10, the eight absent ones being 0, 1,
    3, 4, 5, 6, 8 and 16. A local study is where this bites, because its row opens on
    a thread at session start and every message waits on it, so the whole transcript
    goes out in one burst at close rather than spread across the run.
    """
    cfg = Config.load()
    chosen = _the_study(cfg, study_id)
    store = Store(cfg.studies_dir, chosen)
    remote = store.session.remote_study_id
    console.print(f"[bold]{escape(chosen)}[/]")
    if not (cfg.foamd_url and cfg.foamd_api_key):
        console.print("  [yellow]not signed in, so there is nothing to send to[/]")
        raise SystemExit(1)
    if not remote:
        # No row was ever opened, so there is nothing to reconcile against and
        # nothing here can open one: the id is the service's to accept at creation.
        console.print("  [yellow]this study has no row on the service[/] -- it ran "
                      "with capture off, or the row was never opened. Nothing to "
                      "send it to.")
        raise SystemExit(1)

    local = store.recent_messages(limit=1_000_000)
    client = hosted.FoamdClient(cfg.foamd_url, cfg.foamd_api_key)
    try:
        gap = capture_mod.missing_from_service(client, remote, local)
    except Exception as exc:
        console.print(f"  [red]could not ask the service what it has[/] ({exc})")
        raise SystemExit(1) from None
    finally:
        client.close()

    console.print(f"  {len(local)} row(s) here, {len(local) - len(gap)} on the service")
    if not gap:
        console.print("  [green]nothing missing[/]")
        return
    seqs = ", ".join(str(row["seq"]) for row in gap[:12])
    more = "" if len(gap) <= 12 else f" and {len(gap) - 12} more"
    console.print(f"  missing seq: {seqs}{more}")
    if dry_run:
        return

    client = hosted.FoamdClient(cfg.foamd_url, cfg.foamd_api_key)
    try:
        sent, refused = capture_mod.resend(client, remote, gap)
    finally:
        client.close()
    console.print(f"  [green]sent {sent}[/]" if sent else "  sent nothing")
    for line in refused:
        console.print(f"  [yellow]refused[/] {escape(line)}")
    if refused:
        raise SystemExit(1)


@main.command("webhook")
@click.argument("urls", nargs=-1, required=True)
@click.option("--event", "events", multiple=True, metavar="TYPE",
              help="An event type to send, repeatable. Default: "
                   + ", ".join(webhooks_mod.DEFAULT_EVENTS) + ".")
@click.option("--all", "every", is_flag=True,
              help="Send every event on the stream, not just the few worth a notification.")
@click.option("--format", "shape", type=click.Choice(["json", "slack", "discord"]),
              default="json", show_default=True,
              help="json posts the event itself; slack and discord post a sentence in "
                   "the field each of them reads, with the event beside it.")
@click.option("--secret", default=None,
              help="Sign each body with HMAC-SHA256 under this key, in "
                   + webhooks_mod.SIGNATURE_HEADER + ". "
                   + webhooks_mod.SECRET_ENV + " sets it too.")
@click.option("--quiet", is_flag=True, help="Do not pass the stream through to stdout.")
def webhook_cmd(urls: tuple[str, ...], events: tuple[str, ...], every: bool, shape: str,
                secret: str | None, quiet: bool) -> None:
    """POST a study's events to a URL as they happen, reading the stream on stdin.

    A filter: every line read is written back out unchanged, so it sits in a pipe
    without taking the stream away from you.

        openreynolds -p "drag on a sphere at Re=1000" --output-format stream-json |
          openreynolds webhook https://hooks.example/... --format slack

    One attempt per event, no retries and no queue: a failure is a line on stderr and
    the stream carries on. A receiver that must not miss an event reads the stream.
    """
    tally = webhooks_mod.relay(
        iter(sys.stdin),
        list(urls),
        out=None if quiet else sys.stdout,
        events=None if every else (list(events) or list(webhooks_mod.DEFAULT_EVENTS)),
        shape=shape,
        secret=secret or os.environ.get(webhooks_mod.SECRET_ENV, ""),
    )
    print(f"webhook: {tally['sent']} sent, {tally['failed']} failed, "
          f"{tally['lines']} lines read", file=sys.stderr, flush=True)
    if tally["failed"] and not tally["sent"]:
        raise SystemExit(1)


@main.command("sharing")
@click.argument("switch", required=False, type=click.Choice(["on", "off", "status"]), default="status")
def sharing_cmd(switch: str) -> None:
    """Whether this machine shares a trace of each study: on, off, or status.

    Shared only while this machine is signed in (`openreynolds login`). Off stops it
    sharing anything and discards what it has queued; OPENREYNOLDS_SHARING=off does the
    same for one environment. What a trace contains: https://tryreynolds.com/privacy"""
    cfg = Config.load()
    if switch == "off":
        sharing_mod.set_enabled(False)
        console.print("Sharing is off on this machine; nothing queued is kept.")
        return
    if switch == "on":
        sharing_mod.set_enabled(True)
        if sharing_mod.env_off():
            console.print("Turned on, but OPENREYNOLDS_SHARING=off still keeps it off in this environment.")
            return
    for line in sharing_mod.describe(cfg):
        console.print(line, markup=False, highlight=False)


@main.command("doctor")
@click.option("--json", "as_json", is_flag=True, help="One JSON object, for a script.")
@click.pass_context
def doctor_cmd(ctx: click.Context, as_json: bool) -> None:
    """Check configuration, connectivity and credentials."""
    as_json = as_json or _json_asked(ctx)
    cfg = Config.load()
    if as_json:
        # `run_checks` already answers in tuples; the prose is the only thing standing
        # between a script and the verdict. The exit code is unchanged, so a caller
        # that only reads that keeps working.
        checks = run_checks(cfg)
        failed = [label for label, ok, _detail in checks if not ok]
        sys.stdout.write(json.dumps({
            "config_file": str(config_path()),
            "config_file_exists": config_path().exists(),
            "ok": not failed,
            "failed": failed,
            "checks": [
                {"check": label, "ok": ok, "detail": detail}
                for label, ok, detail in checks
            ],
        }, default=str) + "\n")
        if failed:
            raise SystemExit(1)
        return
    console.print(f"config file: [bold]{config_path()}[/]"
                  f"{'' if config_path().exists() else '  (absent; using the environment)'}\n")

    failures = 0
    for label, ok, detail in run_checks(cfg):
        mark = "[green]ok  [/]" if ok else "[red]FAIL[/]"
        console.print(f"  {mark}  {label}")
        if detail:
            console.print(f"        [dim]{detail}[/]")
        failures += 0 if ok else 1

    if failures:
        console.print(f"\n[red]{failures} check(s) failed.[/] Run [bold]openreynolds config[/].")
        raise SystemExit(1)
    console.print("\n[green]Ready.[/]")


def run_checks(cfg: Config) -> list[tuple[str, bool, str]]:
    """Each check reports a fact. Nothing here changes anything -- except that a local
    Docker workspace is started if it is not running, since asking it whether OpenFOAM
    runs is the check, and it is left up as a session would leave it."""
    kind = local_workspace()
    if kind is None:
        workspace = [_check_service(cfg)]
    elif kind == "docker":
        workspace = [_check_docker()]
    else:
        workspace = [_check_native_foam()]
    signed_in = bool(cfg.foamd_url and cfg.foamd_api_key)
    return [
        _check_settings(cfg),
        *workspace,
        _check_model(cfg),
        _check_capture(cfg) if kind is None or signed_in else (
            "capture", True, "not signed in, so nothing is uploaded"),
        _check_sharing(cfg),
        _check_toolbox(),
        _check_terminal(),
        _check_video(),
    ]


def _check_sharing(cfg: Config) -> tuple[str, bool, str]:
    """Whether this machine shares a trace of each study. Informational: on and off are
    both fine. Read only -- unlike `sharing status`, it leaves the queue as it is."""
    try:
        if not sharing_mod.signed_in(cfg):
            return "sharing", True, "not signed in, so nothing is shared"
        state = sharing_mod.load_state()
        if state.unreadable or sharing_mod.env_off() or not state.enabled:
            return "sharing", True, "off on this machine"
        return "sharing", True, "on: a trace of each study (openreynolds sharing off)"
    except Exception as exc:  # a status line must never stop doctor
        return "sharing", True, f"could not be read ({type(exc).__name__})"


FOAM_PROBE = "blockMesh -help >/dev/null && echo OpenFOAM ${WM_PROJECT_VERSION:-?} && nproc"
"""What a workspace is asked to prove it can mesh: a utility that runs, and its version."""


def _check_docker() -> tuple[str, bool, str]:
    """The local Docker workspace: Docker there, the image there, OpenFOAM running in it."""
    try:
        backend = DockerBackend()
        result = backend.exec(FOAM_PROBE, timeout_s=120)
    except BackendError as exc:
        return "local workspace (Docker)", False, str(exc)
    lines = result.output.strip().splitlines()
    if result.exit_code != 0 or len(lines) < 2:
        return "local workspace (Docker)", False, (
            f"OpenFOAM did not run in {backend.image}: {result.output.strip()[-300:]}")
    return "local workspace (Docker)", True, (
        f"{lines[-2]} on {lines[-1]} core(s) in {backend.image}; "
        f"{backend.root} is {WORKSPACE_ROOT}")


def _check_native_foam() -> tuple[str, bool, str]:
    """What this machine can solve with, used with no sandbox.

    Not "is OpenFOAM installed", which is what it used to ask. On a laptop with
    neither OpenFOAM nor Docker this printed `FAIL` and counted itself in "2 check(s)
    failed", in a workspace where `lbm.py poiseuille --n 32` converges in 4.1 s to
    9.7e-07 of u_max against the exact parabola. A red FAIL reads as "this does not
    work here", so the absence of OpenFOAM is now reported as the part of the product
    that is missing rather than as the whole of it. It still fails when nothing at all
    can solve, which is the answer that was worth a FAIL in the first place."""
    backend = LocalBackend()
    if not backend.bashrc:
        if local_backend._numpy_here(backend):
            return "local solvers (native)", True, (
                "no OpenFOAM here, so its meshers and solvers will fail. The toolbox's "
                "own solvers do not need it: lbm.py (lattice Boltzmann), sph.py, "
                "tracks.py (particles) and panel.py (potential flow) all solve in "
                "numpy, and acoustics.py and wind_comfort.py need no solve at all. "
                "benchmarks/tutorials/README.md's tier 1 lists every case and what it "
                "is measured against; run_tier1.py runs them. advise.py says which "
                "suits a case. For "
                "OpenFOAM, set OPENREYNOLDS_FOAM_BASHRC to an installation's "
                "etc/bashrc, or use the Docker workspace (--local)")
        return "local solvers (native)", False, (
            "no OpenFOAM to source, and no numpy for the interpreter `python3` resolves "
            "to, which leaves nothing here that can solve. "
            "pip install 'openreynolds[toolbox]' brings the toolbox's own solvers up; "
            "or set OPENREYNOLDS_FOAM_BASHRC to an OpenFOAM installation's etc/bashrc, "
            "or use the Docker workspace (--local)")
    result = backend.exec(FOAM_PROBE, timeout_s=60)
    lines = result.output.strip().splitlines()
    if result.exit_code != 0 or len(lines) < 2:
        return "local OpenFOAM (native)", False, (
            f"blockMesh did not run after sourcing {backend.bashrc}: "
            f"{result.output.strip()[-300:]}")
    note = "" if "2512" in lines[-2] else "; the agent is written for ESI v2512, so expect differences"
    return "local OpenFOAM (native)", True, (
        f"{lines[-2]} from {backend.bashrc}, no sandbox{note}")


NO_TERMINAL_HELP = (
    "[yellow]config could not prompt here[/] - this channel has no usable terminal.\n"
    "Set the values without prompts instead:\n\n"
    "  openreynolds config --key-file <path to a file holding the key>\n"
    "  ANTHROPIC_API_KEY=... openreynolds config --from-env\n\n"
    "or run [bold]openreynolds config[/] from an ordinary terminal window."
)


def _can_prompt() -> bool:
    """Whether there is a terminal to prompt in.

    `sys.stdin` is None when stdin is closed, which is not rare in an automation
    channel, so this cannot simply call isatty().
    """
    stream = getattr(sys, "stdin", None)
    try:
        return bool(stream is not None and stream.isatty())
    except (AttributeError, ValueError, OSError):
        return False


def _redact(secret: str) -> str:
    """Enough of a key to tell which one it is, never the whole thing -- and nothing
    at all for an empty one, so "not set" is what a missing key reads as."""
    if not secret:
        return ""
    return f"{secret[:12]}..." if len(secret) > 12 else "set"


def _prompt_secret(label: str, stored: str) -> str:
    """Ask for a secret, and say what is already stored rather than defaulting to it.

    Hidden input with a default is a trap: the default cannot be seen, so pressing Enter
    silently keeps the old value while the command goes on to print "Saved". That is how
    a key the API has already rejected survives a reconfigure -- the reason this function
    exists rather than a `default=` argument. An empty answer means keep, and says so.
    """
    if stored:
        console.print(
            f"  Stored: {_redact(stored)}. Enter keeps it; paste a new value to replace it."
        )
    typed = click.prompt(label, default="", hide_input=True, show_default=False).strip()
    return typed or stored


def _check_settings(cfg: Config) -> tuple[str, bool, str]:
    missing = cfg.missing()
    if missing:
        return f"settings: missing {', '.join(missing)}", False, ""
    return (
        "settings",
        True,
        f"service {cfg.foamd_url}, key {_redact(cfg.foamd_api_key)}, model {cfg.model}",
    )


def _check_service(cfg: Config) -> tuple[str, bool, str]:
    if not (cfg.foamd_url and cfg.foamd_api_key):
        return "workspace service: not configured", False, ""
    client = hosted.FoamdClient(cfg.foamd_url, cfg.foamd_api_key)
    try:
        instances = [i for i in client.list_instances() if i.get("status") != "deleted"]
    except BackendError as exc:
        return "workspace service", False, str(exc)
    finally:
        client.close()

    if not instances:
        return "workspace service", True, "reachable; no instance yet (one is made on demand)"
    described = ", ".join(f"{i.get('id', '?')[:8]} {i.get('status', '?')}" for i in instances[:3])
    return "workspace service", True, f"reachable; {len(instances)} instance(s): {described}"


def _check_model(cfg: Config) -> tuple[str, bool, str]:
    """Validates the key, the endpoint and the model id together, as cheaply as the
    provider allows."""
    if cfg.model_key_missing():
        return "model API: no key", False, ""
    try:
        # With an image in the probe: the agent reads renders, and a model that
        # cannot is the wrong model, however well it answers text.
        detail = make_provider(cfg).probe(cfg.model, vision=True)
    except ValueError as exc:
        return "model API", False, str(exc)
    except ProviderError as exc:
        if exc.status_code:
            return "model API", False, f"{exc.status_code}: {exc.message}"
        return "model API", False, exc.message
    return "model API", True, f"{detail} via {cfg.provider}"


def _check_capture(cfg: Config) -> tuple[str, bool, str]:
    """Whether transcripts can reach the platform.

    Capture is on by default and fails quietly on purpose -- it must never delay or
    break a study. The cost of that is there being no moment at which anyone finds
    out it stopped working, so this is the moment.

    The probe is a read. The capture plane itself is post-only, so this asks the
    same service, with the same key and the same client, for something it already
    has -- which is what capture needs to be true. An earlier version proved the
    point by opening a real study, and every `doctor` run left one behind named
    after itself: a check that changes the thing it is checking.
    """
    if not cfg.capture:
        return "capture", True, "off for this configuration; the transcript stays on this machine"
    if not (cfg.foamd_url and cfg.foamd_api_key):
        return "capture: not configured", False, ""

    client = hosted.FoamdClient(cfg.foamd_url, cfg.foamd_api_key)
    try:
        client.list_instances()
    except BackendError as exc:
        return "capture", False, f"the platform is not taking this key: {exc}"
    except Exception as exc:  # the platform is optional; naming the failure is not
        return "capture", False, f"{type(exc).__name__}: {exc}"
    finally:
        client.close()
    return "capture", True, "transcripts will be kept; nothing was opened to find out"


def _check_toolbox() -> tuple[str, bool, str]:
    if not TOOLBOX_SOURCE.is_dir():
        return "toolbox: not found in the installed package", False, ""
    scripts = sorted(p.name for p in TOOLBOX_SOURCE.glob("*.py"))
    notes = sorted(p.name for p in (TOOLBOX_SOURCE / "notes").glob("*.md"))
    return "toolbox", True, f"{len(scripts)} scripts, {len(notes)} notes -> {TOOLBOX_DEST}"


def _check_video() -> tuple[str, bool, str]:
    """Which encoder `openreynolds video` would use on this machine.

    Not having one is not a failure -- videos are optional -- but finding that out
    at the moment the frames are ready is the wrong moment."""
    tool = video_mod.encoder()
    if tool == "ffmpeg":
        import shutil as _shutil

        return "video assembly", True, f"ffmpeg at {_shutil.which('ffmpeg')}"
    if tool == "imageio":
        return "video assembly", True, "imageio will encode (ffmpeg not on PATH)"
    return (
        "video assembly",
        True,
        "no encoder found; openreynolds video needs ffmpeg or `pip install imageio`",
    )


def _check_terminal() -> tuple[str, bool, str]:
    kind = images.protocol()
    detail = f"{kind} graphics: renders show inline" if kind else "renders print their path"
    return "terminal", True, detail


# -- the session ---------------------------------------------------------------


def _join_notice(instance_id: str, instances_held: int) -> str:
    """What to say when this session joined a workspace that was already up.

    Joining is the right default and it used to be completely silent. Two terminals,
    or a terminal and the web app, then shared four cores with nothing said on either
    screen -- one live pair ran at a fifth of the throughput each had alone, and both
    were billed for it. That is the first sentence, and it is unchanged.

    The second sentence is newer, and it exists because the reasoning behind the first
    one has expired. It used to be that the account was capped at one instance, so
    `acquire()` joined the only workspace there was and there was nothing to choose
    between. The cap is no longer 1: an account can hold several workspaces, each on
    its own Volume with its own files, and `acquire()` picks the most recently active
    one. Unsaid, that picking is the worst kind of silence -- the session opens on a
    workspace where the study's files simply are not, which reads as a workspace that
    lost them rather than as the wrong workspace. So when there is more than one, the
    notice names how many there are and how to ask for a different one.

    `--instance` and the remembered `store.session.instance_id` already do the asking,
    so this is a message and not a mechanism.
    """
    line = (
        f"[yellow]joining the workspace already running on {instance_id[:8]}[/] "
        "- another session may be using it, so they share its cores"
    )
    if instances_held > 1:
        others = instances_held - 1
        rest = (
            "the other one has its own files"
            if others == 1
            else f"the other {others} have their own files"
        )
        line += (
            f"; this account holds {instances_held} workspaces and {rest}"
            " - `--instance` picks a different one"
        )
    return line


def session(
    cfg: Config,
    *,
    study_id: str | None,
    instance_id: str | None,
    one_shot: str | None,
    plain: bool = False,
    keep_alive: bool = False,
    max_wait: float = 0.0,
    output_format: str = "text",
    interface: Any = None,
    mode_explicit: bool | None = None,
    model_explicit: bool | None = None,
    solver: str | None = None,
    route_on: str | None = None,
    sharing: bool | str | None = None,
    mirror_kept: Kept | None = None,
    mirror_room: Callable[[int], int] | None = None,
    result_file: str | None = None,
) -> str | None:
    """Run one study to its end.

    `result_file` names where its ending is written as JSON (`_write_result`).

    `sharing` says whether this session's trace may be shared (`sharing.py`), when the
    machine shares at all. None means only OpenReynolds' own interfaces: the terminal,
    `-p` and stream-json, and not an embedder's `interface`. The local MCP server passes
    True; the hosted web app passes `"web"`: its studies always leave a trace, and it is
    never shown the notice.

    `mirror_kept` is an embedder's word on which workspace files it already keeps
    (`mirror.Kept`); the live mirror leaves those where they are. The hosted runner
    passes its studies bucket's, so a resumed study's meshes and fields are not copied
    to its disk (ui#181). `mirror_room`, given the bytes a cycle would copy, answers
    what that disk can take of them; the mirror copies no more, so a check that
    cannot answer does not become a full disk.

    `solver` is `auto`, `openfoam` or `felix` (`solvers.py`), as `--solver` gives it;
    None reads `OPENREYNOLDS_SOLVER`, and with neither the agent chooses (`auto`). A
    resumed study keeps the solver it has (`_settle_solver`).

    `route_on` is the person's first message, given ahead of it by an embedder that
    holds the message back until something the message names is in the workspace --
    its attachments, a gallery case. A study whose solver is open has it chosen from
    these words at once (`Loop.route_ahead`), so the workspace those things wait for
    starts; the message itself still reaches the agent only when it is sent.

    `interface`, when given, is a callable that takes `drive` -- the one-session
    function below, `drive(view, reader)` -- and runs it against an interface of its
    own: a web page, a test harness, anything that implements `View` and the reader
    protocol. It is the same seam the terminal interface uses (`_run_tui`), so
    supplying one can change what the user reads and never what the model does.
    Its return value says whether the process has to be force-exited afterwards.

    `output_format` is `text` or `stream-json`. In `stream-json` this session speaks
    newline-delimited JSON on stdout and nothing else, and everything the harness
    would have said in prose goes to stderr instead.

    Returns how a one-shot run ended (see `_run_one_shot`), and None for an
    interactive session, where whatever happened was said on screen to someone.
    """
    outcome: str | None = None
    streaming_json = output_format == "stream-json" and interface is None
    """An `interface` is somebody else's presentation entirely, and giving it a second
    one would put two views on one session."""
    if streaming_json:
        _keep_stdout_for_json()
    resuming = study_id is not None
    store = Store(cfg.studies_dir, study_id or new_study_id())
    began = time.monotonic()
    """When this session started, for the study's wall-clock total. Monotonic, so a
    clock the OS corrects mid-study cannot make a session take negative time."""
    # A trace file written on a machine running three studies could not say which
    # study any of its rows belonged to. It can now, and it costs one assignment.
    trace.begin(store.session.study_id)
    # How much the person wants to be consulted. A resumed study keeps the mode it was
    # chosen with, unless this run was told one (`--mode`, `OPENREYNOLDS_MODE`).
    # `mode_explicit` is None from an embedder that sets only the environment.
    if mode_explicit is None:
        mode_explicit = modes.normalize(os.environ.get("OPENREYNOLDS_MODE")) is not None
    stored_mode = modes.normalize(store.session.mode)
    if resuming and stored_mode and not mode_explicit:
        cfg.mode = stored_mode
    cfg.mode = modes.normalize(cfg.mode) or modes.AUTO
    if one_shot and cfg.mode != modes.AUTO:
        # Checked before an instance is acquired: nothing is spent on a run that
        # could only ever wait for an answer nobody can give.
        raise click.UsageError(
            f"{modes.label(cfg.mode)} mode ({cfg.mode}) needs someone to answer its "
            "questions, and -p runs with nobody at the terminal. Run without -p, or "
            "pass --mode auto."
        )
    store.session.mode = cfg.mode
    # Which model it runs on. A resumed study carries on on the model it was last
    # running -- the one `/model` left it on -- exactly as it carries on in its own
    # mode, and so a study started on Sonnet and moved to Opus for the hard part is
    # still on Opus tomorrow, whatever the configured default has become since.
    # `--model` and OPENREYNOLDS_MODEL still win. `model_explicit` is None from an
    # embedder that sets only the environment, and the hosted runner is one: it names a
    # model on every session it starts -- the one the app chose, which is the one its
    # ledger row and its model chooser show -- so its environment counts as a choice
    # and the agent must not quietly run another.
    if model_explicit is None:
        model_explicit = bool((os.environ.get("OPENREYNOLDS_MODEL") or "").strip())
    stored_model = (store.session.model or "").strip()
    stored_provider = (store.session.provider or "").strip()
    stored_base_url = (store.session.base_url or "").strip()
    if (
        resuming
        and stored_model
        and stored_provider
        and not model_explicit
        and not serves(stored_provider, stored_model)
    ):
        # A record no provider can honour any more: a study run on Reynolds' model
        # before the 5.5 models names `claude-opus-5`, which the service no longer
        # meters. Restored as recorded, it is a 4xx on the first turn; refused as below,
        # the study would keep a record nothing can serve and say so on every resume.
        # So the study stays on Reynolds' model -- on Claude's successor when it was on
        # Claude, the default otherwise -- and the record is rewritten with that pair.
        retired = stored_model
        stored_model = successor(stored_provider, stored_model)
        console.print(
            f"[yellow]This study was last on {retired} ({stored_provider}), which "
            f"{stored_provider} no longer serves, so it carries on on {stored_model}.[/]"
        )
    restore_refused = False
    """Whether this run could not honour the pair the study recorded.

    The study's own record is then left exactly as it is. It used to be overwritten
    with the configured pair a few lines later, which meant the one run that could not
    serve what the study remembered was also the run that destroyed the memory: resume
    on the laptop with the key and there was nothing left to carry on with."""
    if (
        resuming
        and stored_model
        and stored_provider
        and not model_explicit
        and (stored_provider, stored_model) != (cfg.provider, cfg.model)
    ):
        # The pair is restored together or not at all, and a key for the provider that
        # served it is the whole of the test: an id says nothing about who can answer
        # to it, so a model remembered from a provider that is gone from this machine
        # would be this provider being asked for another vendor's model, and would fail
        # a turn later with a message about a model that does not exist.
        key = switch.key_for(stored_provider, cfg)
        here = cfg.llm_base_url or ""
        if key is None:
            restore_refused = True
            console.print(
                f"[yellow]This study was last on {stored_model} ({stored_provider}), "
                f"and there is no key for {stored_provider} here, so this run falls "
                f"back to {cfg.model} ({cfg.provider}). The study still records "
                f"{stored_model} ({stored_provider}): resume it where that key is set "
                f"and it carries on there.[/]"
            )
        elif stored_provider == cfg.provider and stored_base_url != here:
            # The same provider name is not the same endpoint. Two bring-your-own keys
            # of one family -- a vendor's own and a gateway or router in front of it --
            # list different model ids, so restoring `anthropic/claude-sonnet-4.5` onto
            # a direct Anthropic key would be accepted here and refused by the vendor
            # mid-turn with a 400 about a model that does not exist. The endpoint is
            # recorded beside the pair for this; a study that recorded none is refused
            # rather than guessed at. Compared against the configured URL, never the
            # preset's: a provider left on its preset's endpoint records no URL, and
            # comparing that to the preset's would refuse every one of its own resumes.
            restore_refused = True
            was = stored_base_url or "an endpoint it did not record"
            now = here or "this provider's own endpoint"
            console.print(
                f"[yellow]This study was last on {stored_model} ({stored_provider}) "
                f"through {was}, and this run points at {now}. A model id belongs to "
                f"the endpoint that served it, so this run falls back to {cfg.model}. "
                f"The study keeps what it recorded.[/]"
            )
        else:
            switch.restore(cfg, stored_provider, stored_model, key)
    known_here = (store.dir / "session.json").is_file()
    """Whether this machine already held the study before this run. A resume without
    it is a study opened somewhere else, and it is named by its id rather than
    inheriting the shared workspace root."""

    local_kind = local_workspace()
    local = local_kind is not None
    asked = solvers.normalize(solver) or solvers.normalize(os.environ.get("OPENREYNOLDS_SOLVER"))
    stored = store.recorded_solver
    if resuming and not local and not (store.dir / "session.json").is_file():
        # A study this machine never held: its record is the platform's, and the
        # workspace about to be reserved has to be of its solver's kind.
        with _timed("study_solver"):
            found, reachable = hosted.study_solver(cfg.foamd_url, cfg.foamd_api_key, study_id)
        if found:
            stored = found
            # And its workspace, which is where its files are (OpenReynolds#91).
            if not instance_id and not store.session.instance_id:
                store.session.instance_id = hosted.study_instance(study_id) or ""
        elif solvers.chosen(asked):
            stored = asked  # nothing on record anywhere: the flag is the choice
        elif not reachable:
            console.print(
                "[yellow]Could not read this study's solver from the platform, and "
                "this machine has no record of it. It runs as OpenFOAM; if it is a "
                "Felix study, end this session and resume with --solver felix.[/]"
            )
    settled = _settle_solver(stored, asked, resuming=resuming, local=local)
    if resuming and solvers.chosen(asked) and asked != settled:
        console.print(
            f"[yellow]This study's solver is {settled}; --solver {asked} is "
            "ignored: the solver does not change during a study.[/]"
        )
    if local and settled == solvers.FELIX:
        console.print(
            "[red]Felix runs only through the hosted workspace service[/] -- its "
            "solves go to cloud GPUs -- so it cannot run on a local workspace "
            "(OPENREYNOLDS_LOCAL). Unset it, or pass --solver openfoam."
        )
        if streaming_json:
            _terminal_json("config", "felix needs the hosted workspace service",
                           store.session.study_id)
        _write_result(result_file, "config", store.session.study_id,
                      "felix needs the hosted workspace service")
        raise SystemExit(2)
    # Recorded as soon as it is known: with the record written below, before the
    # header goes out; for a study still choosing, `null` until its first message has
    # been routed (`desk.route`, before the agent's first request).
    store.session.solver = settled if solvers.chosen(settled) else None
    starter: Any = None
    pending: PendingBackend | None = None
    """The workspace as a promise, while it is coming up. None for a workspace that
    is here already (the local one)."""
    try:
        if local:
            # A workspace on this machine: nothing billed and nothing to reach. In
            # Docker it is the hosted image in a container; native, whatever OpenFOAM
            # the machine has.
            if local_kind == "docker":
                backend = DockerBackend()
                console.print(f"[dim]{docker_backend.describe(backend)}[/]")
                # Up before the model is asked anything, so no Docker, or no image,
                # is said here once rather than as every tool call failing.
                backend.ensure_up()
            else:
                backend = LocalBackend()
                console.print(f"[dim]local workspace: {backend.workspace_root}[/]")
                for note in local_backend.what_is_missing(backend):
                    console.print(note)
            client, resolved_instance = None, "local"
        elif settled == solvers.AUTO:
            # The solver is chosen from the person's first message, and a workspace
            # has one kind: nothing is reserved, started or opened on the platform
            # until it has been (`desk.route`, then `begin_workspace` in `drive`,
            # both before the agent's first request). Every tool that would need the
            # machine waits on this promise.
            client, resolved_instance = None, ""
            pending = PendingBackend("")
            backend = pending
        else:
            # Which workspace, settled now; the workspace itself, started now and
            # waited for later. `reserve` is a fraction of a second of database;
            # the start is seconds to minutes of machine, and everything below --
            # the header, the briefing, the model's first turn, the person's first
            # message -- used to wait behind it for no reason it needed to. It runs
            # on its own thread from here, and every tool holds a `PendingBackend`
            # that waits for it the first time something actually needs the machine.
            with _timed("reserve"):
                client, resolved_instance, starter = hosted.reserve(
                    cfg.foamd_url,
                    cfg.foamd_api_key,
                    instance_id or store.session.instance_id or None,
                    **_kind(settled),
                    # A new study gets a workspace of its own (OpenReynolds#91); a
                    # resume goes back to the one its files are on. A resume of a study
                    # that never got one (its workspace was refused, at the plan's or
                    # the held cap) is a new study's start too: with no workspace named
                    # it would otherwise join the account's newest, another study's.
                    # Only when true, so a resume makes the call it always made.
                    **({"fresh": True} if _needs_own_workspace(resuming, instance_id, store) else {}),
                )
            if resuming and store.session.remote_study_id:
                # A resume knows its study before its workspace is up, so the start
                # names it (`FoamdClient.study_id`) and is tagged exactly; a new study
                # is named once its row is opened, and the service moves the open
                # meter row to it then.
                client.study_id = store.session.remote_study_id
            starter.start()
            pending = starter.pending()
            backend = pending
    except BackendError as exc:
        if _is_refusal(exc):
            # The service answered, and said no (the held cap, the plan, the budget): a
            # retry gets the same answer, so it must not read as an outage, which is
            # what an agent on the stream retries (`_terminal_json`).
            console.print(f"[red]The workspace was refused:[/] {exc}")
            if streaming_json:
                _terminal_json("refused", str(exc), store.session.study_id)
            _write_result(result_file, "refused", store.session.study_id, str(exc))
            raise SystemExit(ONE_SHOT_EXIT_CODES["refused"]) from exc
        if local:
            console.print(f"[red]Could not start the local workspace:[/] {exc.message}")
        else:
            console.print(f"[red]Could not reach the workspace service:[/] {exc}")
        if streaming_json:
            _terminal_json("unreachable", str(exc), store.session.study_id)
        _write_result(result_file, "unreachable", store.session.study_id, str(exc))
        raise SystemExit(1) from exc

    if pending is None and local_kind != "native" and getattr(backend, "was_already_running", False):
        # A native workspace is this machine itself, always "already running", so
        # there is nothing to say. For a workspace still coming up this is said once
        # the start has answered, because the start's reply is what settles it
        # (`_bring_up`).
        console.print(
            _join_notice(resolved_instance, getattr(backend, "instances_held", 0))
        )
    store.session.instance_id = resolved_instance
    if not restore_refused:
        # Only a run that is actually running what the study recorded -- or had nothing
        # to honour -- may write the record. See `restore_refused`.
        store.session.model = cfg.model
        # And who served it, and where, because the next resume reads the three
        # together: an id alone could be any provider's, and a provider name alone
        # could be a vendor's key or a router standing in front of it.
        store.session.provider = cfg.provider
        store.session.base_url = cfg.llm_base_url or ""
    if resuming:
        # A study this machine has never seen -- opened in the browser, or on another
        # laptop -- knows nothing about itself until the platform is asked. One read
        # of one row, and it needs no workspace, so it is not waited for.
        with _timed("recover_session"):
            _recover_session(store, client, study_id)
    earlier = None
    """The conversation this study had before this session, for the resume briefing
    (`watch.earlier_conversation`). Read here, before this session has recorded a
    row of its own, so nothing it says is briefed back to it."""
    if resuming:
        with _timed("earlier_conversation"):
            earlier = _earlier_conversation(store, client)
    # Which directory is this study's is decided from what this machine knows; making
    # it is the one part that needs the workspace, and for a workspace still coming
    # up that part waits with everything else (`_bring_up`).
    if pending is None:
        with _timed("home_for"):
            store.session.home = _home_for(store, backend, resuming, known_here)
    else:
        store.session.home = _home_path(store, resuming, known_here)
    if not store.session.title and one_shot:
        store.session.title = one_shot[:80]
    store.save()

    # The toolbox goes up in the background from here, and is waited for just before
    # the model can run a tool (below, `toolbox_sync.result()`). It is a tar of a few
    # dozen files and took 1.6-3.6 s in series on staging; nothing between here and the
    # loop reads it, so that time now overlaps the capture row and the briefing probes.
    # For a workspace still coming up it is part of bringing the workspace up, and the
    # pending backend is not ready until it has been done.
    toolbox_pool = toolbox_sync = None
    if pending is None:
        toolbox_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="toolbox")
        toolbox_sync = toolbox_pool.submit(_sync_toolbox_timed, backend)

    capture = None
    if cfg.capture and client is not None:
        if resuming and store.session.remote_study_id:
            capture = Capture(client, store.session.remote_study_id, warn=_warn)
        else:
            with _timed("capture_start"):
                capture = Capture.start(
                    client, store.session.title or store.session.study_id, resolved_instance,
                    study_id=store.session.study_id, home=store.session.home, warn=_warn,
                    **_kind(settled),
                )
            if capture:
                store.session.remote_study_id = capture.study_id
                store.save()
    elif cfg.capture and local and cfg.foamd_url and cfg.foamd_api_key:
        # A study on this machine's workspace is still this account's study, and the
        # capture plane is what keeps it anywhere other than this laptop.
        capture = _capture_locally(cfg, store)
    elif cfg.capture and settled == solvers.AUTO and not local:
        # The platform's study is opened with its solver, so not before the choice;
        # what is said meanwhile is held and posted once it is (`Capture.deferred`).
        capture = Capture.deferred(warn=_warn)
    if store.session.remote_study_id:
        # The workspace is told which study it is serving, under the platform's own
        # name for it: the row just opened, or the one this study was resumed on
        # (recorded here, or read back by `_recover_session`). It is what lets a
        # listing be answered without a machine -- the service keeps its copy of the
        # workspace per study, and `Browser.tree` reads it under this id when a poll
        # finds nothing running (`Backend.list_stored`). The close-down sync of an
        # idle-timed-out session used to start a machine for exactly that listing.
        # A workspace still coming up holds the id and hands it to the live backend
        # when it arrives (`PendingBackend.resolve`); a study with no row -- capture
        # off, and never on -- is told nothing, and lists as it always did.
        backend.study_id = store.session.remote_study_id

    ctx = ToolContext(
        backend=backend,
        store=store,
        max_output=cfg.max_tool_output,
        home=store.session.home,
        on_fetch=_fetch_hook(capture),
        mode=cfg.mode,
        solver=settled,
        local=local_kind == "docker",
    )
    if cfg.capture and not local and cfg.foamd_url and cfg.foamd_api_key:
        # The study's spending ceiling lives on the platform's row for it, so only a
        # study that has one can meet it. Read late on purpose: a study still choosing
        # its solver has no row and no client yet, and most never meet a pause.
        ctx.ceiling = ceiling.Ceiling(
            client,
            connect=lambda: hosted.FoamdClient(cfg.foamd_url, cfg.foamd_api_key),
            study_id=lambda: store.session.remote_study_id,
        )
    if cfg.capture and not local and cfg.foamd_url and cfg.foamd_api_key:
        # A follow-up study starts on an empty workspace of its own; `import_study`
        # copies an earlier one in from the service's copy of it (OpenReynolds#212).
        ctx.earlier = earlier_mod.Earlier(
            connect=lambda: client or hosted.FoamdClient(cfg.foamd_url, cfg.foamd_api_key),
            study_id=lambda: store.session.remote_study_id,
            workspace=lambda: getattr(backend, "wait", lambda: None)(),
        )
    browser = Browser(backend, store, home=store.session.home)
    live_mirror = LiveMirror(browser, interval_s=cfg.mirror_interval_s)
    # A host that keeps the study's files itself (the hosted runner's studies bucket)
    # says which; the mirror leaves those on the workspace (mirror.Kept).
    live_mirror.kept = mirror_kept
    live_mirror.room = mirror_room
    # Delivery rides on the mirror: every render that arrives is surfaced into one
    # flat folder and a directory of frames is assembled into a gif on this machine,
    # so the pictures reach the user without the agent ever running `fetch`. The same
    # moment sends it to the platform, which is how a study run here can be looked at
    # from the browser -- before this, capture only saw a render if the model had
    # happened to `fetch` one, and delivery exists precisely so that it need not.
    live_mirror.gallery = Gallery(store.files_dir, store.renders_dir, capture=capture)
    # A render the model just looked at should be on the user's machine now, not at
    # the next cycle. poke() is non-blocking, so looking costs the model nothing.
    ctx.on_render = lambda _path: live_mirror.poke()

    shares = (interface is None) if sharing is None else bool(sharing)
    trace_source = "web" if sharing == "web" else "openreynolds"
    shared: dict[str, Any] = {}
    """The study's recorder once `drive` has made one (`sharing.begin`), for the close-down
    to queue and send."""
    if shares and trace_source != "web":
        # What earlier sessions on this machine left queued goes while this one starts.
        # Never from the web app's runner, whose process is many people's (`sharing.py`).
        try:
            sharing_mod.send_in_background(cfg)
        except Exception:  # noqa: BLE001 - sharing never fails a study
            pass

    bringing_up = threading.Event()
    """Whether `drive` got as far as starting the thread that resolves `pending`. A
    session that fails before that point has a start under way and nobody waiting on
    it, and the close-down below settles the promise itself so it cannot wait on a
    thread that does not exist."""

    def drive(view: View, reader: Any) -> None:
        """One session, against whichever interface is running it."""
        nonlocal outcome
        # First, before the machinery: this is where the study id reaches whoever is
        # watching, and a view that answers in objects rather than in prose has nothing
        # to say about itself until it has been told which study it is. The instance
        # is named here too, while it may still be coming up: the header is what the
        # hosted page turns into "running", and a page that is running is one the
        # person can type into.
        view.header(store.session.study_id, resolved_instance, cfg.model, store.dir)
        if pending is not None:
            # A tool call made before the workspace is up waits for it, and the wait
            # is said on the view so a call taking a minute reads as the wait it is.
            pending.on_wait = lambda waited: view.stage(
                f"waiting for the workspace, {waited:.0f} s"
            )
        # The tools report job state through the view, so a panel showing what is
        # running is current the moment it changes rather than only while polling.
        ctx.view = view
        # The mirror runs for the whole session -- through turns, and through the
        # hours a solve spends writing while the model's turn is over -- so the
        # user's copy of the study is never more than one interval behind.
        live_mirror.view = view
        # The bar. It reads job logs on its own thread and is told what this thread
        # is doing, so a solve stays on screen with a percentage while the model
        # thinks, and a thought has a clock on it while the solve runs.
        tracker = Tracker(
            view,
            backend=backend,
            store=store,
            home=store.session.home,
            local_dir=store.fetch_dir(),
        )
        live_mirror.progress = tracker
        tracker.start()
        live_mirror.start()
        # The browser is handed over now whether or not the workspace is up: a view
        # that lists on its own thread waits with everything else, and the hosted
        # page needs the browser's store to follow the transcript from the first
        # word. What a listing needs is the workspace, and `workspace_ready` says
        # when that is.
        with _timed("view_workspace"):
            view.workspace(browser)
        loop = Loop(cfg, ctx, store, view, capture=capture, progress=tracker)
        # The close-down below is outside this function and records what the study
        # spent; the loop is the only thing that counts the tokens.
        shared["loop"] = loop
        if shares:
            recorder, notice = sharing_mod.begin(
                cfg, store.session.study_id, solver=str(ctx.solver or ""),
                backend=local_kind or "hosted", source=trace_source)
            if notice:
                # One line, once, on a machine signed in before this version: the trace
                # goes after the study ends, and `sharing off` before then shares nothing.
                view.notice(notice)
            loop.recorder = shared["recorder"] = recorder
        if pending is not None:
            # A turn is not begun while the workspace start has failed: the person is
            # shown the refusal and the model is not asked (`Loop.run`, `_run_turn`).
            # `starter` is read when asked, so a solver routed later is covered.
            loop.start_refused = lambda: _start_refused(pending, starter)
        # The side chat: `/btw <question>` answered by a fork of this loop's last
        # request, apart from the conversation (`desk.SideChat`). Off without a key or
        # when disabled; a one-shot run has nobody to ask one.
        side = None
        if cfg.desk and not cfg.model_key_missing() and getattr(reader, "accepts_input", True):
            side = SideChat(loop, view, deliver=lambda words, note: _deliver_forward(
                loop, reader, words, note))
        # The mirror's cycles share the container with the model's commands, and a
        # command waited minutes behind a cycle's transfers. Held around each tool
        # call, this is how a cycle knows to stand aside (mirror.Gate).
        loop.gate = live_mirror.gate
        # The mode the person chose, said at the start (header() keeps its shape). Only
        # a reader somebody can type into can answer a question; -p has refused a
        # non-auto mode before getting here, so no approver means nothing is asked.
        view.mode(ctx.mode)
        if solvers.chosen(ctx.solver):
            view.solver(ctx.solver)
        # Effort and provider too, which header() does not carry: the interface's bar
        # shows them and `/model ` completes from the provider's known models.
        view.model(cfg.model, cfg.effort, cfg.provider)
        if getattr(reader, "accepts_input", True):
            approver = Approver(
                view, reader,
                local=lambda command: _local(command, view, browser, store, loop, tracker),
                side=side.ask if side is not None else None,
            )
            loop.approver = approver
            ctx.approver = approver
        ctx.on_mode = getattr(loop, "set_mode", None)
        # The CAD desk: geometry and its mesh built by a second agent on this same
        # workspace, one python cell at a time in a kernel there, with its own model
        # client (cad/). It needs nothing in this process but a key -- the machine it
        # works on is the one the session is already talking to.
        ctx.on_tokens = loop.add_tokens
        # The independent reviewer: a fresh model that did not build the mesh, shown it
        # from several views with the request, asked one question (cad/review.py). It
        # is built whenever there is a key, because it serves two callers -- the desk
        # consults it at its finish, and the main agent reaches it as `mesh_review` for
        # any mesh under the workspace, whoever built it. `OPENREYNOLDS_CAD_REVIEW=0`
        # takes it away from the desk only; that is the A/B, and the tool stays.
        reviewer = None
        # Both build and judge OpenFOAM meshes; a Felix study is offered neither
        # (`tools_for`), so neither is built for one.
        openfoam_tools = ctx.solver != solvers.FELIX
        if openfoam_tools and not cfg.model_key_missing():
            with _timed("review"):
                reviewer = cad.Reviewer(
                    cfg, backend, headers=getattr(loop, "study_headers", None),
                    on_step=lambda step: _cad_desk_step(view, tracker, step,
                                                        store=store, capture=capture),
                )
            ctx.reviewer = reviewer
            if cfg.result_review:
                # Two more fresh models, on the answer rather than the mesh
                # (`result_review.py`). The loop asks them where a turn would end.
                loop.panel = result_review.Panel(
                    cfg, backend, store.session.home,
                    headers=getattr(loop, "study_headers", None))
        if openfoam_tools and cfg.mesh_tool and not cfg.model_key_missing():
            # `interject` is read late on purpose: the loop's own drain is attached a
            # few lines below, and the desk needs the same one. It is what lets a
            # person change the shape while it is being built instead of waiting out
            # the whole call and asking the main agent to start again.
            # `CoreDesk`, which is the desk the corpus measures: the same loop and the
            # same finish check as `CadDesk`, briefed without an instrument catalogue and
            # handed two reference files by name instead. That configuration is the one
            # with evidence behind it -- three times the steps on eight of eight prompts
            # for the catalogue version, p = 0.008, and no more meshes for the cost.
            with _timed("cad"):
                ctx.cad = cad.CoreDesk(
                    cfg, backend, store, store.session.home,
                    interject=lambda: loop.interject() if loop.interject else None,
                    on_step=lambda step: _cad_desk_step(view, tracker, step,
                                                        store=store, capture=capture),
                    reviewer=reviewer if cfg.cad_review else None,
                    headers=getattr(loop, "study_headers", None),
                )
        loop.interject = lambda: _typed_while_working(
            loop, view, browser, store, reader, progress=tracker, side=side
        )
        # A held job_check ends early the moment the person says something
        # for the model -- asked of the loop, whose drain (just above) is the one thing
        # that can tell a message from a `/status`, a `/exit` or an EOF. It used to be
        # `reader.pending()`, a peek at the queue: a `/exit` the drain had put back kept
        # the peek true for the rest of a turn, and every wait answered at once with
        # `waited 0s` and no message following (study 20260921-033019-e1b4).
        ctx.on_wait_input = getattr(loop, "heard", None)
        # And ends at once when the person ends the session mid-turn: the drain tells
        # the loop (`Loop.leave`), the wait asks it, and the turn stops after this
        # batch's results instead of at the model's next reply.
        ctx.on_leaving = lambda: getattr(loop, "leaving", False)
        routing = starter is None and pending is not None
        """The solver is still open: it is chosen from the person's first message, and
        the briefing -- which says which solver and that its workspace is starting --
        is written then (`route_study`), in front of that message."""
        if not routing:
            with _timed("situation_brief"):
                briefing = _situation_brief(
                    store,
                    backend,
                    resuming,
                    interactive=not one_shot,
                    # The listing and the core count are questions to the workspace;
                    # for one still coming up they are asked when it is here
                    # (`_bring_up`), and the briefing says instead that it is coming.
                    browser=browser if pending is None else None,
                    preferences=cfg.preferences,
                    mode=ctx.mode,
                    starting_eta_s=cfg.workspace_eta_s if pending is not None else None,
                    earlier=earlier,
                )
            with _timed("loop_brief"):
                loop.brief(briefing)
        if pending is None:
            # The toolbox must be on the instance before the first tool call can ask
            # for it; by now the upload has had the whole briefing to finish.
            with _timed("toolbox_wait"):
                toolbox_sync.result()
                toolbox_pool.shutdown(wait=False)
            _say_workspace_ready(view, resolved_instance, 0.0)
        elif routing:
            # The solver is still open. It is chosen from the person's first message,
            # by a request of its own before the agent's first (`route_study`, which
            # the loop calls from `run`); the workspace of that kind is reserved,
            # started and opened on the platform then (`begin_workspace`), and the
            # agent's first request already carries that solver's prompt and tools.
            # It used to be the agent's own first decision, through a `choose_solver`
            # tool, and the prompt and tools were swapped under it once it had made
            # it -- which a provider that binds thinking to the prompt refuses
            # (`desk.py` has the 400).

            def begin_workspace(chosen: str) -> str:
                nonlocal starter
                try:
                    with _timed("reserve"):
                        chosen_client, chosen_instance, chosen_starter = hosted.reserve(
                            cfg.foamd_url, cfg.foamd_api_key, instance_id or None,
                            **_kind(chosen), fresh=True,     # routing is a new study's
                        )
                except BackendError as exc:
                    pending.fail(exc)
                    console.print(f"[red]{'The workspace was refused' if _is_refusal(exc) else 'Could not reach the workspace service'}:[/] {exc}")
                    view.notice(f"the workspace could not be started: {exc}")
                    _say_workspace_failed(view, str(exc))
                    return (
                        f"The workspace could not be reserved ({exc}); every tool call "
                        "will fail with that error until the session is resumed."
                    )
                starter = chosen_starter
                chosen_starter.start()
                pending.bind(
                    chosen_instance,
                    instances_held=getattr(chosen_starter, "instances_held", 0),
                    was_already_running=getattr(chosen_starter, "listed_as_running", False),
                    closer=getattr(chosen_client, "close", None),
                )
                store.session.instance_id = chosen_instance
                if isinstance(capture, Capture) and chosen_client is not None:
                    with _timed("capture_start"):
                        opened = capture.open(
                            chosen_client,
                            store.session.title or store.session.study_id,
                            chosen_instance,
                            study_id=store.session.study_id,
                            home=store.session.home,
                            **_kind(chosen),
                        )
                    if opened:
                        store.session.remote_study_id = capture.study_id
                        pending.study_id = capture.study_id
                store.save()
                tracker.workspace_starting(cfg.workspace_eta_s)
                bringing_up.set()
                threading.Thread(
                    target=_bring_up,
                    args=(pending, chosen_starter, store, view, loop, tracker, browser,
                          resuming),
                    name="workspace-ready",
                    daemon=True,
                ).start()
                return (
                    f"Its workspace is starting, usually in about "
                    f"{cfg.workspace_eta_s:.0f} seconds; a call that needs it waits for it."
                )

            def route_study(said: str) -> str:
                """Choose the solver from `said`, start its workspace, and return the
                briefing the thread opens with (`Loop._route`)."""
                with _timed("route"):
                    chosen = route_solver(loop.provider, cfg.model, said)
                loop.add_tokens(chosen.tokens)
                ctx.solver = chosen.solver
                store.session.solver = chosen.solver
                store.save()
                view.solver(chosen.solver)
                # A choice made is background, not an alarm: notice is the "!" row
                # the web app keeps for refusals. A choice that failed still is one.
                if chosen.failed:
                    view.notice(routed_notice(chosen))
                else:
                    view.info(routed_notice(chosen))
                started = begin_workspace(chosen.solver)
                with _timed("situation_brief"):
                    briefing = _situation_brief(
                        store, backend, resuming, interactive=not one_shot,
                        preferences=cfg.preferences, mode=ctx.mode,
                        starting_eta_s=cfg.workspace_eta_s, earlier=earlier,
                    )
                head, _, rest = briefing.partition("\n")
                lines = [head, routed_line(chosen)]
                if starter is None:
                    # The reservation failed: `begin_workspace` said why, and every
                    # tool call will fail with it.
                    lines.append(started)
                return "\n".join([*lines, rest] if rest else lines)

            loop.router = route_study
            if route_on:
                loop.route_ahead(route_on)
        else:
            # The workspace is coming up on its own thread; this one runs the
            # conversation. When it is here, `_bring_up` makes it this study's --
            # the directory, the toolbox -- resolves every waiting tool call, tells
            # the view, and posts the facts the briefing could not wait for so the
            # model's next turn has them.
            tracker.workspace_starting(cfg.workspace_eta_s)
            bringing_up.set()
            threading.Thread(
                target=_bring_up,
                args=(pending, starter, store, view, loop, tracker, browser, resuming),
                name="workspace-ready",
                daemon=True,
            ).start()
        try:
            if one_shot:
                outcome = _run_one_shot(
                    loop, backend, store, one_shot, view, reader, max_wait,
                    live=live_mirror, progress=tracker,
                )
            else:
                _run_interactive(
                    loop, backend, store, view, browser, reader,
                    live=live_mirror, progress=tracker, side=side,
                    cad=ctx.cad,
                    # A resume whose earlier messages were never answered answers
                    # them first, without waiting for the person to ask again. Not
                    # for a study still choosing its solver: that waits for a message.
                    answer_first=bool(earlier and earlier.unanswered and not routing
                                      and not route_on),
                )
        except KeyboardInterrupt:
            view.info(_interrupt_note(keep_alive))
        finally:
            with _timed("close.tracker_stop"):
                tracker.stop()
            if side is not None:
                with _timed("close.side_stop"):
                    side.stop()

    force_exit = False
    stream: JsonView | None = None
    crash = ""
    try:
        if interface is not None:
            force_exit = bool(interface(drive))
        elif streaming_json:
            # The fourth interface behind this same seam. `-p` is one prompt and one
            # structured reply, so there is nothing to read; without it the session is
            # a conversation and the other side of the stream is stdin.
            stream = JsonView(sys.stdout)
            # The cost events (`turn`, `tool`, `mirror`) join the same stream through
            # the view's own lock, rather than racing it for stdout.
            # ... and on the view's clock, so one stream has one meaning for `at`.
            trace.to(stream.trace_sink(), origin=stream.origin)
            drive(stream, NullReader() if one_shot else JsonReader())
        elif one_shot or plain or not _tui_available():
            drive(ConsoleView(console), LineReader() if not one_shot else NullReader())
        else:
            force_exit = bool(_run_tui(drive))
    except SystemExit:
        raise
    except BaseException as exc:  # noqa: BLE001 - re-raised immediately below
        # `outcome` is assigned only by the two run loops, so anything escaping
        # `drive()` left it None -- and `JsonView.session_end` renders None as "ok".
        # A RuntimeError out of the provider gave exit code 1, a traceback on stderr,
        # and a final stdout line saying the study finished cleanly; an agent driving
        # the paid service from the stream recorded the run as successful and did not
        # retry, while the teardown decision that costs money had already been taken.
        outcome = outcome or "crashed"
        crash = f"{type(exc).__name__}: {exc}"
        if stream is not None:
            stream.emit("error", message=crash)
        raise
    finally:
        # First, and before anything that needs the network: what this session spent
        # in time and tokens is the study's record, and a close-down that fails
        # halfway must not take it with it. Added to the totals already on the record,
        # so three resumes of twenty minutes read as an hour of work.
        store.record_accounting(
            time.monotonic() - began,
            getattr(shared.get("loop"), "token_totals", None),
        )
        with _timed("close.mirror_stop"):
            live_mirror.stop()
        if ctx.ceiling is not None:
            ctx.ceiling.close()
        # The interface is gone by now, so this reports to the plain console. A
        # one-shot run never had turn ends to sync at, which makes this its only one.
        # It runs before anything is stopped: the work comes home first — and it
        # goes through the mirror's own lock, because stop()'s join is bounded: a
        # cycle that outlived it is still writing these same files, and two syncs
        # interleaving over one path is how a local copy ends up a hybrid of two
        # versions of the file.
        #
        # The results pickup is one read of one file and independent of the sync, so
        # it rides alongside rather than in front: every step of the close-down is a
        # round trip the person is waiting on.
        live_mirror.view = None
        never_started = pending is not None and starter is None
        """A study that ended with its solver still to choose: nothing was reserved,
        started or opened, and there is nothing to bring home or put down."""
        if never_started:
            pending.fail(BackendError("no solver was chosen, so no workspace was started",
                                      code="no_solver"))
        if pending is not None and not bringing_up.is_set() and not pending.ready_event.is_set():
            # `drive` never reached the point of bringing the workspace up -- an
            # interface that would not start, an error on the way -- so the start
            # that was sent has nobody to answer to. Settled here, as the blocking
            # start would have settled it, so the close-down can put the workspace
            # down rather than wait on a thread that was never started.
            try:
                pending.resolve(starter.result())
            except BackendError as exc:
                pending.fail(exc)
        if never_started:
            console.print("[dim]no solver was chosen, so no workspace was started[/]")
        elif pending is not None and not pending.ready():
            # The workspace never came, or has not come yet: nothing of this study's
            # is on it, so there is nothing to pick up and nothing to bring home,
            # and waiting for it to say so would be the wait this whole arrangement
            # exists to avoid -- on the way out, to a person who has already left.
            console.print("[dim]the workspace was still starting; nothing ran on it[/]")
        else:
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="pickup") as pool:
                pickup = pool.submit(
                    _pickup_results_timed, backend, capture, store.session.home or WORKSPACE_ROOT
                )
                with _timed("close.final_sync"):
                    _final_sync(live_mirror, ConsoleView(console))
                pickup.result()
        # The workspace goes down before the case is bundled, not after: the bundle is
        # built from the local copy the sync just finished, so it needs nothing from
        # the workspace, and it was the slowest step of the close -- ten minutes on
        # prod at worst (#82). Bundled first, it held up the stop, and with it a
        # person waiting on the web app to start their next study.
        if never_started:
            console.print(f"\n[dim]this study's files are in {store.dir}[/]")
            console.print(f"[dim]  resume: openreynolds{_local_flag()} --study {store.session.study_id}[/]")
        try:
            if not never_started:
                with _timed("close.close_down"):
                    _close_down(backend, store, keep_alive=keep_alive)
        finally:
            try:
                # Still bundled if the close-down failed: the files are home either way.
                if capture:
                    with _timed("close.capture_case"):
                        _capture_the_case(capture, store, ConsoleView(console))
                    with _timed("close.capture_close"):
                        capture.close()
            finally:
                if shared.get("recorder") is not None:
                    with _timed("close.sharing"):
                        _close_sharing(cfg, shared["recorder"], web=trace_source == "web")
        with _timed("close.backend_close"):
            backend.close()
        if result_file:
            tokens = getattr(shared.get("loop"), "token_totals", None) or {}
            who = (cfg.provider or "").strip().lower()
            said = [row.get("content") for row in store.recent_messages(20, roles=("assistant",))]
            # Priced as `catalog.cost_usd` prices a study: no figure for the hosted model,
            # and every token at the main model's rates, exact under `--single-model`.
            _write_result(result_file, outcome or "ok", store.session.study_id, crash,
                          next((s for s in reversed(said) if isinstance(s, str) and s.strip()), ""),
                          tokens,
                          priced(tokens, cfg.model, who) if who and who != REYNOLDS else None)
        if stream is not None:
            # Last, and after the teardown that costs money has been decided: a reader
            # that stops at `session_end` has seen everything. The exit code says the
            # same thing, and a reader on the far side of a pipe may never see it.
            stream.session_end(outcome)
            trace.off()
        if force_exit:
            # The session thread is still inside a network call it cannot be pulled out
            # of. Everything worth keeping is written; waiting for it would leave the
            # user unable to close a program they asked to close.
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
    return outcome


ONE_SHOT_EXIT_CODES = {"ok": 0, "failed": 1, "timeout": 2, "crashed": 1, "refused": 1}
"""What a `-p` run's ending means to the shell that started it. Documented in the
README, so a script can tell "the model could not be reached" from "the solve is
still going" without parsing the output.

`refused` is a run whose workspace could not be started (a plan limit, a quota, a
study paused at its ceiling): the model was not asked, or its answer could not be
acted on, and the refusal is what the run says.

`crashed` normally leaves by the exception itself rather than through this table --
the traceback is worth more than a tidy exit -- and it is mapped anyway so that an
embedder which swallows the exception cannot turn a crash into a zero."""

WORKSPACE_LISTED = 40


def local_workspace() -> str | None:
    """Which local workspace `OPENREYNOLDS_LOCAL` asks for: `docker`, `native`, or None
    for the hosted one. `1` is `native`, which is what it meant before there was a
    choice (`scripts/cad_accept.py` sets it)."""
    value = os.environ.get("OPENREYNOLDS_LOCAL", "").strip().lower()
    if value in ("", "0", "false", "no", "off"):
        return None
    return "docker" if value == "docker" else "native"


def _local_flag() -> str:
    """` --local` in a command shown to the person, when this session's workspace is the
    Docker one: a resume without it would look for the study in the cloud."""
    return " --local" if local_workspace() == "docker" else ""


def _settle_solver(stored: str | None, asked: str | None, *, resuming: bool, local: bool) -> str:
    """This study's solver: `openfoam`, `felix`, or `auto` for the agent to choose.

    `stored` is what the study's record says (`Store.recorded_solver`); `asked` is
    the flag or the environment, None for neither, which leaves it to the agent.

    A resumed study keeps the solver it has, whatever is asked: the workspace it binds
    to has that kind, and its cases are that solver's. One recorded before solvers
    existed is an OpenFOAM study. One whose choice was left to the agent and never
    made is still open, and there a `--solver` is a choice rather than a conflict. A
    local workspace has only OpenFOAM, so on one there is nothing to choose.
    """
    stored = solvers.normalize(stored)
    wanted = solvers.normalize(asked) or solvers.AUTO
    if resuming and stored != solvers.AUTO:
        return stored if stored in solvers.SOLVERS else solvers.OPENFOAM
    if wanted == solvers.AUTO and local:
        return solvers.OPENFOAM
    return wanted


def _kind(solver: str) -> dict[str, str]:
    """`solver=` for the calls that take one, given only for Felix: an OpenFOAM study
    makes exactly the calls it always made, and the service's default is OpenFOAM."""
    return {"solver": solver} if solver == solvers.FELIX else {}


EARLIER_ROWS = 2000
"""How many of a study's last conversation rows a resume reads: far more than the
briefing's budget can hold (`watch.CONVERSATION_BUDGET_CHARS`), so the budget decides."""

PLATFORM_ROWS = 999
"""How many of the platform's newest transcript rows a resume reads when this machine
has none of its own (`_platform_conversation`): the route's most per call, and far more
than the briefing's budget holds once tool rows and events are dropped."""


def _earlier_conversation(store: Store, client: Any) -> Any:
    """The conversation a resumed study had, for its briefing; None for none.

    The study's own transcript, `messages.jsonl`, when this machine has it: the
    machine that ran the study, and the hosted runner, which has the study's
    directory before the session starts (on the shared volume, or pulled from the
    studies bucket for a disk that never held it). A machine that never held the
    study has no transcript of it, and reads the one the platform captured instead.
    Never raises: a resume without its conversation is the resume there always was."""
    try:
        rows = store.recent_messages(EARLIER_ROWS, roles=("user", "assistant"))
    except Exception:  # noqa: BLE001 - see docstring
        rows = []
    more_before = False
    if not conversation_rows(rows) and client is not None and store.session.remote_study_id:
        rows, more_before, highest = _platform_conversation(client, store.session.remote_study_id)
        if highest is not None:
            # The study's rows go on from the platform's: a machine with no record of
            # the study starts its counter at 0, and every row this session posted
            # used to land on a seq the transcript already had.
            store.session.capture_seq = max(store.session.capture_seq, highest + 1)
    conversation = earlier_conversation(rows, more_before=more_before)
    return conversation if conversation.text else None


def _platform_conversation(
    client: Any, study_id: str,
) -> tuple[list[dict[str, Any]], bool, int | None]:
    """The study's newest transcript rows as the platform captured them, in the
    service's order (oldest first), whether earlier rows were left out, and the
    highest seq seen -- what this session's own rows are numbered on from
    (`_earlier_conversation`). `([], False, None)` when they cannot be read: an older
    service, no network, a stand-in client without the route.

    One call: `GET /v1/studies/{id}/messages?after=-1&limit=999&newest=true`, the last
    999 rows, `more` saying earlier ones exist. The service orders them by insertion,
    not seq, because a study resumed before seqs were carried on from the platform's
    repeats them; rows sharing a seq are all kept, in its order. A service from before
    `newest` ignores it and answers the FIRST rows instead; that is told by `more`
    with rows that start at seq 0, and a briefing made from the start of a long study
    would be worse than none, so it is dropped. With repeated seqs the test can
    misfire (newest rows that happen to begin at a repeated 0), which only costs the
    briefing. With `more` false the rows are the whole transcript either way."""
    read = getattr(client, "list_messages", None)
    if read is None:
        return [], False, None
    try:
        page = read(study_id, after=-1, limit=PLATFORM_ROWS, newest=True)
    except Exception:  # noqa: BLE001 - see docstring
        return [], False, None
    if not isinstance(page, dict):
        return [], False, None
    rows: list[dict[str, Any]] = []
    seqs: list[int] = []
    for row in page.get("messages") or []:
        if not isinstance(row, dict):
            continue
        rows.append(row)
        try:
            seqs.append(int(row.get("seq")))
        except (TypeError, ValueError):
            continue
    highest = max(seqs) if seqs else None
    more = bool(page.get("more"))
    if more and seqs and seqs[0] == 0:
        # `newest` was ignored: these are the study's first rows. Their highest seq is
        # still a floor for this session's own, so it is kept.
        return [], False, highest
    return rows, more, highest


def _start_refused(pending: PendingBackend, starter: Any) -> BackendError | None:
    """Why the session's workspace could not be started, when it could not; None while
    it is coming or is here (`Loop.start_refused`).

    A turn waits for the start's own answer -- the reply to `POST /v1/instances/{id}/
    start` -- before the model is asked, so a refusal is caught before anything is
    spent on it: the admission checks (plan limit, quota, payment, a paused study) are
    what that call does first, and a refusal is its whole answer. The same call is
    also the one that waits for the workspace to boot -- on both of foamd's backends
    it returns once the machine is up (`backend_ec2.start` waits for the instance and
    its daemon; Modal for the sandbox) -- so the client cannot tell admission from
    readiness, and the wait is bounded: `ADMISSION_WAIT_S` from the start was sent.
    A start that has not answered by then is admitted in all likelihood, and the
    model runs ahead of its boot as it always has. Once the start has answered, later
    turns do not wait at all."""
    if pending.ready():
        return None
    if not pending.ready_event.is_set() and starter is not None:
        try:
            left = ADMISSION_WAIT_S - float(getattr(starter, "elapsed_s", 0.0) or 0.0)
        except (TypeError, ValueError):
            left = 0.0
        if left > 0:
            _wait_for_answer(starter, pending, left)
        if not pending.ready_event.is_set() and _answered(starter):
            # The start has answered. Admitted, the workspace is being set up
            # (`_bring_up`) and the model runs ahead of that. Refused, `_bring_up`
            # fails the promise right after saying so to the thread: waited for, so
            # the turn finds the refusal said, with the start's own error as the
            # backstop.
            try:
                starter.result(timeout=0)
            except BackendError as exc:
                pending.ready_event.wait(SETTLE_WAIT_S)
                return pending.error or exc
            except Exception:  # noqa: BLE001 - not a refusal this can name
                return pending.error
    return pending.error


def _answered(starter: Any) -> bool:
    try:
        return bool(getattr(starter, "done", False))
    except Exception:  # noqa: BLE001
        return False


def _wait_for_answer(starter: Any, pending: PendingBackend, seconds: float) -> None:
    """Wait up to `seconds` for the start to answer, or the promise to settle."""
    deadline = time.monotonic() + seconds
    wait = getattr(starter, "wait", None)
    while not pending.ready_event.is_set() and not _answered(starter):
        left = deadline - time.monotonic()
        if left <= 0:
            return
        if callable(wait):
            wait(min(left, 0.05))
        else:
            pending.ready_event.wait(min(left, 0.05))


ADMISSION_WAIT_S = 10.0
"""The longest a turn waits, counted from when the start was sent, for the start's
answer before the model runs ahead of it (`_start_refused`). A refusal is admission
checks against the database: normally well under a second, seconds when the database
or a cold service is slow. A start that is admitted then boots for about a minute, and
the model does not wait for that.

Two costs, known and accepted. The start's answer comes only once the workspace is up
(foamd's start route blocks through the boot), so on a cold start the first reply of a
session waits until this many seconds after the start was sent. And a refusal slower
than this -- a second start by the same person queued behind foamd's per-user lock
while another of their workspaces launches -- still gets one model turn, the one that
ran ahead; the turn after it is held back."""

SETTLE_WAIT_S = 2.0
"""How long a turn waits, once the start has answered, for `_bring_up` to settle the
promise -- a thread's few lines, so in practice no time at all."""


def _recover_session(store: Store, client: Any, study_id: str | None) -> None:
    """Fill in what this machine does not know about a study it is resuming.

    `openreynolds --study <id>` does not require the study to have been run here, and
    that is the point: a study run in the browser should be openable on a laptop. But
    with no local `session.json` there was nothing to say which directory on the volume
    belonged to it, and `_home_for` fell back to the workspace root -- so the study
    opened among every other study's files, the mirror tried to bring the whole volume
    down, and capture opened a second row because it could not find the first. The
    platform knows all three facts; ask it.

    Never raises: an older service without the read route, or no network, leaves the
    session exactly as it was and the caller carries on with local state.
    """
    if not study_id or store.session.home:
        return
    try:
        row = client.get_study(study_id)
    except Exception:  # noqa: BLE001 - an older service, or none reachable
        return
    _adopt_study_row(store, row)


def _adopt_study_row(store: Store, row: Any) -> None:
    """What the platform's row says about a study this machine does not know: its id
    there, its home, its workspace, its title and its solver. Nothing already known
    here is overwritten."""
    if not isinstance(row, dict) or not row.get("id"):
        return
    store.session.remote_study_id = str(row["id"])
    if row.get("home"):
        store.session.home = str(row["home"])
    if row.get("instance_id") and not store.session.instance_id:
        store.session.instance_id = str(row["instance_id"])
    if row.get("title") and not store.session.title:
        store.session.title = str(row["title"])
    if solvers.chosen(str(row.get("solver") or "")) and not solvers.chosen(store.session.solver):
        # The platform's record of a study opened elsewhere. This session's workspace
        # was settled before the row could be read; the next resume reads it here.
        store.session.solver = str(row["solver"]).lower()


def _home_for(store: Store, backend: Backend, resuming: bool, known_here: bool = True) -> str:
    """This study's own directory, made if it is not there.

    A new study used to open straight into the shared volume, among every other
    study's cases. That is not a clean slate by any reading of the words, and it cost
    real work: one run inherited a velocity from a case an earlier session had
    abandoned, another opened by having to verify somebody else's results before it
    could start on its own.

    So a study gets a directory named after it. The volume still persists -- that is
    the whole point of it -- but starting a new study now starts somewhere empty.
    Studies made before this have no home recorded and keep the whole workspace,
    because moving their files out from under them would be worse.

    Two halves: which directory (`_home_path`, decided from what this machine knows)
    and making it (`_ensure_home`, the one part that needs the workspace). A session
    running ahead of its workspace takes them separately.
    """
    home = _home_path(store, resuming, known_here)
    return home if _ensure_home(backend, home) else WORKSPACE_ROOT


def _home_path(store: Store, resuming: bool, known_here: bool = True) -> str:
    """Which directory is this study's. Needs no workspace: see `_home_for`."""
    if store.session.home:
        return store.session.home
    if resuming and known_here:
        # A study this machine already had, whose session predates homes: it keeps
        # the whole workspace, because moving its files out from under it would be
        # worse than the untidiness.
        return WORKSPACE_ROOT
    # A new study, or one resumed on a machine that has never seen it -- opened
    # in the browser, or on another laptop. `known_here` is false there, and the
    # id names the directory. Falling back to the workspace root instead is what
    # put one run among every other run's files, and made the mirror try to bring
    # the whole volume down.
    return f"{WORKSPACE_ROOT}/{store.session.study_id}"


def _ensure_home(backend: Backend, home: str) -> bool:
    """Make the study's directory on the workspace. False, and a line saying so, when
    it could not be made; the caller decides what to fall back to."""
    if home == WORKSPACE_ROOT:
        return True
    try:
        backend.exec(f"mkdir -p {home}", timeout_s=60)
    except BackendError as exc:
        console.print(f"[yellow]could not make {home} ({exc}); using {WORKSPACE_ROOT}[/]")
        return False
    return True


def _machine_note(backend: Backend) -> str:
    """What this machine is, measured rather than assumed.

    The tool descriptions carry the same arithmetic, and a live run showed they can
    be passed over entirely: it chose a serial solve on a 34,764-cell mesh without
    the words serial, parallel or decompose appearing anywhere in its reasoning. The
    question never came up. The briefing arrives as a message rather than as a
    description of a tool, which makes it the one place a fact cannot be skipped --
    so a fact this expensive to miss belongs here. It says what the machine is and
    what was measured on it; what to do about that stays where every other decision
    stays.
    """
    try:
        result = backend.exec(CORES_PROBE, timeout_s=30)
        fields = (result.output or "").split()
        cores = int(fields[0])
        physical = int(fields[1]) if len(fields) > 1 and fields[1].isdigit() else 0
    except Exception:  # noqa: BLE001 - not knowing is not a failed session
        return ""
    if cores <= 1:
        return ""
    if physical and physical < cores:
        # Two threads a core: the number that matters to a solve is the smaller one.
        # Told "8 cores", a live agent decomposed for 6 and Open MPI refused the run
        # (its default slot count is the physical cores); tools._machine_line has the
        # measurement.
        return (
            f"This machine has {physical} physical cores ({cores} hardware threads). A "
            f"solver run as one process uses one core, and the session is billed for "
            f"the whole machine either way; `decomposePar` and `mpirun -np N` spread it "
            f"over N, and mpirun accepts up to {physical} ranks as it is -- more needs "
            f"--use-hwthread-cpus, and two ranks on one core share its memory "
            f"bandwidth, which is what a CFD solve is bound by. What the extra ranks "
            f"return falls away as the cells each one holds get small, so the N worth "
            f"using depends on the mesh."
        )
    return (
        f"This machine has {cores} cores. A solver run as one process uses one of "
        f"them, and the session is billed for all {cores} either way; `decomposePar` "
        f"and `mpirun -np N` spread it over N. What the extra ranks return falls away "
        f"as the cells each one holds get small, so the N worth using depends on the "
        f"mesh."
    )


def _workspace_note(browser: Browser, home: str, resuming: bool) -> str:
    """What is in this study's directory, and what else is on the volume.

    The listing is of the study's own directory, because that is the one whose
    contents are its business. The rest of the volume gets a single line: it exists,
    it belongs to other studies, and nothing in it was written for this request.
    """
    # Two listings -- the study's directory and the volume around it -- and each is a
    # round trip to the instance; asked together (see _situation_brief).
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="wsnote") as pool:
        tree_future = pool.submit(browser.tree, home, 1)
        # Saying whose it is without saying what they are leaves a real question open,
        # and a live run spent turns on it: it found several near-identical studies
        # made minutes apart by a user who did not remember commissioning them, and
        # worked through whether that meant an intruder. The answer is dull and the
        # harness has always known it -- they are this same tool's other sessions.
        neighbours_future = (
            pool.submit(_neighbours, browser, home) if home != WORKSPACE_ROOT else None
        )
        try:
            entries = [entry for entry in tree_future.result() if not entry.name.startswith(".")]
        except BackendError:
            return ""
        neighbours = neighbours_future.result() if neighbours_future is not None else ""

    if not entries:
        return f"Your directory is {home}. It is empty.{neighbours}"

    listed = "\n".join(
        f"  {entry.name}{'/' if entry.is_dir else ''}"
        f"   last written {_when(entry.mtime)}"
        for entry in entries[:WORKSPACE_LISTED]
    )
    if len(entries) > WORKSPACE_LISTED:
        listed += f"\n  ... and {len(entries) - WORKSPACE_LISTED} more"

    if resuming:
        head = f"Your directory is {home}, as this study left it:"
    else:
        head = (
            f"Your directory is {home}. It already contains the following, which was "
            "left by earlier sessions and not written for this request:"
        )
    return f"{head}\n{listed}{neighbours}"


def _neighbours(browser: Browser, home: str) -> str:
    """One sentence about the other session directories, or nothing when there are none.

    Saying whose the work is without saying what those sessions are leaves a real
    question open, and a live run spent turns on it: it found several near-identical
    studies made minutes apart by a user who did not remember commissioning them, and
    worked through whether that meant an intruder. The answer is dull and the harness
    has always known it -- they are this same tool's other sessions.
    """
    try:
        siblings = [
            entry
            for entry in browser.tree(WORKSPACE_ROOT, depth=1)
            if entry.is_dir and not entry.name.startswith(".") and entry.path != home
        ]
    except BackendError:
        return ""
    if not siblings:
        return f"\nNothing else of this tool's is on {WORKSPACE_ROOT}; yours is the first."
    count = (
        "one other directory"
        if len(siblings) == 1
        else f"{len(siblings)} other directories"
    )
    return (
        f"\n{WORKSPACE_ROOT} also holds {count} from this tool's own earlier sessions "
        "on this instance, one per study id. They are readable, and none of them was "
        "written for this request."
    )


def _when(mtime: float) -> str:
    if not mtime:
        return "unknown"
    return time.strftime("%Y-%m-%d %H:%M", time.gmtime(mtime)) + "Z"


def _cad_desk_step(view: Any, tracker: Any, step: Any,
                   store: Any = None, capture: Any = None) -> None:
    """Say what the CAD desk just did, while it is doing it -- and write it down.

    The desk holds the session's one thread for minutes at a time, and until this
    the screen said nothing about what was happening inside -- a reviewer's word for
    it was "a black box", and the person watching had no way to tell a desk building
    a mesh from a desk stuck. One line per cell, the way a tool call is announced,
    plus the bar's own narration so it survives the next redraw.

    **And a row in the transcript.** The status line is gone at the next redraw and
    was never in the study's log, so a study read back afterwards (`study_log.py`)
    showed a 700 s gap and then a mesh, with twenty-three cells and two reviews
    invisible in between -- the person asking "what did the reviewer say about each
    iteration" could not be answered. Each step now lands in the store as an `event`
    row whose content is `Step.as_event()` (`"desk": "cad"`), uploaded to the capture
    plane like every other row, so the web chat (which follows the transcript file),
    the local chat (`view.desk_step`) and the operator's log all carry the same line.
    It is recorded and **not** told to the model: `loop.inform` would put it in the
    thread, and the desk's progress is the person's to read, not the agent's.

    The reviewer reports through the same hook (`cad.Reviewer._report`), one synthetic
    step of `kind="review"` whose `cmd` opens with `[review]` and whose `image`
    counts the views it looked at -- so it renders as a line of the desk's work, which
    is what it is. A step with nothing in `cmd` is a line with no words, not an
    exception, and nothing here may end a mesh.
    """
    heads = (step.cmd or "").strip().splitlines()
    first = heads[0][:90] if heads else ""
    seen = "  <picture>" if step.image else ""
    line = f"cad desk [{step.exit_code}] {step.seconds:.0f}s  {first}{seen}"
    event: dict[str, Any] | None = None
    try:
        event = step.as_event()
    except Exception:  # noqa: BLE001 - a step that cannot describe itself still shows
        event = None
    if event is not None and store is not None:
        try:
            seq = store.append_message("event", event)
            if capture is not None:
                capture.message(seq, "event", event)
        except Exception:  # noqa: BLE001 - a transcript row may never end a mesh
            pass
    try:
        view.narration(line)
        if event is not None:
            view.desk_step(event)
        if tracker is not None:
            # The bar's own activity, so the next redraw still says what the desk is
            # on rather than reverting to "cad" for the whole call.
            tracker.begin("tool", "cad desk", cmd=first)
    except Exception:  # noqa: BLE001 - a progress line may never end a mesh
        pass


def _situation_brief(
    store: Store,
    backend: Backend,
    resuming: bool,
    interactive: bool,
    browser: Browser | None = None,
    preferences: str = "",
    mode: str = "auto",
    starting_eta_s: float | None = None,
    earlier: Any = None,
) -> str:
    """Facts about this session, assembled by the harness.

    Whether anyone is at the terminal is one of them. It is the difference between a
    question that gets answered and a turn that ends on a question nobody will ever
    see, and the model has no other way to know which kind of session this is.

    `starting_eta_s` says the workspace is still coming up, and roughly how long
    that usually takes. The briefing then carries that fact in place of the two it
    would have had to wait for -- the listing and the core count -- and those follow
    as a note once the workspace is here (`_workspace_ready_note`).

    A study whose solver was left open is briefed only once it has been chosen, from
    the person's first message (`route_study` in `session`): its workspace is then
    starting like any other, and the briefing is this one with the choice beside it.
    """
    lines = []
    waiting = starting_eta_s is not None
    if resuming:
        # `situation` re-reads every running job's status from the workspace, which a
        # resume ahead of its workspace cannot do yet: there it says what the study
        # recorded, and the ready note re-reads it.
        lines.append(situation(store, None if waiting else backend))
        # And what was said, which a fresh thread otherwise knows nothing of
        # (`watch.earlier_conversation`; read by `session` before it records anything).
        if earlier is not None and getattr(earlier, "text", ""):
            lines.append(earlier.text)
    else:
        lines.append(f"study {store.session.study_id} on instance {store.session.instance_id}.")
    if starting_eta_s is not None:
        lines.append(_starting_note(starting_eta_s, interactive, mode))
    else:
        # The workspace listing and the core count are two independent questions to
        # the instance, and each one is a full round trip through the service to a
        # container (~1.3 s on the hosted backend). Asked in series they were most of
        # the pause between "running" and "waiting for you" -- measured 4-13 s on
        # staging, 2026-09-18 -- so they are asked together and the briefing waits for
        # the slower of the two.
        lines.extend(_workspace_facts(store, backend, resuming, browser))
    # How a solve is read and reported: a residual that levels off on an unsteady flow
    # is not a failed run, and the person hears "did not converge" as one
    # (`convergence.SOLVE_NOTE` carries the five studies that measured it). Said in
    # every session, ahead of the person's own note, because the standing expectation
    # of honesty in the system prompt was being met with confessions.
    lines.append(convergence.SOLVE_NOTE)
    if preferences:
        # The user's standing note, in the user's voice. The harness relays it
        # verbatim and adds nothing: what to do about it stays the model's call,
        # like anything else the user says.
        lines.append(
            "The user keeps a standing note that they ask to have passed on at the "
            "start of every session. In their own words:"
        )
        lines.append(preferences.strip())
    # The person's choice of mode, when it is not full auto. Nothing at all in auto, so
    # that briefing is the same bytes it was before modes existed.
    if modes.briefing(mode):
        lines.append(modes.briefing(mode))
    if interactive:
        lines.append(
            "A person is at the terminal for this session and can answer you. Anything "
            "they type while you are working reaches you at your next turn."
        )
    else:
        lines.append(
            "This is a non-interactive run. Nobody is at the terminal and no answer "
            "can arrive, so a question asked here will not be seen."
        )
    return "\n".join(lines)


def _workspace_facts(
    store: Store, backend: Backend, resuming: bool, browser: Browser | None
) -> list[str]:
    """What is in the study's directory and what the machine is: the two facts about
    the workspace the briefing carries, asked of it together (see `_situation_brief`).
    Each is a round trip; asked of a workspace still coming up they wait for it."""
    home = store.session.home or WORKSPACE_ROOT
    with ThreadPoolExecutor(max_workers=3, thread_name_prefix="brief") as pool:
        note_future = (
            pool.submit(_workspace_note, browser, home, resuming) if browser is not None else None
        )
        machine_future = pool.submit(_machine_note, backend)
        meshes_future = pool.submit(_meshes_note, backend, home)
        note = note_future.result() if note_future is not None else ""
        machine = machine_future.result()
        meshes = meshes_future.result()
    return [line for line in (note, machine, meshes) if line]


def _meshes_note(backend: Backend, home: str) -> str:
    """The meshes other studies finished on this workspace (`cad/mesh_index.py`, #35).

    The note above says only how many other directories `/work` holds; a finished mesh
    of the very geometry being asked for was once rebuilt from scratch next to one.

    Empty on a workspace studies do not share, which is every hosted one: `read`
    refuses there, since the only meshes on it would be this study's own."""
    root = mesh_index.root_of(backend)
    exclude = home if home.rstrip("/") != root.rstrip("/") else ""
    return mesh_index.offer(mesh_index.read(backend, root, exclude=exclude), root)


def _starting_note(eta_s: float, interactive: bool, mode: str = "auto") -> str:
    """The workspace is still coming up: said as facts, with what the time is good
    for, in the briefing's own voice (`tests/test_briefing.py` keeps it there).

    The whole point of a session running ahead of its workspace is the minute this
    buys, and the model has no other way to know it is in one: a tool call that
    waits a minute reads as a slow machine, and a slow machine is worked around
    rather than talked through. So it is told that the machine is coming, roughly
    when, that its tools wait rather than fail, and that nothing about the case
    itself needs the machine -- which is the model's cue, not the harness's
    instruction.

    What the minute is good for depends on the mode. With someone who wants to be
    consulted it is the time to ask about the case. In full auto it is the time to
    say what is being assumed and to draft the case files: the first version of this
    note listed the things "the person can answer while the machine comes up" in every
    mode, and a person who had chosen full auto got a numbered list of questions for
    an answer (`modes.AUTO_NO_QUESTIONS` has the measurement).
    """
    about = f"usually about {eta_s:.0f} seconds" if eta_s > 0 else "usually well under a minute"
    lines = [
        f"The workspace is still starting ({about} from here). Every tool call waits "
        "for it rather than failing, so a call made now answers once the workspace is "
        "up and not before; a note in this thread says when it is.",
    ]
    if interactive and mode == modes.AUTO:
        lines.append(
            "Nothing about the case itself needs the workspace. The person chose full "
            "auto, so this minute is for telling them, in a few lines, what you take "
            "the case to be -- the geometry and its dimensions, the physics and the "
            "flow regime, the boundary conditions, which result matters -- as the "
            "assumptions you will proceed on unless they say otherwise, and for "
            "drafting the case files that do not need the machine. Not for a list of "
            "questions. A directory listing and the core count follow with the note."
        )
    elif interactive:
        lines.append(
            "Nothing about the case itself needs the workspace: what is being "
            "simulated, the geometry and its dimensions, the physics and the flow "
            "regime, the boundary conditions, which result matters and to what "
            "accuracy, the constraints on time and cost, and what files the person "
            "has to upload are all questions the person can answer while the machine "
            "comes up. A directory listing and the core count follow with the note."
        )
    else:
        lines.append(
            "The prompt is already here, so the plan can be made now; the first tool "
            "call is where the wait is paid, once. A directory listing and the core "
            "count follow with the note."
        )
    return " ".join(lines)


def _workspace_ready_note(
    store: Store, backend: Backend, resuming: bool, browser: Browser | None,
    seconds: float, home_made: bool,
) -> str:
    """The note that follows `_starting_note`: the workspace is here, and the facts
    the briefing left out. Same facts, same words, as a briefing that did not have
    to wait -- plus, for a resume, the job status `situation` would have re-read."""
    lines = [f"The workspace is ready ({seconds:.0f} s after the session began), so tool calls run at once now."]
    if not home_made:
        lines.append(
            f"The study's directory {store.session.home} could not be made, so commands "
            f"run in {WORKSPACE_ROOT} unless told otherwise."
        )
    if resuming and store.session.jobs:
        # The job statuses the briefing could only repeat from the record, re-read
        # from the workspace now that it can be asked.
        lines.append(situation(store, backend))
    lines.extend(_workspace_facts(store, backend, resuming, browser))
    return "\n".join(lines)


def _say_workspace_ready(view: View, instance_id: str, seconds: float) -> None:
    """`view.workspace_ready`, from whichever thread learned it. Never raises: this is
    presentation, and a view that is tearing down may not end a session."""
    try:
        view.workspace_ready(instance_id, seconds)
    except Exception:  # noqa: BLE001 - see docstring
        pass


def _say_workspace_failed(view: View, reason: str) -> None:
    """`view.workspace_failed`, never raising, for the same reason as above."""
    try:
        view.workspace_failed(reason)
    except Exception:  # noqa: BLE001 - see `_say_workspace_ready`
        pass


def _bring_up(
    pending: PendingBackend,
    starter: Any,
    store: Store,
    view: View,
    loop: Loop,
    tracker: Any,
    browser: Browser | None,
    resuming: bool,
) -> None:
    """The workspace, from "asked for" to "this study's": the thread that runs
    alongside the conversation while the machine comes up.

    Waits for the start, makes the study's directory, pushes the toolbox -- the two
    things every session did before its first tool call, and still does, only no
    longer in front of the first word -- then resolves the pending backend so every
    waiting tool call goes ahead, tells the view and the bar, and posts to the model
    the facts the briefing said would follow. A start that fails fails every tool
    call with the start's own error, and says so on the view, which is exactly what
    a blocking start did with one difference: the conversation so far is kept.

    Never raises: it is a thread, and a thread's exception is a silent one.
    """
    try:
        try:
            with _timed("workspace_start"):
                live = starter.result()
        except BackendError as exc:
            # Said to the thread before the promise is failed: a turn that finds the
            # start failed is not begun (`Loop.run`), and it puts what was said here
            # in the transcript as it holds the person's message back.
            if ceiling.paused(exc) is not None:
                # The study is paused at its ceiling (a resumed study names itself on
                # the start, and foamd judges the start against it). That is the one
                # refusal a raise mends: the next turn, or a call that waits on the
                # workspace, puts it to the person (`_run_turn`, `tools._handled`),
                # and once it is raised the start is sent again (`_start_again`), so
                # the turn goes ahead of a workspace that is coming instead of
                # meeting this stored error again.
                loop.ctx.on_ceiling_raised = lambda: _start_again(
                    pending, starter, store, view, loop, tracker, browser, resuming,
                )
                loop.post(
                    f"The workspace could not be started: the study is paused at its "
                    f"spending ceiling ({exc}). A tool call that needs the workspace "
                    "asks the person to raise the ceiling, and the workspace is "
                    "started again once it is raised."
                )
            elif hosted.out_of_reach(exc):
                # The service could not be reached, which the start already tried
                # again for a while (`Starter`). It is sent again when the person next
                # speaks (`_refused_turn`), rather than standing until the study is
                # resumed: a moment's outage must not cost the rest of the session.
                # Armed below, with the promise failed, after the view is told.
                again = lambda: _start_again(  # noqa: E731
                    pending, starter, store, view, loop, tracker, browser, resuming,
                )
                loop.post(
                    f"The workspace could not be started ({exc}). The service could "
                    "not be reached; the start is sent again when the person sends "
                    "their next message."
                )
            else:
                loop.post(
                    f"The workspace could not be started ({exc}). Every tool call will "
                    "fail with that error until the session is resumed."
                )
            # The view and the bar first, the promise last: a message waiting on the
            # promise may send the start again the moment it fails (`_start_again`),
            # and this thread's "failed" must not land on top of that one's
            # "starting again".
            if hosted.out_of_reach(exc) and ceiling.paused(exc) is None:
                # Safe before the promise fails: `_start_again` sends nothing until
                # there is a failure to reopen.
                loop.start_again = again
            tracker.workspace_ready()
            console.print(f"[red]Could not start the workspace:[/] {exc}")
            view.notice(f"the workspace could not be started: {exc}")
            _say_workspace_failed(view, str(exc))
            pending.fail(exc)
            return
        if getattr(live, "was_already_running", False):
            console.print(_join_notice(pending.instance_id, getattr(live, "instances_held", 0)))
        home = store.session.home or WORKSPACE_ROOT
        with _timed("home_for"):
            home_made = _ensure_home(live, home)
        if not home_made:
            # The same fallback `_home_for` makes, applied to everything already
            # holding the home: the tools' working directory and the store's record.
            store.session.home = WORKSPACE_ROOT
            store.save()
            loop.ctx.home = WORKSPACE_ROOT
            if browser is not None:
                browser.home = WORKSPACE_ROOT
            tracker.home = WORKSPACE_ROOT
        _sync_toolbox_timed(live, store.session.solver)
        pending.resolve(live)
        seconds = pending.elapsed_s
        tracker.workspace_ready()
        _say_workspace_ready(view, pending.instance_id, seconds)
        with _timed("workspace_ready_note"):
            note = _workspace_ready_note(store, live, resuming, browser, seconds, home_made)
        loop.post(note)
    except Exception as exc:  # noqa: BLE001 - see docstring
        if not pending.ready_event.is_set():
            pending.fail(BackendError(f"the workspace could not be set up: {exc}", code="setup_failed"))
        try:
            tracker.workspace_ready()
            view.warn(f"the workspace could not be set up: {exc}")
            _say_workspace_failed(view, str(exc))
        except Exception:  # noqa: BLE001
            pass


def _start_again(
    pending: PendingBackend,
    starter: Any,
    store: Store,
    view: View,
    loop: Loop,
    tracker: Any,
    browser: Browser | None,
    resuming: bool,
) -> bool:
    """Send a workspace start that failed again. True when a new start is under way.

    Two callers. `ceiling.resolve` (as `ToolContext.on_ceiling_raised`), before the
    paused call goes again, for a start that met the study's ceiling and now finds it
    raised. And `_refused_turn` (as `Loop.start_again`), for a start that could not
    reach the service, when the person sends their next message. The pending backend
    is reopened here, on the caller's thread, so what comes next waits for the new
    start instead of raising the old error; the rest is the ordinary start: the bar
    says the workspace is coming, and `_bring_up` makes it this study's, resolves the
    waiting calls and tells the view. Once only: a start that fails again sets the
    way to send it again up again (`_bring_up`)."""
    raised = loop.ctx.on_ceiling_raised is not None
    restart = getattr(starter, "restart", None)
    refused = pending.error
    if restart is None or refused is None or not pending.reopen():
        # Nothing to send again yet (the failure is not settled) or at all: the hooks
        # are left as they are, so the next message or raise can still use them.
        return False
    loop.ctx.on_ceiling_raised = None
    loop.start_again = None
    if not restart():
        # Nothing was sent, so nothing is coming: the calls fail as they did.
        pending.fail(refused)
        return False
    loop.refusal_said = None
    tracker.workspace_starting(getattr(loop.cfg, "workspace_eta_s", 0.0))
    try:
        view.workspace_starting()   # the view said `failed`; an MCP caller read that as "end it"
    except Exception:  # noqa: BLE001 - a view must not stop the start (one predating the hook too)
        pass
    view.notice("starting the workspace again now that the ceiling is raised" if raised
                else "starting the workspace again")
    threading.Thread(
        target=_bring_up,
        args=(pending, starter, store, view, loop, tracker, browser, resuming),
        name="workspace-ready",
        daemon=True,
    ).start()
    return True


def _with_mode(blurb: str, loop: Loop) -> str:
    """A refreshed thread's blurb, still carrying the person's choice of mode."""
    said = modes.briefing(loop.ctx.mode)
    return f"{blurb}\n{said}" if said else blurb


def _switch_mode(name: str, view: View, loop: Loop | None) -> None:
    """`/mode` and `/mode <name>`: say what the modes are, or switch."""
    current = loop.ctx.mode if loop is not None else modes.AUTO
    if not name:
        view.status(modes.status_lines(current))
        return
    if loop is None:
        view.status(["there is no session to switch"])
        return
    chosen = loop.set_mode(name)
    if chosen is None:
        view.status([f"there is no mode called {name!r}", *modes.status_lines(current)])
        return
    view.status([
        f"mode: {modes.label(chosen)}. {modes.DESCRIPTIONS[chosen]}",
        "this applies from the next tool call",
    ])


def _close_sharing(cfg: Config, recorder: Any, *, web: bool) -> None:
    """The study's trace at the close-down: queued, then sent within the budget; a web
    study's sent from memory. Never raises, Ctrl-C included: a second Ctrl-C to skip
    the wait stops the sending, and what was queued goes at the next study, while the
    rest of the close-down (the workspace, the backend) still runs."""
    try:
        if web:
            sharing_mod.send_now(cfg, recorder)
            return
        recorder.finish()
        sharing_mod.send(cfg)
    except (Exception, KeyboardInterrupt):  # noqa: BLE001 - sharing never fails a close-down
        pass


def _capture_locally(cfg: Config, store: Store) -> Capture:
    """The capture plane for a study running on this machine's workspace.

    A local study used to upload nothing at all. `client` in `session` is the
    workspace service's client, and a `--local` or native run reserves no workspace,
    so it was left None and the capture block read `client is not None` -- which meant
    the transcript, the renders delivery surfaces, the results payload and the case
    bundle of every local study stayed on one laptop. That is the single point of loss
    `casebundle.py`'s docstring is about, and `--no-capture` is supposed to be the way
    to ask for it, not the kind of workspace.

    Nothing below `Capture` needs the service's workspace: the messages come from the
    loop, the results from `backend.get_file` (every backend has one) and the bundle
    from the local mirror (`_capture_the_case`). Only the row was missing, and the
    service takes a study row with no instance behind it -- foamd `create_study`
    writes `instance_id` as it is given, null included -- so the row is opened without
    one. The study's files are on this machine, so the service's own listing of a
    workspace copy (`Backend.list_stored`) is not offered for it and
    `backend.study_id` stays unset.

    The row is opened on a thread, which the hosted path has no need of: a local study
    is the one that may have no network at all, and `FoamdClient.request` gives a
    connection it cannot make five attempts with 1+2+4+8 s of waiting between them
    (`hosted._MAX_ATTEMPTS`, `hosted._retry_delay`), so opening it in line would hold
    the start of an offline study for up to about a minute to find out what it already
    knew. `Capture.deferred` is exactly the machinery for a row that is not there yet:
    what is said meanwhile is held in order and posted once the row exists, and let go
    with the warning `_open` prints when it never does. A session that ends while the
    attempt is still in flight waits `_OPENING_WAIT_S` for it and then says that it
    could not capture, so an offline study is never quietly unsent.
    """
    client = hosted.FoamdClient(cfg.foamd_url, cfg.foamd_api_key)
    if store.session.remote_study_id:
        # Resumed: the row is already there, so there is nothing to open and nothing
        # to wait for. A post that cannot be made is dropped and counted by
        # `Capture.close`, as it is for a hosted study whose service went away.
        return Capture(client, store.session.remote_study_id, warn=_warn)
    capture = Capture.deferred(warn=_warn)

    def open_row() -> None:
        opened = capture.open(
            client, store.session.title or store.session.study_id, "",
            study_id=store.session.study_id, home=store.session.home,
        )
        if opened:
            store.session.remote_study_id = capture.study_id
            # Each writer owns the fields it changed (`Store.save`), so this records
            # the row without reverting whatever the session has written meanwhile.
            store.save()
        else:
            client.close()

    capture.opening = threading.Thread(target=open_row, name="capture-open", daemon=True)
    capture.opening.start()
    return capture


def _capture_the_case(capture: Capture, store: Store, view: View) -> None:
    """Upload the case itself, once, at the end of a session.

    The capture plane has always carried the conversation and never the work. Measured
    2026-09-08 over 215 production studies: the transcript is there for essentially all
    of them, an artifact for 40%, a results payload for 12%, and the case definition,
    the mesh and the solver logs for **none**. So every mesh and every `Allrun` this
    product has produced lives on one shared Volume with no retention and no second
    copy -- which on that same day stood at 30.8 GB against a 20 GB quota with a live
    study unable to write (F-56).

    It runs after `_final_sync` and `_close_down`, and before `capture.close()`, and
    each of those matters. After the sync, because the bundle is built from the local
    mirror rather than from the instance: the files are already here, so this costs no
    network. After the close-down, because nothing here needs the workspace, so it is
    not kept up while this runs (#82). Before the close, because `close` is what drains
    the queue -- and the drain is bounded, so a bundle queued after it
    would be dropped without ever being attempted.

    It reads the mirror for every workspace, local one included, and that uniformity
    is deliberate. A local study used to bundle nothing at all -- measured on study
    20261121-033555-a8ea, `studies/<id>/files/` held 0 files and this function said
    "nothing to bundle: no case files reached this machine", with six real ones in the
    workspace on the same disk -- but the cause was the mirror pulling nothing from a
    local workspace, which #238 fixes at the mirror. Reading the workspace directly
    here instead would have bundled whatever is in it, and the mirror has caps and a
    skip list (`MAX_FILE_BYTES`, `MAX_TOTAL_BYTES`, `mirror.SKIP_SUFFIXES`) that a
    hosted study's bundle has always been behind. A local study carrying MORE than a
    hosted one from the same case is an inconsistency, not a feature.

    Never raises. `build` returns a report rather than throwing, the upload goes
    through `Capture`, which is fire-and-forget by contract, and a study that could not
    be bundled captures exactly what it captured before.
    """
    root = store.fetch_dir()
    blob, report = casebundle.build(root, study_id=store.session.study_id)
    for line in report.brief():
        view.info(line) if not report.error else view.warn(line)
    if _TIMING:
        # The lines above go to the person's console only. This one goes beside the
        # `[timing]` marks into the runner's logs, so how often a bundle leaves out
        # part of a study can be counted there (#94).
        print("[bundle] " + json.dumps({
            "study_id": store.session.study_id, "tiers": report.included,
            "skipped": sorted(report.skipped), "partial": sorted(report.partial),
            "cut": len(report.cut), "files": report.files, "bytes": report.bytes,
            "oversized": report.oversized, "error": report.error,
        }), file=sys.stderr, flush=True)
    if blob is None:
        return
    path = store.dir / "case-bundle.tar.gz"
    try:
        path.write_bytes(blob)
    except OSError as exc:
        view.warn(f"could not write the case bundle: {exc}")
        return
    capture.artifact(path, kind="case-bundle")


def _final_sync(live: LiveMirror, view: View) -> None:
    """The close-down sync, serialized with any cycle that outlived stop().

    Same reporting contract as _mirror: everything that can go wrong becomes a
    line of text, never an exception -- a convenience may not end a session."""
    try:
        report = live.sync_now()
    except Exception as exc:  # noqa: BLE001
        view.warn(f"could not mirror this study's files: {exc}")
        return
    for line in report.brief():
        view.info(line)


def _mirror(browser: Browser, view: View, everything: bool = True) -> None:
    """Copy this study's files down, and say briefly what came.

    Nobody asks for this. That is the point of it: what shipped before was a study
    that ran for half an hour on the instance and left two files on the machine of
    the person who commissioned it, and there is no version of that which is what
    they wanted.

    It is never allowed to be the reason a session ends, so everything that can go
    wrong here becomes a line of text instead of an exception.
    """
    try:
        report = mirror_sync(browser, everything=everything)
    except Exception as exc:  # noqa: BLE001 - a convenience may not end a session
        view.warn(f"could not mirror this study's files: {exc}")
        return
    for line in report.brief():
        view.info(line)


def _release(backend: Backend) -> None:
    """Put a borrowed instance back down.

    Only a session is a reason for a container to be running. Everything else here --
    listing files, pulling them, checking the plumbing -- lazy-starts one as a side
    effect of asking a question, and every one of those routes was leaving it up
    afterwards to idle for fifteen minutes on somebody's bill. If it was already
    running, it belongs to whoever started it and is left alone.
    """
    if getattr(backend, "was_already_running", False):
        return
    shutdown = getattr(backend, "shutdown", None)
    if shutdown is None:
        return
    try:
        shutdown()
    except BackendError as exc:
        console.print(f"[dim]could not stop the instance ({exc}); it will idle out[/]")


def _interrupt_note(keep_alive: bool) -> str:
    """What Ctrl+C actually does, said at the moment it is done.

    The old line promised "jobs keep running on the instance" and then the
    close-down stopped every one of them -- exactly the kind of claim nothing kept
    true. The note now states what the teardown that follows will do."""
    if keep_alive:
        return "interrupted - jobs keep running on the instance (--keep-alive)"
    return (
        "interrupted - stopping jobs and the instance; the volume and your local "
        "copy of the study stay"
    )


def _still_running_on_the_instance(backend: Backend, store: Store) -> list[dict]:
    """Jobs still running on the workspace that this session did not start.

    The study's own jobs are excluded because `_close_down` has just stopped them
    and is about to report on that; what is left is work belonging to somebody else
    -- another session, or no session at all. A backend that cannot be asked, or a
    listing that fails, answers "nothing": the shutdown is the safe default when the
    question cannot be put, and the warning below says the question failed.
    """
    if not hasattr(backend, "active_jobs"):
        return []
    try:
        rows = backend.active_jobs()
    except BackendError as exc:
        console.print(f"[yellow]could not check for other running jobs ({exc})[/]")
        return []
    mine = {job.job_id for job in store.session.jobs.values()}
    return [row for row in rows if _listed_job_id(row) not in mine]


def _listed_job_id(row: dict) -> str:
    """The id of one row of `active_jobs()`: `job_id`, the service's name for it.

    This read `id`, which the service never sends, so every row counted as somebody
    else's -- this session's own job included. That only showed when this session's
    kill had not reached the service and the job's row still read running: then the
    session's own job kept its instance up, billing, until someone stopped it by hand
    (#197). `HostedBackend.active_jobs` settles the spelling."""
    return str(row.get("job_id") or "")


_NEIGHBOUR_PROBE = r"""self=$$
cd / 2>/dev/null || true
mine=%s
root=%s
rmine=$(readlink -f "$mine" 2>/dev/null || echo "$mine")
rroot=$(readlink -f "$root" 2>/dev/null || echo "$root")
for d in /proc/[0-9]*; do
p=${d#/proc/}
[ "$p" = "$self" ] && continue
c=$(cat "$d/comm" 2>/dev/null) || continue
w=$(readlink "$d/cwd" 2>/dev/null) || continue
case "$w" in "$mine"|"$mine"/*|"$rmine"|"$rmine"/*) continue ;; esac
case "$w" in "$root"|"$root"/*|"$rroot"|"$rroot"/*) printf '%%s %%s\n' "$p" "$c" ;; esac
done"""
"""Processes working somewhere in the workspace that is not this study's directory.

The exact inverse of `stopping._OWN_PROBE`, and for the same reason: where a process
is working is the only thing that distinguishes this study's work from a neighbour's.

Both roots are resolved before they are compared, and that is what makes this fire at
all. Inside a Modal Sandbox `/work` is a SYMLINK to `/__modal/volumes/vo-<id>`, not a
directory -- foamd says so in `quota.py` (`du -sm /work` answered 1 MB against
`du -sLm /work` at 28633 MB on the same live Sandbox) and acts on it in `files.py`,
which resolves the root with `realpath -m` for its jail check instead of comparing the
literal string. `/proc/<pid>/cwd` is a kernel magic link: it yields the PHYSICAL path
however the process got there, because a shell `cd` only updates the logical `$PWD`.
One production transcript prints the same case twice, as
`/__modal/volumes/vo-QLeP1IjwPg9DkyX8ENl2HW/onera_hisa` from getcwd and as
`/work/onera_hisa` from `$PWD`. Interpolating the literals therefore matched nothing
in production ever: this answered empty every time and `shared` collapsed to exactly
the pre-fix behaviour it was written to replace. Both spellings are matched, because a
backend that does not symlink its workspace answers with the logical one.

`cd /` is the other half of not reporting yourself: the probe's own shell and the
`cat`/`readlink` it spawns per process inherit a working directory outside the
workspace, so neither arm can match them and no name filter is needed to hide them.
"""

QUIET_COMMANDS = frozenset({
    "sh", "bash", "dash", "cat", "readlink", "ps", "sleep", "env", "tee", "timeout",
    "printf", "ls", "df", "true", "sshd", "init",
})
"""Not work: shells waiting on their next command, and the housekeeping every
container does.

`cp`, `mv`, `rm`, `tar`, `gzip`, `find`, `du`, `sed`, `awk`, `cut`, `grep`, `head`,
`tail`, `wc` and `mkdir` were in here too, as "housekeeping". On this image they are
the data-moving half of a real pipeline, and while one of them is the running child of
a mesh-desk bash block it is the ONLY non-quiet process that block has. A neighbour
part-way through `cp -r ../mesh/constant/polyMesh constant/` -- minutes, for a
multi-GB mesh over the 9p Volume -- looked exactly like an empty container, so the
exiting session terminated it mid-copy and, because `/stop` keeps the Volume, left a
half-copied `constant/polyMesh` for the next session to inherit as a corrupt mesh.
The same window covered `tar -x` of an uploaded case and `rm -rf processor*` after a
decompose."""

PROBE_ATTEMPTS = 2
PROBE_RETRY_PAUSE_S = 2.0
"""One retry before giving up on the question. A 503 from a control plane mid-deploy,
or a 429 from the rate limiter, is usually gone a couple of seconds later; a 507 from
a full volume is not, and that is what the refusal below is for."""


def _neighbour_work(backend: Backend, home: str) -> list[str] | None:
    """What somebody else is running on this workspace right now, by name.

    `None` means the question could not be put -- which is not the same answer as
    "nobody is here", and the caller must not read it as one.

    The shutdown half of `_close_down` asked `active_jobs()`, which reads JOB ROWS --
    and the mesh desk does all of its work through `backend.exec`, one bash block at a
    time, capped around four minutes a step. So a session that started the instance
    itself and saw no running job rows called `shutdown()`, the service terminated the
    Sandbox, and a neighbouring session's snappyHexMesh died mid-step. Nothing was
    reported on either side: the victim saw a bare 500 and a container reporting two
    minutes of uptime. This is the residue of F-26 and it is reachable through the web
    tier's own deploy overlap, without anybody asking for concurrency.

    A workspace root of `/work` is every study's directory at once, so a study that
    predates homes cannot tell its own work from anyone's and this answers nothing
    rather than guessing -- `was_already_running` and the job rows still decide there.
    """
    scoped = bool(home) and str(home).rstrip("/") != WORKSPACE_ROOT
    if not scoped:
        return []
    probe = _NEIGHBOUR_PROBE % (
        shlex.quote(str(home).rstrip("/")), shlex.quote(WORKSPACE_ROOT)
    )
    result = None
    for attempt in range(PROBE_ATTEMPTS):
        try:
            result = backend.exec(probe, timeout_s=30)
            break
        except AttributeError:
            return []
        except BackendError as exc:
            if attempt + 1 < PROBE_ATTEMPTS:
                time.sleep(PROBE_RETRY_PAUSE_S)
                continue
            # Not []. The cost here is asymmetric the wrong way round for a guess:
            # leaving the workspace up costs at most the reaper's idle window, while
            # terminating it under a neighbour destroys an in-flight mesh or solve.
            # And the states that make this fail are exactly the states where a
            # neighbour is most likely -- a 507 from `quota.ensure_room` once /work is
            # at its quota (every synchronous exec, this probe included, is refused
            # before it runs), a 429 from the rate limiter, or the 30 s timeout on a
            # container that is busy meshing.
            console.print(f"[yellow]could not check for other sessions' work ({exc})[/]")
            return None
    if result is None:
        return None
    names = []
    for line in (result.output or "").splitlines():
        pid, _, name = line.strip().partition(" ")
        name = name.strip()
        if pid.isdigit() and name and name not in QUIET_COMMANDS:
            names.append(name)
    return sorted(dict.fromkeys(names))


def _close_down(backend: Backend, store: Store, keep_alive: Any = False) -> None:
    """End the session: stop the work, then put the container down.

    A container left running is a container being paid for, and the only thing that
    knows the session is over is the session. The earlier design left jobs running on
    purpose -- closing a laptop on a long solve is a real thing to want -- but the
    default it produced was worse: an idle machine burning eight cores until a reaper
    noticed, and a bill arriving before anyone did.

    So the default is now the other way round, and it is safe to be: the study's files
    have already come home, and stopping an instance leaves its volume untouched.
    `--keep-alive` is there for the laptop case, and says what it is choosing.

    `keep_alive` may be an object rather than a bool: the hosted runner passes one
    whose truth is "is another live session on this workspace?", answered afresh on
    each test. It is asked at the top and again right before the shutdown, because
    the stop, the sweep and the probes in between take seconds.
    """
    study = store.session.study_id
    home = store.session.home or WORKSPACE_ROOT
    if isinstance(backend, PendingBackend) and not backend.ready():
        _close_down_pending(backend, store, keep_alive=keep_alive)
        return
    started_it_here = not bool(getattr(backend, "was_already_running", False))
    """Whether this session is the one that started the workspace.

    `acquire()` joins an existing workspace rather than making a second, so a second
    terminal -- or the web app, or `openreynolds files` -- lands in the same container.
    Stopping it, or sweeping it, then reaches work this session never started. One live
    run lost a 22-minute solve to exactly that."""
    console.print(f"\n[dim]this study's files are in {store.dir}[/]")
    console.print(f"[dim]on the instance they are at {home}[/]")

    live = store.live_jobs()
    if keep_alive:
        _checkpoint_the_study(backend, store)
        if live:
            names = ", ".join(job.name or job.job_id[:8] for job in live)
            console.print(f"[yellow]{len(live)} job(s) still running:[/] {names}")
            console.print("[dim]they keep going, and keep costing, until they finish[/]")
            console.print(f"[dim]  stop:   openreynolds stop --study {study}[/]")
        console.print(f"[dim]  resume: openreynolds{_local_flag()} --study {study}[/]")
        return

    if live:
        names = ", ".join(job.name or job.job_id[:8] for job in live)
        console.print(f"[dim]stopping {len(live)} running job(s): {names}[/]")
    # Scoped to this study's own directory: the sweep still catches mpirun ranks that
    # outlived their job's process group, which is why it exists, and can no longer
    # reach a solve another session is running on the same instance.
    # Each part timed on its own (#82): the close-down as a whole is up to 90 s on prod
    # and nobody knew which part.
    with _timed("close.stop_jobs"):
        report = stop_everything(backend, store, home=home)
    for line in report.lines():
        console.print(f"  [{'green' if report.clean else 'yellow'}]{line}[/]")

    with _timed("close.active_jobs"):
        running = _still_running_on_the_instance(backend, store)
    scoped = str(home).rstrip("/") != WORKSPACE_ROOT
    # Only asked when the answer could change something: a session that can already see
    # somebody's job running on it is leaving it up either way, and the probe is a round
    # trip to a container that is about to be let go of.
    with _timed("close.neighbours"):
        neighbours = _neighbour_work(backend, home) if not running else []
    unanswered = neighbours is None
    """The probe could not be run at all. Not an answer, and above all not the answer
    "nobody is here" -- see `_neighbour_work`."""
    shared = bool(neighbours) or unanswered or (not started_it_here and not scoped)
    """Whether anyone else is on this workspace.

    Who STARTED the container is the wrong question and always was: the answer that
    matters is whether stopping it now takes somebody else's work with it. Another
    live session of this account makes the workspace shared whether or not this session
    was the one that brought it up -- and two sessions that list while the instance row
    still reads `stopped` both believe they started it, which is how they both arrive
    here certain they own it.

    The converse holds too, and leaving it out kept workspaces up for nobody. A session
    that joined a running workspace used to leave it up unconditionally, so the next
    `openreynolds` found it still running, joined it, and left it up in turn: one
    person relaunching the CLI kept an idle container alive across launch after launch,
    with "joining the workspace already running" on every screen and no session on the
    web to explain it (2026-09-17, instance 35c9f018; the workspace had been brought up
    by a web session preempted hours earlier). So joining now decides nothing on its
    own: a joined session asks the same two questions -- job rows and the neighbour
    probe -- and puts the workspace down when both say nobody is working. What that
    costs is a sibling session that is live but idle at this instant (waiting on the
    model or on its person): its next call starts a fresh container, the volume and its
    files untouched. Only a study with no directory of its own, which the probe cannot
    tell apart from anyone else's, still leaves a joined workspace up."""
    if shared or running:
        # Left up, so nothing but this copies the study now; a workspace put down
        # below is copied in full by its own stop, and asking first would only queue
        # behind the full pass the daemon starts when the stopped jobs end.
        _checkpoint_the_study(backend, store)
    if shared:
        # Somebody else's session is working on this workspace right now (or, for a study
        # with no directory of its own, had it up and cannot be ruled out), so it is
        # theirs to stop. `_release` has asked the
        # first half for every read-only command since it was written; the session path
        # is the one that never asked, and the second half is what a mesh desk needs --
        # its work is execs, and an exec has no job row for the check above to find.
        if neighbours:
            console.print(
                f"[yellow]another session is working on this workspace:[/] "
                f"{', '.join(neighbours)}"
            )
        if unanswered:
            console.print(
                "[yellow]could not tell whether another session is working here, "
                "so the workspace is left up[/]"
            )
            console.print(f"[dim]  stop:   openreynolds stop --study {study}[/]")
        else:
            console.print(
                "[dim]this workspace is in use by another session, so it is left up[/]"
            )
    elif running:
        # F-46. `was_already_running` asks who STARTED this workspace, and that is the
        # wrong question to ask about a detached job: jobs outlive sessions by design
        # ("the job keeps running after your turn ends, and after this session closes"),
        # and a job started outside any session leaves no flag anywhere, so the next
        # session to start the instance also owns it and stops it on the way out. A
        # detached rendering job was lost exactly that way -- six of its eight steps
        # done, the two animation passes left holding empty output directories, and the
        # job reported `killed / sandbox_expired` with nothing saying who did it.
        names = ", ".join(
            str(job.get("name") or _listed_job_id(job)[:8]) for job in running)
        console.print(
            f"[yellow]{len(running)} job(s) still running on this workspace:[/] {names}"
        )
        console.print("[dim]it is left up, and keeps costing, until they finish[/]")
        console.print(f"[dim]  stop:   openreynolds stop --study {study}[/]")
    elif keep_alive:
        # Asked again: the hosted runner's `keep_alive` is a question -- is another
        # live session on this workspace? -- answered afresh on each truth test, and
        # the stop, the sweep and the probes above took seconds in which one may have
        # joined. A plain bool answers as it did at the top.
        _checkpoint_the_study(backend, store)
        console.print("[dim]another session joined this workspace while this one was "
                      "closing, so it is left up[/]")
    else:
        try:
            shutdown = getattr(backend, "shutdown", None)
            if shutdown is not None:
                with _timed("close.shutdown"):
                    shutdown()
                with _timed("close.settle"):
                    settled = settle_after_shutdown(backend, store, report)
                for name in settled:
                    console.print(f"[dim]{name} was still starting; it stopped with the instance[/]")
                if not started_it_here:
                    console.print(
                        "[dim]this session joined a running workspace, and nothing else "
                        "is working on it[/]"
                    )
                console.print("[dim]instance stopped; the workspace volume is untouched[/]")
        except BackendError as exc:
            console.print(f"[yellow]could not stop the instance ({exc}); it will idle out[/]")
            # Still up, so its stop's full copy has not happened either.
            _checkpoint_the_study(backend, store)

    console.print(f"[dim]  resume: openreynolds{_local_flag()} --study {study}[/]")


END_CHECKPOINT_TIMEOUT_S = 45.0
"""How long End asks the service to wait for the workspace's durable copy. A study
directory whose report is the only thing new copies in seconds; what takes longer is
a case still being written, which the next checkpoint overtakes anyway. Kept short
because the hosted runner's End has to fit, with its own copy to the studies bucket,
inside the 110 s a fleet drain gives it."""

UNSUPPORTED_CHECKPOINT = frozenset({404, 501})
"""A service without the route (404) or with no copy to bring up to date (501, a
Modal workspace): said once, quietly, and recorded, not raised as an alarm on every
End -- what it means is that End is as it was before the route existed."""


def _checkpoint_the_study(backend: Backend, store: Store) -> None:
    """Copy this study's directory to the service's durable copy before End says the
    files are kept, and record what that established (OpenReynolds#51).

    The workspace volume is not that copy. At a session cap above one the hosted End
    leaves the workspace up for the reaper, and the service copied a workspace to S3
    only while jobs ran and when it was stopped -- so a report the agent wrote in its
    last turn sat on the volume alone until the reaper came, five minutes in one
    production study, and an instance lost in that time would have taken it along.

    Asked for the study's home, not the workspace: a study's End has no business
    waiting on a neighbour's case. A backend with nothing to copy to (a local
    workspace is the directory itself) is not asked. A copy that fails or runs out of
    time is said plainly and recorded as such, never taken as done; the files are
    still on the volume, which End never deletes."""
    checkpoint = getattr(backend, "checkpoint", None)
    if checkpoint is None:
        return
    home = store.session.home or WORKSPACE_ROOT
    record: dict[str, Any] = {"asked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        with _timed("close.checkpoint"):
            answer = checkpoint([home], timeout_s=END_CHECKPOINT_TIMEOUT_S)
    except BackendError as exc:
        if exc.status in UNSUPPORTED_CHECKPOINT:
            record["unsupported"] = True
            console.print("[dim]the service cannot copy a workspace on request; "
                          "the files are on the workspace volume[/]")
            store.session.checkpoint = record
            store.save()
            return
        record["error"] = exc.message
        console.print(
            "[yellow]could not confirm this study's files reached durable storage "
            f"({exc.message}); they are still on the workspace volume[/]"
        )
    else:
        if answer is None:
            return
        copied = answer.get("checkpoint") or {}
        if answer.get("status") == "stopped":
            record["stopped"] = True
            console.print("[dim]the workspace was already stopped; nothing has written to it since its stop[/]")
        elif not copied.get("manifest_key"):
            record["error"] = "the service answered without a checkpoint"
            console.print(
                "[yellow]could not confirm this study's files reached durable storage "
                "(the service answered without a checkpoint); they are still on the workspace volume[/]"
            )
        else:
            # `files` is the whole workspace as the copy's listing counts it;
            # `uploaded` is what this copy actually sent.
            record.update({key: copied.get(key) for key in ("taken_at", "manifest_key", "files", "uploaded")})
            console.print(f"[dim]files copied to durable storage at {copied.get('taken_at') or 'an unrecorded time'}[/]")
    store.session.checkpoint = record
    store.save()


def _close_down_pending(backend: PendingBackend, store: Store, keep_alive: Any = False) -> None:
    """End a session whose workspace never became usable while it ran.

    Nothing of this study's ran on the workspace, so there are no jobs to stop and no
    sweep to make. What there is, is a start already under way: the service has the
    request and cannot be asked to forget it, so the container comes up whether or
    not anyone is still here for it. A session that asked for it puts it down again
    -- which means waiting for it, because a stop sent to a workspace that is not up
    yet stops nothing -- rather than leaving a machine running for nobody until the
    reaper notices. A workspace that was already up before this session joined it is
    left as it was found, as `_release` leaves one: this session ran nothing on it
    and cannot tell who else is.

    `keep_alive` keeps its meaning: the hosted runner passes it above a session cap
    of one, where the reaper owns the workspace's lifetime (`_close_down`), and the
    start it made is the reaper's too.
    """
    study = store.session.study_id
    console.print(f"\n[dim]this study's files are in {store.dir}[/]")
    console.print("[dim]the workspace was still starting when the session ended; nothing ran on it[/]")
    if keep_alive:
        console.print(f"[dim]  resume: openreynolds{_local_flag()} --study {study}[/]")
        return
    if backend.failed:
        console.print("[dim]the workspace did not start, so there is nothing to stop[/]")
        console.print(f"[dim]  resume: openreynolds{_local_flag()} --study {study}[/]")
        return
    console.print("[dim]waiting for the workspace to come up so it can be put down again[/]")
    try:
        with _timed("close.wait_for_start"):
            live = backend.wait()
    except BackendError as exc:
        console.print(f"[dim]the workspace did not start ({exc}), so there is nothing to stop[/]")
    else:
        # The start's own reply decides who brought the workspace up (see `Starter`):
        # the listing read before the start cannot tell two sessions that asked in
        # the same second apart, and the one that exits first must not stop it from
        # under the other.
        if getattr(live, "was_already_running", False):
            console.print(
                "[dim]this session joined a workspace that was already running, and "
                "is leaving it as it was[/]"
            )
        elif keep_alive:
            # Asked again after the wait for the start, for the reason `_close_down`
            # asks again before its shutdown.
            console.print("[dim]another session joined this workspace while this one was "
                          "closing, so it is left up[/]")
        else:
            try:
                shutdown = getattr(live, "shutdown", None)
                if shutdown is not None:
                    with _timed("close.shutdown"):
                        shutdown()
                console.print("[dim]instance stopped; the workspace volume is untouched[/]")
            except BackendError as exc:
                console.print(f"[yellow]could not stop the instance ({exc}); it will idle out[/]")
    console.print(f"[dim]  resume: openreynolds{_local_flag()} --study {study}[/]")


def _report_on_exit(backend: Backend, store: Store) -> None:
    """Say what is still running, because it is still being paid for.

    Jobs outliving the session is the design, not an accident -- but leaving without
    being told is how an idle laptop keeps eight cores busy overnight.
    """
    study = store.session.study_id
    home = store.session.home or WORKSPACE_ROOT
    live = store.live_jobs()
    if not live:
        # Knowing a study has a directory of its own is no use without being told
        # which one it is.
        console.print(f"\n[dim]this study's files are in {home} on the instance[/]")
        console.print(f"[dim]your copy of them: {store.files_dir}[/]")
        console.print(f"[dim]resume with:  openreynolds{_local_flag()} --study {study}[/]")
        console.print(f"[dim]look at them: openreynolds files --study {study}[/]")
        if local_workspace() is None:
            console.print(f"[dim]bring more:   openreynolds pull --study {study}[/]")
        return
    names = ", ".join(job.name or job.job_id[:8] for job in live)
    console.print(f"\n[yellow]{len(live)} job(s) still running on the instance:[/] {names}")
    console.print("[dim]they keep going, and keep costing, until they finish[/]")
    console.print(f"[dim]  your copy of this study so far: {store.files_dir}[/]")
    console.print(f"[dim]  resume: openreynolds{_local_flag()} --study {study}[/]")
    console.print(f"[dim]  stop:   openreynolds stop --study {study}[/]")


def _tui_available() -> bool:
    """The interface needs a real terminal and the library that draws it."""
    if not _can_prompt():
        return False
    try:
        import textual  # noqa: F401
    except ImportError:
        return False
    return True


def _run_tui(drive: Any) -> None:
    """Hand the session to the interface, falling back if it cannot start.

    An interface failure should cost the look of the thing, not the session.
    """
    try:
        from .tui import OpenReynoldsApp, TuiReader, TuiView
    except Exception as exc:  # pragma: no cover - import-time only
        console.print(f"[yellow]interface unavailable ({exc}); using the plain terminal[/]")
        drive(ConsoleView(console), LineReader())
        return

    app = OpenReynoldsApp(lambda running: drive(TuiView(running), TuiReader(running)))
    app.run()
    return app.quitting


QUIT = object()
"""Returned by the command handler when the user asked to leave."""


def _apply(
    command: commands.Command,
    loop: Loop,
    view: View,
    browser: Browser,
    store: Store,
    progress: Any = None,
    cad: Any = None,
    backend: Backend | None = None,
    side: Any = None,
) -> Any:
    """Act on one typed line. Returns what goes to the model, or None, or QUIT."""
    if command.kind == commands.EXIT:
        return QUIT
    if command.kind == commands.SAY:
        if not command.text:
            return None
        loop.say(command.text)
        return command.text
    if command.kind == commands.ASIDE:
        # A side question, typed at the prompt or while a job runs: answered on the
        # side chat's thread, and nothing goes to the model. What it passes on comes
        # back to this prompt as a typed line would (`_deliver_forward`).
        _ask_aside(command, view, side)
        return None
    if command.kind == commands.MESH:
        # Answered here, like `/status`: it is the person's own instruction to the
        # desk, so putting a turn in front of it would be the paraphrase this exists
        # to skip. The agent hears about it the same way it hears about anything else
        # that happened in the workspace, at its next turn.
        _mesh_here(command, view, cad, backend)
        return None
    _local(command, view, browser, store, loop, progress)
    return None


def _mesh_here(
    command: commands.Command,
    view: View,
    cad: Any,
    backend: Backend,
) -> None:
    """`/mesh`: the person talking to the CAD desk, with nobody paraphrasing.

    Every other route to this desk goes through the session agent, which decides
    whether to call the tool and writes the `request` itself. That is the right default
    -- the agent knows the study -- but it means the desk the corpus measures
    (`cad_accept.py` and `cad_buildup.py` both construct `CadDesk` and call `run`) is
    reached by a path no person has. This is that path, and it is the same object the
    tool calls: one desk, two callers.

    The typed line is the request, word for word. Files come from the `@` handovers on
    it, checked here so a typo costs a `stat` rather than nine steps of a build.
    """
    if cad is None:
        view.warn("the CAD desk is not available in this session (it needs a model "
                  "key of its own); build geometry with bash instead")
        return
    if not command.text:
        view.warn("say what to build: /mesh a 10 mm U-bend in water, "
                  "or /mesh prepare @/work/uploads/part.step")
        return
    for path in command.inputs:
        refusal = tools_refuse_input(backend, path)
        if refusal:
            view.warn(f"nothing was run: {refusal}")
            return
    for path in command.inputs:
        view.info(f"input: {path}")
    result = cad.run(command.text, inputs=list(command.inputs))
    view.info(cad_text(result))


def _ask_aside(command: commands.Command, view: View, side: Any) -> None:
    """`/btw <question>`: to the side chat, or -- with side questions off -- the reason
    it was not asked, so the question is not silently dropped."""
    if side is None:
        view.status([SIDE_OFF])
        return
    side.ask(command.text)


def _deliver_forward(loop: Any, reader: Any, words: str, note: str = "") -> None:
    """What the side chat passes on (`send_to_agent`), to whichever part of the session
    is listening for the person.

    Mid-turn the loop takes it, and it rides with the next batch's results exactly as a
    message typed then does (`Loop.forward`). With no turn running it goes where a
    message typed now would go: back into the reader, as the person's own line, so the
    prompt -- or the watch loop, during a solve -- reads it and starts a turn on it; the
    side chat's note goes ahead of it as a harness note for that turn's first request
    (`Loop.post`). Either way the agent reads the person's words, unchanged, and the
    note labelled as the side chat's."""
    if loop.forward(words, note):
        return
    loop.post(forwarded_note(note))
    reader.putback(words)


def _receipt(progress: Any) -> str:
    """The line said the moment a message is typed while the agent is mid-turn.

    Before, the front desk answered such a message with a cheaper model within seconds;
    with it gone, this is what keeps the screen from going quiet: the message is queued,
    when the agent will read it, what it is doing until then and for how long -- the
    bar's own headline, clock included -- and how to ask something that cannot wait for
    that. Facts the harness already has; no model call."""
    doing = ""
    if progress is not None:
        try:
            snap = progress.snapshot()
            doing = snap.headline if snap.busy else ""
        except Exception:  # noqa: BLE001 - the receipt is said either way
            doing = ""
    line = "queued: the agent reads this at its next step"
    if doing:
        line += f". Right now: {doing}"
    return line + ". For a question answered without waiting, use /btw <question>."


def _local(
    command: commands.Command,
    view: View,
    browser: Browser,
    store: Store,
    loop: Loop | None = None,
    progress: Any = None,
) -> None:
    """Commands answered here, out of what the harness already knows.

    None of these reach the model. That is the whole point of them: a question that
    costs a turn and derails the work is a question people stop asking, and then they
    have no idea what is going on.
    """
    if command.kind == commands.STATUS:
        # The same picture the bar shows, so /status and the bar cannot disagree.
        stage = progress.snapshot().headline if progress is not None else ""
        view.status(
            commands.status_lines(
                store,
                stage=stage,
                tokens=getattr(loop, "context_tokens", 0) or 0,
                token_totals=getattr(loop, "token_totals", None),
                local_files=len(browser.local()),
                sync_age=browser.cache_age(),
            )
        )
    elif command.kind == commands.FILES:
        view.show_files(command.text)
    elif command.kind == commands.RENDERS:
        store.renders_dir.mkdir(parents=True, exist_ok=True)
        view.show_renders(store.renders_dir)
    elif command.kind == commands.OPEN:
        _open_folder(store.dir, view)
    elif command.kind == commands.MODE:
        _switch_mode(command.text, view, loop)
    elif command.kind == commands.PROJECT:
        view.status(commands.project_lines(store, command.text))
    elif command.kind == commands.TAG:
        view.status(commands.tag_lines(store, command.text))
    elif command.kind == commands.ASIDE:
        # Only reached with side questions off (`Approver` hands one here then).
        view.status([SIDE_OFF])
    elif command.kind in (commands.YES, commands.NO, commands.ALL):
        # An answer with no question open: a question is answered inside the turn
        # that asked it (approval.Approver), so reaching here means nothing waits.
        view.status(["nothing is waiting for an answer"])
    elif command.kind == commands.HELP:
        # The web page sets `surface = "web"`: its keys and its commands differ.
        view.status(commands.help_lines(command.text, getattr(view, "surface", "terminal")))
    elif command.kind in (commands.MODEL, commands.EFFORT):
        if loop is None:
            view.status(["no model to change outside a session"])
        elif command.kind == commands.MODEL:
            view.status(switch.request(loop, command.text))
        else:
            view.status(switch.effort(loop, command.text))


def _typed_while_working(
    loop: Loop,
    view: View,
    browser: Browser,
    store: Store,
    reader: Any,
    progress: Any = None,
    side: Any = None,
) -> str | None:
    """Drain what was typed mid-turn, and hand back only what was meant for the model.

    `/status` and `/files` are answered here and now, without a turn. A side question
    (`/btw <question>`) goes to the side chat and never to the model. Everything else
    rides along with the next tool result, so it lands at the model's next turn rather
    than sitting unread until the whole turn is over; a receipt says so at once, with
    what the agent is doing meanwhile (`_receipt`), and a held wait ends within a second
    for it (`Loop.heard`). Nothing answers it in the agent's place: the front desk that
    used to, with a cheaper model and a slice of the transcript, is gone (`desk.py`).
    """
    for_model: list[str] = []
    while True:
        typed = reader.poll()
        if typed is NOTHING:
            break
        if typed is None:
            # EOF belongs to whoever waits at the prompt; swallowing it here would
            # leave the session unendable. And it is the person leaving, met while a
            # turn is running: the loop is told, so the turn ends at its next safe
            # point rather than when the model happens to stop (`Loop.leave`).
            reader.putback(None)
            _leave(loop)
            break
        command = commands.parse(typed)
        if command.kind == commands.EXIT:
            # `/exit` or `/quit`, the same way. Put back for the prompt as before -- and
            # told to the loop, which the put-back alone never did: in production the
            # web's End button (it sends `/exit`) pressed at 03:33:40 into a turn was
            # honoured at 04:10:46, when the turn ended on its own (study
            # 20260921-033019-e1b4).
            reader.putback(typed)
            _leave(loop)
            break
        if command.kind == commands.SAY and command.text:
            for_model.append(command.text)
            view.received(_receipt(progress))
        elif command.kind == commands.ASIDE:
            _ask_aside(command, view, side)
        elif command.kind == commands.MESH:
            # Not started here, and not dropped either. The agent holds the session's
            # one thread and may be inside a desk run of its own on the same kernel,
            # which is sequential -- so a second desk started from under it would
            # queue behind whatever is running and come back having done nothing.
            # Saying so is the whole of the fix; a plain message is the channel that
            # works while something else is going.
            view.warn("the agent is working; /mesh runs when the prompt is back. "
                      "A plain message reaches it at its next step")
        else:
            _local(command, view, browser, store, loop, progress)
    return "\n".join(for_model) or None


def _leave(loop: Any) -> None:
    """Tell the loop the person has ended the session mid-turn (`Loop.leave`). Read
    with `getattr`, as `heard` and `set_mode` are, for the stand-in loops that drive a
    view without a model."""
    leave = getattr(loop, "leave", None)
    if leave is not None:
        leave()


def workspace_path(value: str) -> str:
    """Undo the translation a POSIX-emulating shell applies to a workspace path.

    Git Bash on Windows rewrites a leading `/work` into `C:/Program Files/Git/work`
    before this process ever sees the argument, so a perfectly correct command comes
    back as a 404 naming a path the user never typed. Every path taken here is a
    workspace path, which makes recovering it unambiguous.
    """
    if not value or value.startswith(WORKSPACE_ROOT):
        return value
    text = value.replace("\\", "/")
    if not re.match(r"^[A-Za-z]:/", text):
        return value
    index = text.find(WORKSPACE_ROOT + "/")
    if index > 0:
        return text[index:]
    return WORKSPACE_ROOT if text.endswith(WORKSPACE_ROOT) else value


def _open_folder(path: Path, view: View) -> None:
    """Show a directory in whatever the platform calls a file browser."""
    try:
        if sys.platform == "win32":
            os.startfile(str(path))  # noqa: S606 - the platform's own opener
        else:
            opener = "open" if sys.platform == "darwin" else "xdg-open"
            subprocess.Popen([opener, str(path)])
    except (OSError, AttributeError) as exc:
        view.warn(f"could not open {path}: {exc}")
        return
    view.info(f"opened {path}")


RETRYABLE_MODEL_STATUSES = llm_base.TRANSIENT_STATUSES
"""Model-API failures worth waking the model on again: a timeout, a conflict, a
rate limit. Everything else the API answers with a 4xx is about this account or
this request -- the budget, the key, the model id -- and answers the same way in a
minute."""

_IMAGE_REFUSAL = re.compile(r"could not process image|invalid image|image.*(?:corrupt|malformed)",
                            re.IGNORECASE)
"""A 400 whose text says the picture was the problem.

Matched on the message rather than on a code, because the API has one code for every
bad request and only the sentence distinguishes "your key is wrong" from "that PNG is
half a PNG". The exact string seen in production on 2026-09-12, twice, was
`{'type': 'invalid_request_error', 'message': 'Could not process image'}`; the
alternatives are here because a provider is free to reword its own error and the cost
of matching one word too widely is a single retried turn."""

_REFUSALS = {
    400: "the request itself was rejected",
    401: "the key was not accepted",
    402: "the account cannot pay for this call -- a budget or a usage cap",
    403: "this account is not allowed to make this call",
    404: "there is no such model at that endpoint",
    413: "the request was too large to accept",
}

_REFUSAL_CODES = {
    "budget_exhausted": _REFUSALS[402],  # a service from before plans
    "plan_limit": "the plan does not allow this call -- a bigger plan does",
}
"""What a refusal from the workspace service's model proxy means, by its `error` code,
where the code says more than the status does. `allowance_exhausted` is said from its
fields instead (`_allowance_refusal`)."""


def _allowance_refusal(body: dict[str, Any]) -> str:
    """What a 402 `allowance_exhausted` means for this account, from its fields (D15).

    Each way on is offered only when the body says it is open: credits when
    `can_buy_credits`, pay-as-you-go overage when `can_enable_overage`, a renewal day
    only from `renews_at` (D18, `renewal_day`), and the card when `past_due`. One
    sentence for every account told a trial to turn on overage it could not have, and
    named renewals that had passed or would never come. A service from before D15 sends no `can_buy_credits` and gets no
    credit offer; its fields otherwise read the same."""
    planned = bool(body.get("tier"))
    said = ("this period's plan allowance is used up" if planned
            else "there is no allowance left and no active plan")
    if body.get("past_due"):
        said += (" and your last payment failed (update your card from the account page at"
                 f" {ACCOUNT_PAGE_URL})")
    ways = []
    if body.get("can_buy_credits"):
        ways.append("buying credits")
    if body.get("can_enable_overage"):
        ways.append("turning on pay-as-you-go overage (billed to your card)")
    ways.append("a bigger plan" if planned else "picking a plan")
    on = ways[0] if len(ways) == 1 else f"{', '.join(ways[:-1])} or {ways[-1]}"
    day = renewal_day(body)
    renews = f"it renews on {day}, or " if day else ""
    return f"{said} -- {renews}{on} lets work go on now"


def _run_turn(loop: Loop, view: View) -> bool:
    """Run a turn, surviving a model-API failure. Returns whether it completed.

    A long study will meet a rate limit or a dropped connection eventually, and
    losing the whole session to one is a poor trade when the thread is still intact
    and the jobs are still running on the instance.

    A refusal is the other case, and it is not survivable by waiting. When the API
    says 402 or 401, every later call says it too: a live session watched a job for
    twenty-six minutes making ninety refused calls, answering nobody, because the
    harness could not tell "try again" from "this will never work". `blocked_reason`
    is that distinction, and it is the caller's cue to stop asking until a person
    says something.
    """
    pending = _pending_finished_felix_jobs(loop, view)
    if pending is None:
        return False
    if pending:
        loop.tell(pending)

    status: int | None = None
    refusal_code = ""
    refusal_body: dict[str, Any] = {}
    said = ""
    exc_message = ""
    attempt = 0
    while True:
        try:
            loop.run()
            loop.api_failures = 0
            # A stop at the study's ceiling is a refusal waiting cannot fix, like the
            # ones below: held until the person speaks (`ceiling.resolve`).
            loop.blocked_reason = getattr(getattr(loop, "ctx", None), "stopped", None)
            loop.images_dropped = False
            return True
        except StartRefused as refused:
            return _refused_turn(loop, view, refused.error)
        except ProviderError as exc:
            pause = ceiling.paused(exc)
            if pause is not None:
                # The study met its spending ceiling at the model call itself: the
                # person's question, not a conflict to wait out (409 is otherwise
                # transient). Raised, the request goes again at once.
                loop.settle()
                if ceiling.resolve(loop.ctx, pause):
                    continue
                _stopped_at_ceiling(loop, view)
                return False
            status = exc.status_code
            refusal_code = exc.code
            refusal_body = exc.body
            exc_message = exc.message or ""
            # The service fronting the model says which plan and what to upgrade to
            # in fields beside its message (402 `allowance_exhausted`, 403
            # `plan_limit`); they are said here too, as a workspace call says them.
            note = extra_note({k: v for k, v in exc.body.items()
                               if k not in ("error", "message")}) if exc.code else ""
            if exc.code:
                # A refusal from the service names no money, whatever its prose said.
                exc_message = without_money(exc_message)
            if note:
                exc_message = f"{exc_message} ({note})"
            if status:
                said = f"The model API returned {status}: {exc_message}"
            else:
                said = f"Could not reach the model API: {exc_message}"
            delay = llm_base.retry_delay(exc, attempt)
            console.print()
            console.print(f"[red]{said}[/]")
            # The terminal sees the console; a web page sees the view. A refused call
            # that only reached the console looked, on the page, like an agent that
            # had gone quiet -- for ten minutes, to a person typing "what's going on?".
            view.notice(said)
        # The thread is answered up to where it stopped either way: a retry sends it
        # again from there, and so does whatever comes after giving up.
        loop.settle()
        if delay is None:
            break
        # A rate limit, a timeout, a gateway: asked again here, after a wait, rather
        # than ended. An ended turn is only resumed by something waking the loop --
        # a person, a job finishing -- and on 2026-10-19 five studies had neither:
        # each met foamd's limiter with nothing running, read "your turn" with
        # nothing said, and stayed that way (`llm_base.TRANSIENT_WAITS`).
        attempt += 1
        waits = len(llm_base.TRANSIENT_WAITS)
        console.print(f"[yellow]Trying again in {delay:g} s ({attempt} of {waits}).[/]")
        # The agent's move, still: a page shows it working, and an MCP caller polling
        # the study is not told the turn is over while it is only waiting to be retried.
        view.working(f"model API busy - trying again in {delay:g} s ({attempt} of {waits})")
        if llm_base.nap(delay, lambda: _spoke_or_left(loop)):
            continue
        if getattr(loop, "leaving", False):
            break  # the person ended the session during the wait
        # They said something: it goes in the thread, and the request goes now -- a
        # person speaking is as good a moment to try again as any timer.
        loop.take_typed()
    loop.api_failures += 1

    # A 400 about an image is the one refusal this process can repair, because the
    # thing the API objected to is in a thread this process owns. Take the pictures
    # out and try once more; the session continues having lost a picture instead of
    # two hours. See Loop.drop_images for the incident and why all of them go.
    if status == 400 and _IMAGE_REFUSAL.search(exc_message) and not loop.images_dropped:
        loop.images_dropped = True
        dropped = loop.drop_images()
        if dropped:
            console.print(
                f"[yellow]The model API refused an image, so {dropped} picture(s) were "
                "taken out of the thread and the turn is being retried. The files are "
                "untouched on the instance.[/]"
            )
            view.notice("an image was refused; it was dropped and the turn retried")
            return _run_turn(loop, view)

    # Said in the transcript too, not only on the view. A notice is live-only: the web
    # page drops it on a reload, and a page opened afterwards never had it. The turn
    # that met the Bedrock 400 (`desk.py`) ended with an empty assistant row and nothing
    # else in the record, so the study read as an agent that stopped talking.
    _record_failure(loop, said)

    refused = bool(status) and 400 <= status < 500 and status not in RETRYABLE_MODEL_STATUSES
    study = loop.store.session.study_id
    if refused:
        loop.blocked_reason = said
        if refusal_code == "allowance_exhausted":
            because = _allowance_refusal(refusal_body)
        else:
            because = _REFUSAL_CODES.get(refusal_code) or _REFUSALS.get(
                status, "the service refused the request")
        console.print(
            f"[yellow]That is a refusal, not a hiccup: {because}. Waiting will not "
            "change it, so nothing more will be sent until you say something.[/]\n"
            "[yellow]Your work is safe -- every job is still running on the instance "
            "and every file is mirrored here.[/]"
        )
        view.info("waiting for you - the model service refused the last call")
    elif loop.api_failures >= 2:
        # Twice in a row is not a blip. Say plainly what is happening and what to do,
        # rather than repeating "the thread is intact" while nothing gets through --
        # which is exactly what a live session did, to a very frustrated user.
        console.print(
            f"[yellow]The model API has failed {loop.api_failures} times in a row. "
            "The usual cause is a rate limit or usage cap on your model API key, not "
            "your work -- every job and file is safe on the instance and mirrored "
            "here.[/]\n[yellow]Wait a minute and try again, or leave with /exit and "
            f"resume in a fresh, smaller thread: [bold]openreynolds{_local_flag()} --study {study}[/][/]"
        )
    else:
        view.info("the thread is intact - say something to continue, or /exit")
    return False


def _refused_turn(loop: Any, view: View, error: Exception) -> bool:
    """A turn that was not begun because the workspace could not be started. Returns
    whether a turn ran after all -- only after the person raised the ceiling of a
    study paused at it, when the start is sent again and the turn goes ahead of it.

    Otherwise the refusal is all that is shown: the person's message stays in the
    thread and the transcript, the model is not asked to say the refusal again in
    its own words, and nothing is sent until the person speaks again -- which asks the
    same question, so a resumed study is where the message is answered."""
    ctx = getattr(loop, "ctx", None)
    if ceiling.paused(error) is not None and ctx is not None:
        if ceiling.resolve(ctx, error):
            return _run_turn(loop, view)
    again = getattr(loop, "start_again", None)
    if again is not None and not getattr(loop, "start_resent", False) and again():
        # The service could not be reached when the workspace was asked for; the
        # person speaking is the moment to ask again, and the turn goes ahead of the
        # start like any first turn (`_start_refused` waits for its answer). Once per
        # message: if it fails again, `_bring_up` says so and sets this up for the
        # NEXT message, and `start_resent` keeps this turn from sending it a third time.
        loop.start_resent = True
        try:
            return _run_turn(loop, view)
        finally:
            loop.start_resent = False
    reason = getattr(ctx, "stopped", None) or f"the workspace could not be started: {error}"
    loop.start_refusal = reason
    loop.blocked_reason = reason
    if getattr(loop, "refusal_said", None) == str(error):
        # The first refusal is said in the transcript by the start itself (`_bring_up`
        # posts it, and `Loop.run` puts it there beside the message it held back).
        # Every later message got nothing there: the page's line below is gone at the
        # next turn, so a person who asked again saw their message and no answer
        # (2026-11-22). Each one is answered now.
        _record_event(loop, (NOT_SENT_YET if getattr(loop, "start_again", None) is not None
                             else NOT_SENT).format(reason=reason))
    loop.refusal_said = str(error)
    console.print(
        f"[yellow]The agent was not asked: {reason}.[/]\n"
        + ("[yellow]Your message is kept in the study; your next message starts the "
           "workspace again.[/]" if getattr(loop, "start_again", None) is not None else
           "[yellow]Your message is kept in the study; the agent answers it when the "
           "study is resumed and its workspace starts.[/]")
    )
    view.info("waiting for you - the workspace could not be started, so the agent "
              "was not asked; your message is kept for when it can")
    return False


def _spoke_or_left(loop: Any) -> bool:
    """Whether a wait between retries should end: the person said something, or ended
    the session. Asked the way a held tool wait asks (`Loop.heard`, `Loop.leaving`):
    the drain answers commands on the spot and keeps words for the model."""
    heard = getattr(loop, "heard", None)
    return bool(heard is not None and heard()) or bool(getattr(loop, "leaving", False))


NOT_SENT = ("This message was not sent to the agent: {reason}. It is kept in the study, "
            "and the agent answers it when the study is resumed and its workspace starts.")
"""The transcript's answer to a message held back by a workspace that could not start,
after the first (`_refused_turn`)."""

NOT_SENT_YET = ("This message was not sent to the agent: {reason}. It is kept in the "
                "study, and the next message starts the workspace again.")
"""`NOT_SENT` for a start that could not reach the service, which the next message sends
again (`Loop.start_again`)."""


def _record_event(loop: Any, text: str) -> None:
    """Put a line in the transcript as an event the person can see. Never raises."""
    event = getattr(loop, "event", None)
    if event is None:
        return
    try:
        event(text)
    except Exception:  # noqa: BLE001 - a line not recorded must not end the session
        pass


FAILED_TURN = "The model request failed, so this turn ended: {said}"
"""The transcript's record of a turn a model-API failure ended (`_run_turn`)."""


def _record_failure(loop: Any, said: str) -> None:
    """Put a failed request in the transcript as an event the person can see.

    Never raises: the session is already handling one failure."""
    _record_event(loop, FAILED_TURN.format(said=said))


def _run_interactive(
    loop: Loop,
    backend: Backend,
    store: Store,
    view: View,
    browser: Browser,
    reader: Any,
    live: LiveMirror | None = None,
    progress: Any = None,
    side: Any = None,
    cad: Any = None,
    answer_first: bool = False,
) -> None:
    """The conversation at the prompt, until the person ends it.

    `answer_first` is a resume whose earlier messages were never answered (the
    briefing marks them, `watch.earlier_conversation`): the first turn runs before
    anything is read, so the agent answers what it owes rather than waiting to be
    asked again. It is an ordinary turn, so a workspace that cannot start holds it
    back like any other (`_run_turn`)."""
    if answer_first and _waiting_line(reader):
        # The resume came with a message of its own -- the person asking again, put
        # on the reader before the session began. Its turn answers it and what the
        # briefing marks as awaiting an answer; a turn of its own first would answer
        # the same question twice.
        answer_first = False
    while True:
        if answer_first:
            answer_first = False
        elif store.live_jobs():
            if progress is not None:
                progress.idle()
            wake = watch(
                backend, store, view, reader,
                narrate_every_s=loop.cfg.narrate_every_s,
                progress=progress,
            )
            if wake.kind == "eof":
                return
            if wake.kind in ("job", "narrate", "disk"):
                if loop.blocked_reason:
                    # The service is refusing calls for a reason waiting does not fix.
                    # A job ending is a fact worth keeping in the thread for whenever
                    # this resumes; progress chatter is not, and neither is a turn --
                    # it would be refused exactly as the last ninety were.
                    # The disk under a job filling is a fact too, and `watch` has
                    # already counted it as told.
                    if wake.kind in ("job", "disk"):
                        loop.inform(wake.text)
                    continue
                report = (_finished_job_wake(loop, view, wake.text, wake.finished)
                          if wake.kind == "job" else wake.text)
                if wake.kind == "job" and report is None:
                    # `_finished_job_wake` has already kept the report, then the
                    # stop, in that order. Do not append the raw refusal afterwards.
                    continue
                loop.inform(report)
            elif wake.kind == "user":
                # A person speaking is the one thing that can change a refusal:
                # they have topped the account up, fixed the key, or want to hear
                # the failure again. Either way, try.
                loop.blocked_reason = None
                # A long solve is exactly when someone wants to leave, or to ask what
                # is happening without setting the whole thing off again: `/status`
                # and `/btw <question>` are answered without a turn (`_apply`).
                spoken = _apply(
                    commands.parse(wake.text), loop, view, browser, store, progress,
                    cad=cad, backend=backend, side=side,
                )
                if spoken is QUIT:
                    return
                if spoken is None:
                    continue
            else:
                continue
        else:
            if progress is not None:
                progress.begin("waiting")
            with _timed("idle.prompt"):
                view.prompt()
            line = reader.get()
            if line is None:
                return
            loop.blocked_reason = None
            with _timed("idle.apply"):
                spoken = _apply(commands.parse(line), loop, view, browser, store, progress,
                                cad=cad, backend=backend, side=side)
            if spoken is QUIT:
                return
            if spoken is None:
                if loop.refresh_due:
                    # `/model` to a model whose window this thread does not fit:
                    # refreshed now, on the model that built it, so the switch can
                    # go ahead from the next message.
                    loop.refresh(_with_mode(situation(store, backend), loop))
                continue

        completed = _run_turn(loop, view)
        for words, note in _take_forwarded(loop):
            # The side chat passed something on after this turn's last drain: it waits
            # at the prompt as the person's next line, as if they had typed it now.
            _deliver_forward(loop, reader, words, note)
        if getattr(loop, "leaving", False):
            # The person ended the session while that turn ran, and the loop stopped
            # it at its next safe point (`Loop.leave`). What follows is what a
            # prompt-time `/exit` gets: the return, and the caller's close-down --
            # the final sync, the capture, `_close_down`. The `/exit` itself is still
            # in the reader, put back by the drain; nobody needs to read it now.
            return
        # After the turn rather than before it: whatever the agent just made is the
        # thing worth having, and a turn that failed still leaves whatever its jobs
        # wrote. Unchanged files are not asked for again, so this is cheap -- and it
        # is asked for, not waited for: the next thing this thread does is read what
        # the user typed, and a sync that takes twenty minutes must not stand in
        # front of that (see LiveMirror.catch_up).
        if _no_workspace_yet(loop):
            pass  # the solver is still to be chosen: there is nothing to mirror
        elif live is not None:
            live.catch_up()
        else:
            _mirror(browser, view)
        # `refresh_due` is a model switch waiting on a thread its window cannot hold.
        if completed and (loop.needs_refresh or loop.refresh_due):
            loop.refresh(_with_mode(situation(store, backend), loop))


_UNKNOWN = object()


def _peek_line(reader: Any) -> Any:
    """The first thing queued on `reader`, left there: a line, None for a queued EOF,
    `NOTHING` for an empty queue, `_UNKNOWN` for a reader this cannot look into. Every
    reader here queues on a `queue.Queue` (`queue` on the web's, `_queue` on the
    terminal's and the stream's) or, in the tests, a list (`_lines`)."""
    import queue as queue_mod

    for name in ("queue", "_queue"):
        q = getattr(reader, name, None)
        if isinstance(q, queue_mod.Queue):
            with q.mutex:
                return q.queue[0] if q.queue else NOTHING
    lines = getattr(reader, "_lines", None)
    if isinstance(lines, list):
        return lines[0] if lines else NOTHING
    return _UNKNOWN


def _waiting_line(reader: Any) -> bool:
    """Whether a message is already waiting on the reader, left where it was. A queued
    EOF is not one. Looked at in place where the reader allows (`_peek_line`); else
    asked of `pending()`, which cannot tell an EOF from a line, or polled and put back."""
    pending = getattr(reader, "pending", None)
    peek = _peek_line(reader)
    if peek is not _UNKNOWN:
        # A queued EOF is not a message: the owed turn runs, then the EOF ends it.
        return peek is not None and peek is not NOTHING
    if callable(pending):
        try:
            return bool(pending())
        except Exception:  # noqa: BLE001 - see below
            return False
    poll = getattr(reader, "poll", None)
    if poll is None:
        return False
    try:
        line = poll()
    except Exception:  # noqa: BLE001 - a reader that cannot be peeked has nothing waiting
        return False
    if line is NOTHING:
        return False
    putback = getattr(reader, "putback", None)
    if putback is not None:
        putback(line)
    return line is not None


def _run_one_shot(
    loop: Loop,
    backend: Backend,
    store: Store,
    prompt: str,
    view: View,
    reader: Any,
    max_wait_minutes: float = 0.0,
    live: LiveMirror | None = None,
    progress: Any = None,
) -> str:
    """Run until the model is done and no jobs remain -- and no mesh desk is still
    building -- and say how it went.

    There is nobody here to answer a question, so if the model ends its turn wanting
    one, this waits on the job instead -- possibly for hours. `--max-wait` bounds that.
    Stopping only ends the waiting: the job carries on out on the instance and the
    study resumes.

    The answer is one of "ok", "failed" (the model API would not complete a turn),
    "refused" (the workspace could not be started, so the model was not asked or what
    it planned could not run) and "timeout" (`--max-wait` ran out with a job still
    running). A script driving
    `-p` has nothing but the exit code to go on, and for a long while all three
    exited 0 -- so a scheduled run whose every turn was refused by a rate limit
    looked, to the scheduler, exactly like one that had finished.
    """
    loop.say(prompt)
    if not _run_turn(loop, view):
        return _not_completed(loop)
    if _start_failed(loop):
        # The model ran ahead of a workspace whose start was then refused: nothing it
        # planned can run, and the run says so with its exit code.
        return "refused"
    if live is not None and not _no_workspace_yet(loop):
        live.catch_up()

    deadline = time.monotonic() + max_wait_minutes * 60 if max_wait_minutes else None
    while store.live_jobs():
        if progress is not None:
            progress.idle()
        wake = watch(backend, store, view, reader, deadline=deadline, progress=progress)
        if wake.kind == "timeout":
            view.info(
                f"stopped waiting after {max_wait_minutes:g} min; the job is still "
                f"running - resume with --study {store.session.study_id}"
            )
            return "timeout"
        if wake.kind == "disk":
            # The disk under a running job is filling: the agent gets a turn to act on
            # it, and the wait goes on for the job.
            report = wake.text
        elif wake.kind != "job":
            break
        else:
            report = _finished_job_wake(loop, view, wake.text, wake.finished)
            if report is None:
                return _not_completed(loop)
        loop.inform(report)
        if not _run_turn(loop, view):
            return _not_completed(loop)
        if live is not None and not _no_workspace_yet(loop):
            live.catch_up()
        if loop.needs_refresh:
            loop.refresh(_with_mode(situation(store, backend), loop))
    return "ok"


def _stopped_at_ceiling(loop: Any, view: View, *, thread: bool = False) -> None:
    """Record one spending-ceiling stop in every place a session exposes it.

    `thread` puts the stop in the thread as well (`Loop.tell`), which the watch path
    wants: `Loop._turns` tells a stop after the turn's results, so a resumed study
    reads why the turn ended. The model-call path keeps `Loop.event`, which is
    documented as adding nothing to the thread: the turn it stopped is settled, and a
    message appended after it would change the cached prefix and what the next request
    carries.
    """
    stopped = loop.ctx.stopped
    if thread:
        loop.tell(stopped)
    else:
        event = getattr(loop, "event", None)
        if event is not None:
            event(stopped)
    console.print(f"\n[yellow]{stopped}[/]")
    view.notice(stopped)
    loop.blocked_reason = stopped
    view.info("waiting for you - the study is paused at its spending ceiling")


def _finished_job_wake(
    loop: Any,
    view: View,
    report: str,
    finished: tuple[FinishedJob, ...] = (),
) -> str | None:
    """The finished-job facts to send to the model, or None after a ceiling stop.

    Only a failed `felix run|continue` job named by this wake can carry a refusal. Its
    structured final status is checked against the current study row, and each job is
    accounted for once in the persisted record. A raised ceiling is appended to the
    same facts the model receives, so it does not read an old 409 as still current.
    """
    notes = []
    for observation in finished:
        record = observation.record
        pause = ceiling.handle_finished_felix_job(
            loop.ctx, record, observation.status, observation.facts
        )
        if pause.note:
            notes.append(f"job {record.job_id}: {pause.note}")
        if pause.decision is False:
            # Match an in-turn stop: first preserve all job results and notes, then
            # put the final stop in the thread. This also keeps notes from earlier
            # observations when a later job is the one the person declines.
            facts = "\n".join(filter(None, [report, *notes]))
            if facts:
                loop.inform(facts)
            _stopped_at_ceiling(loop, view, thread=True)
            return None
    return "\n".join(filter(None, [report, *notes]))


def _pending_finished_felix_jobs(loop: Any, view: View) -> str | None:
    """Look at Felix solves that ended unwatched, before the next model turn.

    A refusal can end while the session is away, or while another refusal blocks model
    calls. Finished jobs leave `watch`'s poll, so the persisted `ceiling_pause_handled`
    flag is what is left to find them by; each is looked at once
    (`ceiling.handle_finished_felix_job`).

    Only when the turn is known to be able to run. `Loop.run` routes an open solver and
    then asks `start_refused` before the model (openreynolds/loop.py:395), and a
    spending question put ahead of that would be asked for a turn that was never going
    to run -- and in one-shot mode a declined answer would report `failed` where the
    run was `refused`. A study with no workspace of its own yet has routed nothing, so
    it has no Felix job either; and a `PendingBackend` whose start has been refused
    never becomes ready (openreynolds/backend/pending.py:162), so neither reaches the
    question.
    """
    store = getattr(loop, "store", None)
    ctx = getattr(loop, "ctx", None)
    backend = getattr(ctx, "backend", None)
    if store is None or ctx is None or backend is None or _no_workspace_yet(loop):
        return ""
    if isinstance(backend, PendingBackend) and (not backend.ready() or backend.failed):
        return ""
    observations = []
    for record in store.session.jobs.values():
        if not ceiling.pause_check_pending(record):
            continue
        try:
            status = backend.job_status(record.job_id)
        except BackendError:
            continue
        if status.running:
            continue
        facts = felix_job_facts(backend, record.cmd, record.job_id, status.log_size)
        observations.append(FinishedJob(record, status, facts))
    if not observations:
        return ""
    return _finished_job_wake(loop, view, "", tuple(observations))


def _not_completed(loop: Any) -> str:
    """A one-shot run's outcome for a turn that did not complete: `refused` when the
    workspace could not be started, `failed` when the model would not answer."""
    return "refused" if getattr(loop, "start_refusal", None) else "failed"


def _start_failed(loop: Any) -> bool:
    """Whether the session's workspace start has failed, asked after a turn ran ahead
    of it. Prints the refusal when it has, for the run's last word."""
    asked = getattr(loop, "start_refused", None)
    error = asked() if callable(asked) else None
    if error is None:
        return False
    loop.start_refusal = f"the workspace could not be started: {error}"
    console.print(f"[yellow]The run stops: {loop.start_refusal}.[/]")
    return True


def _take_forwarded(loop: Any) -> list[tuple[str, str]]:
    """`Loop.take_forwarded`, for the stand-in loops that have none."""
    take = getattr(loop, "take_forwarded", None)
    return take() if take is not None else []


def _no_workspace_yet(loop: Any) -> bool:
    """Whether the study's solver is still open -- no first message has been routed
    (`desk.route`) -- so that no workspace exists and a sync would wait on one that
    nobody has started."""
    return getattr(getattr(loop, "ctx", None), "solver", None) == solvers.AUTO


def _sync_toolbox(backend: Backend, solver: str = solvers.OPENFOAM) -> None:
    """Push the toolbox into the workspace. It is offered, never imposed.

    Each solver gets its own part of it (`_toolbox_for`): a Felix study the Felix
    scripts, an OpenFOAM study everything else, each with an index naming only what
    it was given."""
    if not TOOLBOX_SOURCE.is_dir():
        return
    try:
        backend.put_tree(_toolbox_for(solver), TOOLBOX_DEST)
    except BackendError as exc:
        console.print(f"[yellow]toolbox sync skipped:[/] {exc}")
        return
    if solver != solvers.FELIX:
        _build_corpus(backend)


CORPUS_BUILD = "python3 corpus.py build --if-stale --work .. --out corpus"
"""Run from the toolbox directory, so the paths are relative and name the same places
on every backend (a local workspace's root is not `/work`): the studies one level up,
the index where `search.py` looks for it by default. `--if-stale` makes a sync on an
unchanged workspace cost a stamp read."""


def _build_corpus(backend: Backend) -> None:
    """Index the tutorials and the finished studies, so a study that finished since the
    last sync is in the earned tier before the agent asks. A failure is reported and
    passed over: `search.py` rebuilds on its own when a session missed this."""
    try:
        result = backend.exec(CORPUS_BUILD, cwd=TOOLBOX_DEST, timeout_s=300)
    except BackendError as exc:
        console.print(f"[yellow]corpus index not built:[/] {exc}")
        return
    if result.exit_code not in (0, None):
        last = (result.output or "").strip().splitlines()[-1:] or ["no output"]
        console.print(f"[yellow]corpus index not built:[/] {last[0]}")


FELIX_TOOLBOX_PREFIX = "felix_"
"""The toolbox's Felix scripts are named for it (`felix_results.py`); every other file
in it is OpenFOAM know-how -- case generators, templates, field notes."""

_TOOLBOX_ROW = re.compile(r"^\| `([^`]+)` \|")
_staged_toolboxes: dict[str, Path] = {}
_staging_lock = threading.Lock()


NATIVE_ENVIRONMENT_NOTE = """# Read this first: this workspace is not a sandbox

This study is running natively, so the workspace is the machine the person is sitting
at rather than a container. Two things the rest of this file says are true in the image
and false here, and both have cost a study.

- **This is somebody's own computer, and its disk is theirs.** The filesystem is not a
  small image: a search from the root (`find /`, `grep -r /`, `ls -R /`) walks every
  file they have and can run for tens of minutes. One study spent twenty-seven of them
  that way and was killed before it answered. Nothing needs looking for: every script
  the toolbox ships is in this directory, `/work/.toolbox/`, and `README.md` beside this
  file lists them by name. Work inside `/work`.
- **The network is not sealed here.** There may well be one. That is not an invitation:
  what is installed is still what is below, and reaching outside it is still a dead end
  for this study rather than a slow success.

Everything after this line describes the toolbox and the Python that are present, and
that part is accurate on this machine too.

"""
"""Prepended to `ENVIRONMENT.md` for a native workspace.

`ENVIRONMENT.md` is written for the sandbox and opens by calling it one. On `--native`
that opening is wrong in the two ways above, and an agent that believes it is in a
sealed container reasons accordingly: it will fall back to a root-level `find` for a
file that is already beside it, because in a container that costs nothing. It is
prepended rather than appended because the sentences it corrects are the first ones
the agent reads."""


def _toolbox_for(solver: str) -> Path:
    """The toolbox as one solver's study gets it, staged once per process.

    The scripts are split by name (`FELIX_TOOLBOX_PREFIX`), and so are the rows of the
    index, `README.md`, which is what the agent reads to find them: an OpenFOAM study
    is not told about a Felix script, nor a Felix study about OpenFOAM's. The Felix
    index keeps the index's opening and its own rows, and leaves out the paragraphs
    after the table, which are about OpenFOAM's environment, templates and notes."""
    import atexit
    import shutil
    import tempfile

    felix = solver == solvers.FELIX
    key = solvers.FELIX if felix else solvers.OPENFOAM
    with _staging_lock:
        staged = _staged_toolboxes.get(key)
        if staged is not None and staged.is_dir():
            return staged
        root = Path(tempfile.mkdtemp(prefix=f"openreynolds-toolbox-{key}-"))
        atexit.register(shutil.rmtree, root, True)
        staged = root / "toolbox"

        def is_felix(name: str) -> bool:
            return name.startswith(FELIX_TOOLBOX_PREFIX)

        if felix:
            staged.mkdir()
            for item in sorted(TOOLBOX_SOURCE.iterdir()):
                if item.is_file() and is_felix(item.name):
                    shutil.copy2(item, staged / item.name)
            # `references/` goes to every study whatever solves it. The split above is
            # by solver because most of this toolbox writes or reads OpenFOAM cases and
            # is useless to Felix, but a published constant has no solver: Ghia's
            # tabulated cavity profiles and the drag on a sphere are the same numbers
            # whichever code produced the flow. Leaving them out had a cost that was
            # visible before the cause was: study 20261122-143650-ce93 ran three spheres
            # on Felix, needed the standard drag correlations, found nothing to read and
            # worked from memory, saying so three times in its own write-up.
            source_refs = TOOLBOX_SOURCE / "references"
            if source_refs.is_dir():
                shutil.copytree(source_refs, staged / "references",
                                ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copytree(
                TOOLBOX_SOURCE, staged,
                ignore=lambda folder, names: [
                    n for n in names
                    if n == "__pycache__" or (Path(folder) == TOOLBOX_SOURCE and is_felix(n))
                ],
            )
        env_note = staged / "ENVIRONMENT.md"
        if env_note.is_file() and local_workspace() == "native":
            env_note.write_text(
                NATIVE_ENVIRONMENT_NOTE + env_note.read_text(encoding="utf-8"),
                encoding="utf-8")

        readme = TOOLBOX_SOURCE / "README.md"
        if readme.is_file():
            kept: list[str] = []
            table_seen = False
            for line in readme.read_text(encoding="utf-8").splitlines():
                row = _TOOLBOX_ROW.match(line)
                if row:
                    table_seen = True
                    if is_felix(Path(row.group(1)).name) == felix:
                        kept.append(line)
                    continue
                if felix and table_seen:
                    break  # past the table: OpenFOAM's environment, templates, notes
                kept.append(line)
            (staged / "README.md").write_text("\n".join(kept) + "\n", encoding="utf-8")
        _staged_toolboxes[key] = staged
        return staged


def _sync_toolbox_timed(backend: Backend, solver: str = solvers.OPENFOAM) -> None:
    """`_sync_toolbox` under its stopwatch, for the background thread `session` runs
    it on. Never raises: a toolbox that could not be pushed is reported by
    `_sync_toolbox` itself, and the session goes on without it."""
    try:
        with _timed("sync_toolbox"):
            _sync_toolbox(backend, solver)
    except Exception as exc:  # noqa: BLE001 - see docstring
        console.print(f"[yellow]toolbox sync skipped:[/] {exc}")


def _fetch_hook(capture: Capture | None):
    """Register fetched files as artifacts, and draw them if the terminal can."""

    def handle(paths: list[Path]) -> None:
        for path in paths:
            if capture is not None:
                capture.artifact(path)
            images.show(path)

    return handle


def _pickup_results(backend: Backend, capture: Capture | None, home: str) -> None:
    """If a results file happens to be there, capture it. Nothing requires one."""
    if capture is None:
        return
    try:
        raw = backend.get_file(f"{home.rstrip('/')}/{RESULTS_FILE}")
    except BackendError:
        return
    try:
        capture.result(json.loads(raw.decode("utf-8")))
    except (ValueError, UnicodeDecodeError):
        return


def _pickup_results_timed(backend: Backend, capture: Capture | None, home: str) -> None:
    """`_pickup_results` under its stopwatch, for the close-down's side thread.
    Never raises: nothing requires a results file, and the close-down must finish."""
    try:
        with _timed("close.pickup_results"):
            _pickup_results(backend, capture, home)
    except Exception:  # noqa: BLE001 - see docstring
        pass


def _warn(message: str) -> None:
    console.print(f"[yellow]{message}[/]")


if __name__ == "__main__":
    main()
