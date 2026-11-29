"""The loop: one bash block a step, on the machine with OpenFOAM, until the mesh checks out.

Small on purpose. There is no tool schema, no state machine, no spec language and no
compiler: a thread of messages, a fenced command taken out of each one, the command's
output put back in, and a picture alongside it whenever the command drew one. Every
mechanism this file does not have was in the thing it replaces, and none of them were
what made a mesh right.

Three things it does own, because they are what the model cannot check about itself:

* **the picture arrives** -- a command that writes a PNG has that PNG attached to its
  output, so seeing is not something the agent has to remember to arrange;
* **the finish is verified** -- `echo MESH_DONE` does not end the run, `check.py` does,
  and a failed check is handed back as work rather than reported as success;
* **the budget** -- steps and wall clock, so a run that is going nowhere stops going
  there.
"""

from __future__ import annotations

import json
import posixpath
import re
import shlex
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .. import images
from ..llm import Listener, ProviderError, endpoint_key, make_provider
from .brief import MESH_DONE, remark_message, system_prompt, task_message
from .check import LOOK, Check, verify

SNAPSHOT_REL = "renders/mesh_before.json"
"""Where the pre-run measurement is kept. Beside the render the check writes, so a
case directory still holds exactly one place for what the desk measured."""

MAX_STEPS = 30
"""Enough for a shape, a look, two or three revisions, a refine and a finish. A run
that has not converged by here is not one step from converging."""

MAX_SECONDS = 900.0
"""Fifteen minutes, and it was briefly twenty, which the measurement then argued back.

Every desk that succeeded finished inside eleven minutes -- 1.9 to 5.2 across the six
2D and 3D acceptance runs, 10.6 for the aerofoil, which is the longest success on
record. The one that failed ran 942 s and eight commands and produced nothing at all.
So past roughly ten minutes this desk is not slow, it is stuck, and the cheapest thing
to do with the caller's time is give it back: the caller has bash, the templates and
`mesh_look.py`, and on the hardest prompt measured it did better with them than the
desk did (`qa-runs/AB-MESH-TOOL.md`)."""

STEP_TIMEOUT_S = 240
"""One command. Longer work goes in the background and is polled -- the brief says so."""

MAX_REPLY_TOKENS = 8000
OUTPUT_CHARS = 6000
"""What comes back from one command. Mesh logs are long and repetitive, and the news is
at both ends -- the command that failed and the summary that followed -- so a long
output is cut in the middle rather than truncated."""

TRANSCRIPT_ROWS = 40
"""How far back into the session's transcript to look for the person's own words."""

SAID_LINES = 6
"""How many of them travel with the job. The last few are the ones that are about
this mesh; a whole session's worth would bury the request in an older study's."""

RETRY_STATUSES = {408, 429, 500, 502, 503, 504, 529}
"""Model-API failures worth one more try: overloaded, rate-limited, gateway. A 400 or
a 401 says the same thing twice."""

RETRY_PAUSE_S = 5.0

NUDGE_AT_STEP = 12
"""When to say out loud that there is still no mesh.

The failure this addresses, measured: on the hardest prompt the desk spent its whole
budget deriving tangent geometry in closed form and never ran a mesher at all -- 942 s,
eight commands, nothing on disk. Meanwhile the same model with bash alone built the
correct shape by drawing small numbered scripts and checking each one. A desk that has
not meshed anything after a dozen commands is answering the wrong question, and the
answer is not more thinking, it is a coarse mesh to look at."""

KEEP_IMAGES = 2
"""Pictures kept in the thread. Older observations keep their words and lose their
image: a render is 800-1300 tokens and the fifth-oldest one is answering a question
that was settled three steps ago."""

_FENCE = re.compile(r"```(?:bash|sh|shell)?\s*\n(.*?)```", re.DOTALL)
_PNG = re.compile(r"[\w./~-]*\.png\b")


@dataclass
class Step:
    """One lap, as the record keeps it."""

    cmd: str
    exit_code: int | None
    """None when the workspace moved the command to a detached job before it ended
    (`ExecResult.promoted`): there is no exit code yet, and the job has it."""
    seconds: float
    output: str = ""
    image: str = ""
    """Workspace path of the picture that came back, when one did."""


@dataclass
class MeshResult:
    ok: bool = False
    case_rel: str = ""
    case_dir: str = ""
    summary: str = ""
    """The agent's own closing words -- what it built and what it did not check."""
    check: Check | None = None
    png: bytes | None = None
    steps: list[Step] = field(default_factory=list)
    seconds: float = 0.0
    tokens: dict[str, int] = field(default_factory=dict)
    error: str = ""
    remarks: list[str] = field(default_factory=list)
    """What the person said while this ran, in their words. Reported back so the
    calling agent is not the last to hear about a change it did not make."""
    stopped: str = ""
    """Empty when it finished on its own terms; else 'steps', 'time' or 'provider'."""


class Mesher:
    """The mesh desk, wired to a workspace and a model.

    One instance per session; `run` is one geometry. It holds no state between runs
    beyond the provider client, so a second call starts from a clean thread.
    """

    def __init__(self, cfg: Any, backend: Any, store: Any, home: str,
                 on_step: Callable[[Step], None] | None = None,
                 interject: Callable[[], str | None] | None = None,
                 headers: dict[str, str] | None = None):
        self.cfg = cfg
        self.headers = dict(headers or {})
        """Sent on every model request: the session's `X-Study-Id`, so the service bills
        the mesher's calls to the study and judges them against its ceiling. A trial
        account's call without it is refused (foamd `trial_needs_study`)."""
        self.backend = backend
        self.store = store
        """The session's transcript, read for what the person actually said."""
        self.home = (home or backend.workspace_root).rstrip("/")
        self.on_step = on_step
        self.interject = interject
        """Drains anything the person has typed since the last call, or None.

        The same callable the main loop uses between its own tool calls. Held here as
        well because this desk holds the thread for minutes at a time, and a remark
        that waits that long is a remark that arrives after the thing it was about."""
        self.model = cfg.mesher_model or cfg.model
        self.provider = make_provider(cfg, model=self.model, default_headers=self.headers)
        self._endpoint = endpoint_key(cfg, self.model)
        """What `provider` was built for; see `_follow`."""
        self.effort = cfg.mesher_effort or "high"
        self.max_steps = int(cfg.mesher_max_steps or MAX_STEPS)
        self.max_seconds = float(cfg.mesher_max_seconds or MAX_SECONDS)

    # -- the run ---------------------------------------------------------------

    def _follow(self) -> None:
        """Pick up a mid-study `/model`: the model is read from the session's config at
        every run, and the client rebuilt only when the provider, key or endpoint moved."""
        self.model = self.cfg.mesher_model or self.cfg.model
        endpoint = endpoint_key(self.cfg, self.model)
        if endpoint != self._endpoint:
            self._endpoint = endpoint
            self.provider = make_provider(self.cfg, model=self.model, default_headers=self.headers)

    def run(self, request: str, case: str | None = None) -> MeshResult:
        self._follow()
        case_rel = _case_name(case)
        case_dir = f"{self.home}/{case_rel}"
        started = time.monotonic()
        self._sent: dict[str, tuple[int, int]] = {}
        result = MeshResult(case_rel=case_rel, case_dir=case_dir)
        try:
            self.backend.exec(f"mkdir -p {shlex.quote(case_dir)}", timeout_s=60)
        except Exception as exc:  # noqa: BLE001 - the workspace answered badly; say so
            result.error = f"could not make the case directory: {exc}"
            result.seconds = time.monotonic() - started
            return result

        before = self._snapshot(case_dir)
        """What was already in this case directory when the run started.

        Only ever non-empty on a re-run -- an edit, a "make it 2 mm wider". It exists
        so the finish check can answer the one question it could not previously ask:
        did anything actually change? A desk that rebuilds the OLD geometry, verifies
        the OLD geometry and reports success passes every other clause, because after a
        no-op there is a perfectly valid mesh of the right rough size."""

        system = system_prompt(STEP_TIMEOUT_S)
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": [{"type": "text",
                                          "text": task_message(request, case_dir, case_rel,
                                                               self._said())}]}
        ]
        last_text = ""
        turns = 0
        """Every lap counts against the budget, not only the ones that ran a command:
        a desk that answers with prose, or says done to a check that refuses it, is
        spending the same minutes and would otherwise loop until the clock."""

        while True:
            if turns >= self.max_steps:
                result.stopped = "steps"
                break
            if time.monotonic() - started >= self.max_seconds:
                result.stopped = "time"
                break
            try:
                turn = self._turn(system, messages)
            except ProviderError as exc:
                result.error = f"the model call failed: {exc}"
                result.stopped = "provider"
                break
            turns += 1
            _add(result.tokens, turn.tokens)
            said = _assistant(turn)
            if said is None:
                # A turn that is all reasoning and no words. Sending it back verbatim
                # is a 400 from the Messages API ("text content blocks must be
                # non-empty") which killed a whole run mid-mesh, so the empty turn is
                # dropped and the desk is asked for the command it did not send.
                _observe(messages, "That message arrived empty. Send one fenced ```bash "
                                   "block with the command you want run.")
                continue
            messages.append(said)
            last_text = turn.text.strip() or last_text

            remark = self._remark(messages, result)

            cmd, complaint = parse_action(turn.text)
            if complaint:
                _observe(messages, complaint)
                continue

            if _is_finish(cmd) and remark:
                # Somebody spoke in the same breath as "done". Their words are the
                # newer instruction, so the run continues rather than closing on a
                # shape that was right one message ago.
                continue

            if _is_finish(cmd):
                result.summary = _summary(turn.text)
                check = verify(self.backend, case_dir, case_rel, request, before)
                result.check = check
                if check.ok:
                    result.ok = True
                    break
                _observe(messages, check.as_refusal())
                continue

            step = self._exec(cmd, case_dir, messages)
            result.steps.append(step)
            if len(result.steps) == NUDGE_AT_STEP and not _has_mesh(result.steps):
                _observe(messages, NUDGE)
            if self.on_step:
                try:
                    self.on_step(step)
                except Exception:  # noqa: BLE001 - a progress line may not end a run
                    pass
            _evict(messages)

        result.seconds = time.monotonic() - started
        if not result.ok and result.check is None:
            # The run ended without saying done -- out of steps, out of time, or the
            # model call failed. What is on disk may still be a finished mesh, and a
            # mesh nobody looked at is exactly the failure this desk exists to end.
            # Measured, not assumed: a T10 run built 91,000 cells, hit a 400 on its
            # next model call, and was reported as "nothing was meshed".
            result.check = verify(self.backend, case_dir, case_rel, request, before)
            result.ok = result.check.ok
        if not result.summary:
            result.summary = _summary(last_text)
        result.png = self._render_bytes(result)
        return result

    def _snapshot(self, case_dir: str) -> dict:
        """The mesh already in the case directory, measured, or {} if there is none.

        Whether a mesh is there is asked DIRECTLY, with a `stat` of the one file that
        settles it, rather than smuggled into the shell as `test -f ... && ...`. Two
        reasons, and the second is the one that matters: a shell guard makes the
        "nothing was here" answer indistinguishable from "the look produced nothing",
        and a backend that cannot answer at all then looks like a case with a mesh in
        it. Asked directly, every failure -- missing file, unreachable workspace,
        unreadable JSON -- falls to the same safe default of NO snapshot, which means
        the no-op guard simply does not fire. A guard that cannot fire is the right
        failure mode here; one that fires on bad information would refuse correct
        first-time meshes.

        `--no-check` skips checkMesh and draws no picture: all this needs is cell
        count, bounds and patch areas.
        """
        try:
            info = self.backend.stat(f"{case_dir}/constant/polyMesh/points")
        except Exception:  # noqa: BLE001 - no mesh here is the common path
            return {}
        if getattr(info, "is_dir", False) or not getattr(info, "size", 0):
            return {}
        cmd = (f"python3 {LOOK} . --no-check --json {SNAPSHOT_REL} >/dev/null 2>&1; "
               f"cat {SNAPSHOT_REL}")
        try:
            outcome = self.backend.exec(cmd, cwd=case_dir, timeout_s=120)
        except Exception:  # noqa: BLE001 - no snapshot is not a reason not to mesh
            return {}
        text = outcome.output or ""
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return {}
        try:
            payload = json.loads(text[start:end + 1])
        except ValueError:
            return {}
        return payload if isinstance(payload, dict) and payload.get("cells") else {}

    # -- the person ------------------------------------------------------------

    def _said(self) -> list[str]:
        """The last few things the person typed in this session, verbatim.

        Read off the transcript the session is already writing, so nothing new has to
        be plumbed through the calling agent, and what reaches the desk is the person's
        own words rather than a paraphrase of them.
        """
        try:
            rows = self.store.recent_messages(TRANSCRIPT_ROWS)
        except Exception:  # noqa: BLE001 - no transcript is not a reason not to mesh
            return []
        said = [" ".join(str(row.get("content") or "").split())
                for row in rows if row.get("role") == "user"]
        return [line[:600] for line in said if line][-SAID_LINES:]

    def _remark(self, messages: list[dict[str, Any]], result: "MeshResult") -> str:
        """Anything the person has typed since the last step, put into the thread."""
        if self.interject is None:
            return ""
        try:
            text = self.interject()
        except Exception:  # noqa: BLE001 - a remark that cannot be read may not end a run
            return ""
        if not (text or "").strip():
            return ""
        _observe(messages, remark_message(text))
        result.remarks.append(text.strip())
        return text.strip()

    def _turn(self, system: str, messages: list[dict[str, Any]]) -> Any:
        """One model call, retried once when the failure is one that passes.

        A desk five minutes into a mesh is expensive to lose to an overloaded endpoint,
        and the run cannot resume: the next call starts a clean thread. A 400 is not
        retried -- it is a fact about the request, and repeating it costs the same
        error twice."""
        for attempt in (1, 2):
            try:
                return self.provider.stream(
                    model=self.model, system=system, messages=messages, tools=[],
                    effort=self.effort, max_tokens=MAX_REPLY_TOKENS, listener=Listener(),
                )
            except ProviderError as exc:
                if attempt == 2 or exc.status_code not in RETRY_STATUSES:
                    raise
                time.sleep(RETRY_PAUSE_S)
        raise AssertionError("unreachable")

    # -- the machine -----------------------------------------------------------

    def _exec(self, cmd: str, case_dir: str, messages: list[dict[str, Any]]) -> Step:
        t0 = time.monotonic()
        try:
            outcome = self.backend.exec(cmd, cwd=case_dir, timeout_s=STEP_TIMEOUT_S)
        except Exception as exc:  # noqa: BLE001 - the workspace, not the command
            seconds = time.monotonic() - t0
            _observe(messages, f"the command could not be run: {exc}")
            return Step(cmd=cmd, exit_code=-1, seconds=seconds, output=str(exc))
        seconds = time.monotonic() - t0
        output = outcome.output or ""
        if outcome.job_id:
            output = (f"{output}\nThis outran the {STEP_TIMEOUT_S} s window and is now "
                      f"running detached as job {outcome.job_id}. Poll its log with "
                      "`tail`; do not start it again.")
        body = _clip(output, OUTPUT_CHARS)
        if outcome.exit_code is None:
            # A promoted command has no exit code here -- the job has it. `exit None`
            # would be read as a number, and `exit 0` (what the backend used to say
            # for this shape) as a mesh that was built.
            head = f"no exit code yet: running as job {outcome.job_id} ({seconds:.0f} s)"
        else:
            head = f"exit {outcome.exit_code} ({seconds:.0f} s)"
        if outcome.truncated and outcome.log_path:
            head += f"; output cut, all of it is at {outcome.log_path}"
        blocks: list[dict[str, Any]] = [{"type": "text", "text": f"{head}\n{body}".rstrip()}]

        path, data = self._picture(cmd, case_dir)
        if data:
            blocks.append(images.attachment(images.downscale(data, "image/png"), "image/png"))
        messages.append({"role": "user", "content": blocks})
        return Step(cmd=cmd, exit_code=outcome.exit_code, seconds=seconds,
                    output=body, image=path)

    def _picture(self, cmd: str, case_dir: str) -> tuple[str, bytes | None]:
        """The PNG this command wrote, if it wrote one it named.

        No protocol and nothing for the model to remember: it renders, and the render
        arrives. Only the last path named is fetched -- a command that draws four
        panels into one file is the normal case, and four separate pictures a step is
        a token bill nobody asked for.

        A file that has not changed since it was last sent is not sent again. A command
        that merely mentions an old render (a `cat` of a script, an `ls`) would
        otherwise put yesterday's picture in front of the desk as if the command had
        just drawn it -- which is the exact mistake this whole segment exists to stop,
        in the one place that is the harness's fault rather than the model's.
        """
        for name in reversed(_PNG.findall(cmd)):
            # Resolved, not stripped: `lstrip('./')` takes any run of dots and slashes,
            # so `../renders/look.png` was looked for inside the case and `.look.png`
            # lost its leading dot. A path the command named is the path it wrote.
            path = posixpath.normpath(posixpath.join(case_dir, name))
            try:
                info = self.backend.stat(path)
            except Exception:  # noqa: BLE001 - not there is the common case
                continue
            if info.is_dir or not info.size or info.size > images.MAX_ATTACH_BYTES:
                continue
            if self._sent.get(path) == (info.size, info.mtime):
                continue
            try:
                data = self.backend.get_file(path, limit=info.size)
            except Exception:  # noqa: BLE001
                continue
            if len(data) == info.size:
                self._sent[path] = (info.size, info.mtime)
                return path, data
        return "", None

    def _render_bytes(self, result: MeshResult) -> bytes | None:
        """The picture the tool result carries back: the one the check drew."""
        path = (result.check.render_abs or result.check.render) if result.check else ""
        if not path:
            return None
        try:
            info = self.backend.stat(path)
            if info.size and info.size <= images.MAX_ATTACH_BYTES:
                data = self.backend.get_file(path, limit=info.size)
                return data if len(data) == info.size else None
        except Exception:  # noqa: BLE001 - a missing picture is not a failed mesh
            return None
        return None


# -- reading what the model sent ----------------------------------------------


def parse_action(text: str) -> tuple[str, str]:
    """The one command in a message, or what to say back about it.

    Returns `(cmd, "")` or `("", complaint)`. Both halves matter: a model that wrote
    two blocks has to be told which one would have run, and a model that wrote none is
    usually explaining itself at length instead of acting.
    """
    blocks = [b.strip() for b in _FENCE.findall(text or "") if b.strip()]
    if not blocks:
        return "", ("There was no bash block in that message, so nothing ran. Send one "
                    "fenced ```bash block containing the command you want run, and "
                    "nothing else that needs running.")
    if len(blocks) > 1:
        return "", (f"That message had {len(blocks)} bash blocks and none of them ran. "
                    "One block per message: put the whole command -- a heredoc, a "
                    "pipeline, `&&` -- in a single block.")
    return blocks[0], ""


_FINISH = re.compile(rf"^echo\s+[\"']?{MESH_DONE}[\"']?$")


def _is_finish(cmd: str) -> bool:
    """Whether this block *is* the finish command, not whether it mentions it.

    It used to be a search for the word anywhere in the block, and a model that
    writes `# echo MESH_DONE once checkMesh passes` above a perfectly ordinary
    command -- which is a very normal thing to write, since the brief hands it the
    token -- had that command silently never run, and got the finish check's refusal
    as the answer to something it had not asked. The token is a whole command or it
    is a word in a comment.
    """
    return bool(_FINISH.match(cmd.strip()))


def _summary(text: str) -> str:
    """The prose around the block: what the agent says it built."""
    without = _FENCE.sub("", text or "").strip()
    return "\n".join(line for line in without.splitlines() if line.strip()).strip()


# -- the thread ---------------------------------------------------------------


def _assistant(turn: Any) -> dict[str, Any] | None:
    """The turn as a thread entry, with empty blocks left out, or None if nothing is left.

    An empty text block is not a harmless nothing: the Messages API refuses the whole
    request that carries one, so a single empty turn ends the run several steps into a
    mesh that was going fine.
    """
    message = turn.as_message()
    content = [b for b in (message.get("content") or []) if not _is_empty(b)]
    if not content:
        return None
    message["content"] = content
    return message


def _is_empty(block: Any) -> bool:
    kind = block.get("type") if isinstance(block, dict) else getattr(block, "type", "")
    if kind != "text":
        return False
    text = block.get("text") if isinstance(block, dict) else getattr(block, "text", "")
    return not (text or "").strip()


NUDGE = (
    f"That is {NUDGE_AT_STEP} commands and nothing has been meshed yet. Whatever is "
    "left to work out about the shape, work it out in the mesh rather than before it: "
    "build the coarsest version that exists at all, run the mesher, and look at it. "
    "`/work/.toolbox/templates/` has a working 2D and 3D script that go from an "
    "outline to a checked polyMesh, and a shape that is 80% right and on disk is worth "
    "more than one that is exact and is not.")


def _has_mesh(steps: list[Step]) -> bool:
    """Whether any command so far has actually run a mesher.

    Read off the commands rather than asked of the workspace: a `test -f` would be
    another round trip on the very path this is trying to make cheaper, and a desk that
    has not typed `gmsh`, `blockMesh`, `snappyHexMesh`, `cartesianMesh` or `gmshToFoam`
    has certainly not meshed anything.
    """
    meshers = ("gmshtofoam", "blockmesh", "snappyhexmesh", "cartesianmesh",
               "cartesian2dmesh", "gmsh.model.mesh", "gmsh -", "foamymesh")
    joined = " ".join(step.cmd.lower() for step in steps)
    return any(name in joined for name in meshers)


def _observe(messages: list[dict[str, Any]], text: str) -> None:
    messages.append({"role": "user", "content": [{"type": "text", "text": text}]})


def _evict(messages: list[dict[str, Any]]) -> None:
    """Keep the last `KEEP_IMAGES` pictures; older ones become a line of text.

    The words stay, because the words are what the later steps reason from -- the
    measurements, the patch table, the checkMesh line. Only the picture goes.
    """
    seen = 0
    for message in reversed(messages):
        if message.get("role") != "user" or not isinstance(message.get("content"), list):
            continue
        blocks = message["content"]
        if not any(isinstance(b, dict) and b.get("type") == "image" for b in blocks):
            continue
        seen += 1
        if seen <= KEEP_IMAGES:
            continue
        kept = [b for b in blocks if not (isinstance(b, dict) and b.get("type") == "image")]
        kept.append({"type": "text", "text": "(the picture from this step is no longer shown)"})
        message["content"] = kept


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = limit // 3
    tail = limit - head
    cut = len(text) - limit
    return f"{text[:head]}\n... {cut} characters cut ...\n{text[-tail:]}"


def _add(total: dict[str, int], more: dict[str, int]) -> None:
    for key, value in (more or {}).items():
        total[key] = total.get(key, 0) + int(value or 0)


def _case_name(case: str | None) -> str:
    """A directory name under the study, never a path out of it."""
    name = (case or "").strip().strip("/")
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")
    return name or "mesh"
