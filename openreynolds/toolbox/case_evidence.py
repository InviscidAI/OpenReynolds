#!/usr/bin/env python3
"""Everything a second engineer would open to check a solved case, in one page of text.

    python3 case_evidence.py .                 # every solved case under here, newest first
    python3 case_evidence.py . --stamp FILE    # only if something was solved since FILE was touched

For the newest cases: what code can settle about them (the same checks as verify.py), the
dictionaries, the boundary conditions, the end of the solver's log, and where every
quantity in postProcessing stood at 60, 80 and 100 per cent of its history. For the rest:
one line each with the cell count, which is what shows whether a mesh study was run.

No picture is in it, on purpose. What the result reviewers (openreynolds/result_review.py)
are shown is this page, the request and the answer, and a convincing render of a wrong case
cannot help it there.

Prints JSON: {"cases": [names], "text": "..."}, or writes it with --json. Exit code: 0, 3 when
nothing has been solved (or nothing since the stamp), 2 when there is no such directory. Needs
no OpenFOAM.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grid  # noqa: E402  (sibling scripts, not a package)
import results  # noqa: E402
import verify  # noqa: E402

DETAILED = 3
"""How many cases are printed in full. The newest, which is where the answer came from."""
PER_FILE = 5000
PER_CASE = 26000
LOG_TAIL = 3000
DEPTH = 5
NUMBER = re.compile(r"\d+(\.\d+)?(e[+-]?\d+)?$", re.I)
SKIP = re.compile(r"(processors?\d*|polyMesh|postProcessing|VTK|\..*)$")
WRITERS = (".py", ".sh", ".md")


def find_cases(root: Path) -> list[Path]:
    out = []
    for here, dirs, _ in os.walk(root):
        p = Path(here)
        depth = len(p.relative_to(root).parts)
        dirs[:] = sorted(d for d in dirs if not SKIP.match(d) and not NUMBER.match(d)) if depth < DEPTH else []
        if (p / "system" / "controlDict").is_file():
            out.append(p)
            dirs[:] = [d for d in dirs if d not in ("system", "constant")]
    return out


def solved_at(case: Path) -> float:
    """When a time later than 0 was last written, or 0.0. A decomposed case has its times in
    the processor directories."""
    newest = 0.0
    for holder in [case, *case.glob("processor*")]:
        for d in holder.iterdir() if holder.is_dir() else ():
            if NUMBER.match(d.name) and float(d.name) > 0 and d.is_dir():
                newest = max(newest, d.stat().st_mtime)
    return newest


def strip(text: str) -> str:
    """A dictionary without its banner, header, comments and blank lines."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    text = re.sub(r"FoamFile\s*\{.*?\}", "", text, count=1, flags=re.S)
    return "\n".join(line.rstrip() for line in text.splitlines() if line.strip())


def field(text: str) -> str:
    """A field file without its cell values: what is set, not what was solved."""
    return re.sub(r"(nonuniform\s+List<\w+>)\s*\d+\s*\(.*?\n\)", r"\1 (values left out)", text, flags=re.S)


def read(path: Path, limit: int = PER_FILE) -> str:
    try:
        if path.stat().st_size > 4_000_000:
            return f"({path.stat().st_size:,} bytes, not shown)"
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"(could not be read: {exc})"
    if "\0" in text[:2000]:
        return "(binary)"
    text = strip(field(text))
    return text if len(text) <= limit else text[:limit] + f"\n[... {len(text) - limit:,} more characters, cut here]"


def histories(case: Path) -> str:
    """Every postProcessing table: its header, and its row at 60, 80 and 100 per cent."""
    out = []
    root = case / "postProcessing"
    files = sorted((p for p in root.rglob("*") if p.is_file() and p.suffix in (".dat", ".csv", "")),
                   key=lambda p: -p.stat().st_mtime) if root.is_dir() else []
    for p in files[:14]:
        try:
            lines = [x for x in p.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
        except OSError:
            continue
        head = [x for x in lines if x.startswith("#")]
        rows = [x for x in lines if not x.startswith("#")]
        out.append(f"{p.relative_to(case).as_posix()}  ({len(rows)} rows)")
        out += [x[:300] for x in head[-6:]]
        for i in sorted({int(len(rows) * .6), int(len(rows) * .8), len(rows) - 1}):
            if 0 <= i < len(rows):
                out.append("  " + rows[i][:300])
    return "\n".join(out) or "(none)"


def cells(case: Path) -> str:
    count, _ = grid.cells_from_case(case)
    return f"{count:,} cells" if count else "cell count unknown"


def detail(case: Path, root: Path) -> str:
    out = [f"=== CASE {case.relative_to(root).as_posix() or '.'}  ({cells(case)})", "",
           "--- what code settles (verify.py; a check nobody ran is NOT DONE)"]
    log = results.find_solver_log(case)
    log = Path(log) if log else None
    for check in (lambda: verify.solution(case, log), lambda: verify.mesh(case),
                  lambda: verify.walls(case, verify.is_laminar(case)), lambda: verify.conservation(log)):
        try:
            c = check()
            out.append(f"  {c['status']:<10}{c['check']:<14}{c['said'][:900]}")
        except Exception as exc:  # noqa: BLE001 - an instrument that fails is not a verdict
            out.append(f"  NOT DONE   (an instrument could not read this case: {exc})")
    out += ["", "--- quantities, from postProcessing", histories(case)]
    start = case / "0" if (case / "0").is_dir() else case / "0.orig"
    files = [case / "system" / n for n in ("controlDict", "fvSchemes", "fvSolution", "fvOptions", "blockMeshDict", "snappyHexMeshDict")]
    if (case / "constant").is_dir():
        files += sorted(p for p in (case / "constant").rglob("*") if p.is_file() and "polyMesh" not in p.parts
                        and "triSurface" not in p.parts and p.suffix not in (".stl", ".obj", ".gz", ".eMesh"))
    if start.is_dir():
        files += sorted(p for p in start.rglob("*") if p.is_file() and not p.name.endswith(".gz"))
    used = 0
    for p in files:
        if not p.is_file():
            continue
        text = read(p)
        if used + len(text) > PER_CASE:
            out.append(f"\n--- {p.relative_to(case).as_posix()}\n(not shown: this case's space is used)")
            continue
        used += len(text)
        out.append(f"\n--- {p.relative_to(case).as_posix()}\n{text}")
    if log:
        tail = log.read_text(encoding="utf-8", errors="replace")[-LOG_TAIL:]
        out.append(f"\n--- {log.name}, its end\n{tail}")
    return "\n".join(out)


def collect(root: Path, since: float = 0.0) -> dict:
    root = root.resolve()
    cases = sorted(((solved_at(c), c) for c in find_cases(root)), key=lambda t: -t[0])
    cases = [(t, c) for t, c in cases if t > 0]
    if not cases or cases[0][0] <= since:
        return {"cases": [], "text": ""}
    out = [f"{len(cases)} solved case(s) in this study, newest first:"]
    out += [f"  {c.relative_to(root).as_posix() or '.'}  {cells(c)}" for _, c in cases[:40]]
    if len(cases) > DETAILED:
        out.append(f"The newest {DETAILED} follow in full. The others are the lines above.")
    for _, c in cases[:DETAILED]:
        out += ["", detail(c, root)]
    written = sorted(p.relative_to(root).as_posix() for p in root.glob("*") if p.is_file() and p.suffix in WRITERS)
    if written:
        out += ["", "Scripts and notes beside the cases: " + ", ".join(written[:30])]
    return {"cases": [c.relative_to(root).as_posix() or "." for _, c in cases[:DETAILED]],
            "text": "\n".join(out)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="the study's directory, or a case")
    parser.add_argument("--stamp", type=Path, help="say nothing unless a case was solved after this file was touched")
    parser.add_argument("--json", type=Path, help="write it there instead of printing it")
    args = parser.parse_args(argv)
    if not args.root.is_dir():
        print(f"{args.root} is not a directory", file=sys.stderr)
        return 2
    since = args.stamp.stat().st_mtime if args.stamp and args.stamp.exists() else 0.0
    found = collect(args.root, since)
    if args.json:
        args.json.write_text(json.dumps(found), encoding="utf-8")
    else:
        print(json.dumps(found))
    return 0 if found["cases"] else 3


if __name__ == "__main__":
    sys.exit(main())
