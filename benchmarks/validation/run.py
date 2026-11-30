#!/usr/bin/env python3
"""Run one validation case in the workspace image and grade it.

    python benchmarks/validation/run.py CASE               # solve on Modal, then grade
    python benchmarks/validation/run.py CASE --local       # solve in Docker on this machine
    python benchmarks/validation/run.py CASE --grade-only  # regrade what is in out/

A case is `cases/<slug>/`:

    case.json    paper, reference provenance, conditions (written by hand)
    reference/   the experiment's numbers as CSV, each traced to case.json
    run.sh       builds, meshes, solves; writes small CSVs into out/ (runs in the image,
                 OpenFOAM v2512 sourced, cwd a scratch copy of the case, $CORES set,
                 the repository's toolbox at $TOOLBOX)
    grade.py     reads out/ and reference/, writes result.json and fig.png (host python)
    out/         what the run produced; committed, so the grade can be recomputed

Solving and grading are separate on purpose: `tests/test_validation_suite.py` regrades
every case from the committed CSVs, so a published number cannot drift from its data.
"""
from __future__ import annotations

import argparse, io, os, shlex, subprocess, sys, tarfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMAGE = "ghcr.io/inviscidai/reynolds-workspace:2512"
SKIP = {"out", "result.json", "fig.png", "__pycache__", "grade.py"}
MAX_OUT = 8 * 1024 * 1024  # out/ is committed; a field dump does not belong in it

# `set -e` is run.sh's own business; the exit code comes back either way.
SHELL = (
    "for rc in /usr/lib/openfoam/openfoam*/etc/bashrc /openfoam/bashrc; do "
    "[ -f $rc ] && . $rc >/dev/null 2>&1 && break; done; "
    "export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 OMP_NUM_THREADS=1; "
    "export OMPI_MCA_rmaps_base_oversubscribe=1; "
    "export LD_PRELOAD=/usr/local/lib/libfoamnotadmin.so; "
    "mkdir -p out; bash run.sh > out/run.log 2>&1; rc=$?; "
    "tail -c 60000 out/run.log > out/run.tail && mv out/run.tail out/run.log; exit $rc"
)


def pack(case: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for p in sorted(case.iterdir()):
            if p.name not in SKIP:
                t.add(p, arcname="case/" + p.name)
        t.add(HERE / "foamkit.py", arcname="foamkit.py")
        t.add(HERE.parents[1] / "openreynolds" / "toolbox", arcname="toolbox",
              filter=lambda i: None if "__pycache__" in i.name else i)
    return buf.getvalue()


def unpack_out(case: Path, blob: bytes) -> None:
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as t:
        t.extractall(case, filter="data")


def solve_local(case: Path, cores: int) -> int:
    """Docker on this machine (through WSL on Windows)."""
    script = (
        "set -e; d=$(mktemp -d); tar xzf - -C $d; cd $d; "
        f"docker run --rm --cpus {cores} -e CORES={cores} -e TOOLBOX=/w/toolbox -v $d:/w -w /w/case "
        f"--entrypoint bash {IMAGE} -c {shlex.quote(SHELL)} >&2 || rc=$?; "
        "tar czf - -C case out; rm -rf $d; exit ${rc:-0}"
    )
    cmd = (["wsl", "-d", os.environ.get("VALIDATION_WSL", "Ubuntu-24.04"), "-u", "root", "--exec"] if os.name == "nt" else []) + ["bash", "-c", script]
    done = subprocess.run(cmd, input=pack(case), stdout=subprocess.PIPE)
    if done.stdout:
        unpack_out(case, done.stdout)
    return done.returncode


def solve_modal(case: Path, cores: int) -> int:
    import modal
    import modal_job

    fn = {2: modal_job.job2, 4: modal_job.job4, 8: modal_job.job8, 16: modal_job.job16}[cores]
    with modal.enable_output(), modal_job.app.run():
        rc, blob = fn.remote(pack(case), cores, SHELL, MAX_OUT)
    if rc == 97:
        print("out/ is larger than 8 MB: write profiles and numbers, not fields")
    if blob:
        unpack_out(case, blob)
    return rc


def grade(case: Path) -> int:
    return subprocess.run([sys.executable, "grade.py"], cwd=case,
                          env=dict(os.environ, PYTHONPATH=str(HERE), PYTHONUTF8="1")).returncode


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("case")
    a.add_argument("--local", action="store_true")
    a.add_argument("--grade-only", action="store_true")
    a.add_argument("--cores", type=int, default=4, choices=(2, 4, 8, 16))
    o = a.parse_args()
    case = HERE / "cases" / o.case
    if not (case / "case.json").is_file():
        a.error(f"no case {o.case}")
    if not o.grade_only:
        t0 = time.time()
        rc = solve_local(case, o.cores) if o.local else solve_modal(case, o.cores)
        wall = time.time() - t0
        (case / "out").mkdir(exist_ok=True)
        (case / "out" / "run.json").write_text(
            '{"wall_s": %.0f, "cores": %d, "where": "%s", "image": "%s", "rc": %d}\n'
            % (wall, o.cores, "local" if o.local else "modal", IMAGE, rc))
        print(f"solve rc={rc} in {wall:.0f}s; log in {case / 'out' / 'run.log'}")
        if rc:
            return rc
    return grade(case)


if __name__ == "__main__":
    sys.exit(main())
