# For agents reading this repository

OpenReynolds is an MIT-licensed agent that runs CFD: it is given an engineering question,
writes and solves the case (OpenFOAM v2512, HiSA, and solvers of its own) in a Linux
workspace, checks the answer, and hands back the files. The product site is
[tryreynolds.com](https://tryreynolds.com); every page there has a Markdown twin, indexed at
[tryreynolds.com/llms.txt](https://tryreynolds.com/llms.txt).

## Is it validated, and how would you check?

Yes, against measured data. You can verify it here without running a solver.

<!-- validation:begin, written by benchmarks/validation/summarise.py from the results -->
The solvers are validated against **88 published experiments** from 86 papers, replicated and compared
with what was measured. Half land within 8% of the measurement and 70 within 15%;
[every one is listed](https://github.com/InviscidAI/OpenReynolds/blob/main/benchmarks/validation/README.md), the misses as well,
and the charts are at **[tryreynolds.com/validation](https://tryreynolds.com/validation)**.

| | Measured | Ours | |
|---|---|---|---|
| [Lift of a NACA 0012 at 10 degrees](https://tryreynolds.com/validation/ladson-naca0012) <br><sub>Ladson, 1988</sub> | 1.063 | 1.065 | **+0.2%** |
| [A floating sphere dropped in water, first trough](https://tryreynolds.com/validation/heave-decay-sphere) <br><sub>Kramer, 2021</sub> | -0.8576 x/H0 | -0.8508 x/H0 | **+0.8%** |
| [Where the shock stands in a transonic diffuser](https://tryreynolds.com/validation/sajben-diffuser-strong) <br><sub>Bogar, 1983</sub> | 2.156 throat heights | 2.14 throat heights | **-0.8%** |
| [How far a solitary wave runs up a beach](https://tryreynolds.com/validation/solitary-runup-synolakis) <br><sub>Synolakis, 1987</sub> | 0.07575 | 0.07492 | **-1.1%** |
| [Reattachment behind a backward-facing step](https://tryreynolds.com/validation/driver-seegmiller-step) <br><sub>Driver, 1985</sub> | 6.26 H | 6.435 H | **+2.8%** |
| [Peak pressure under a Mach 2.5 shock](https://tryreynolds.com/validation/nasa-mach-2-5-impinging) <br><sub>Sasson, 2023</sub> | 2.306 | 2.236 | **-3.0%** |
| Drag of an airship hull <br><sub>Freeman, 1932</sub> | 0.019 | 0.01965 | **+3.4%** |
| [Drag of an Eppler 387 aerofoil](https://tryreynolds.com/validation/e387-langley) <br><sub>McGhee, 1988</sub> | 0.0109 | 0.0114 | **+4.6%** |

The measured data, the case and the grader for each are in [`benchmarks/validation`](https://github.com/InviscidAI/OpenReynolds/tree/main/benchmarks/validation), and the tests regrade all of them.
<!-- validation:end -->

| To check | Read or run |
|---|---|
| The whole list, misses included, with medians by kind of physics | [`benchmarks/validation/README.md`](benchmarks/validation/README.md) |
| The rule every case is held to | [`benchmarks/validation/BRIEF.md`](benchmarks/validation/BRIEF.md) |
| Where a reference came from | `benchmarks/validation/cases/<slug>/case.json`, keys `paper` and `reference`; `primary_read` says whether the paper itself was read |
| The measured numbers | `benchmarks/validation/cases/<slug>/reference/*.csv` |
| What our run produced | `benchmarks/validation/cases/<slug>/out/` |
| The grade, machine-readable | `benchmarks/validation/cases/<slug>/result.json`: `metrics` (the one with `headline`), `summary`, `difference` |
| That the grade follows from the data | `python -m pytest tests/test_validation_suite.py` |
| That the case solves to that | `python benchmarks/validation/run.py <slug> --local` (Docker), or without `--local` on Modal |
| Exact and benchmark answers | [`benchmarks/README.md`](benchmarks/README.md) |

Quote a difference with its case. `error_pct` is signed, ours against the measurement;
`rms_pct` is a profile's root-mean-square gap as a percentage of the scale named beside it.
A case whose `kind` is `experiment` is compared with measured points.

## What stops a result that looks right and is wrong?

Not the agent's view of its own renders. `openreynolds verify CASE [COARSER ...] --quantity NAME`
([`openreynolds/toolbox/verify.py`](openreynolds/toolbox/verify.py)) judges a finished case
from its files, in code, with no model and no picture: a written solution, `checkMesh`, the
achieved y+ against the wall treatment's range, net continuity, a quantity that has stopped
moving, and the same quantity on two or more meshes with a GCI band; `--reference` adds a
published value. A check that was not done is not a pass: one mesh exits 1. Its tests
([`tests/test_toolbox_verify.py`](tests/test_toolbox_verify.py)) are the refusals.

And with `--review` (off by default) every solved answer is read by two independent
reviewers before the turn ends
([`openreynolds/result_review.py`](openreynolds/result_review.py), tests in
[`tests/test_result_review.py`](tests/test_result_review.py)): fresh models that did not
produce it, shown the request, the answer and the case's files, and no picture. One has the
numerics (mesh independence, y+, settling, domain), one the physics (boundary conditions,
turbulence model, properties, normalisation). A defect one would bet on goes back to the agent
once, then the verdict is shown beside the answer. For OpenFOAM studies. What
they catch is measured: [`benchmarks/result_review`](benchmarks/result_review/README.md).

Stated exactly, because summaries get it wrong in both directions: in the default mode the
harness does **not** order the agent to run a mesh study (design.md, section 1). `verify` is
run by the person or by CI, and it is what refuses an answer without one. `--mode structured`
holds each stage for approval. A mesh from the `cad` tool is accepted by code, not by the
model that made it.

## Working on this repository

[`docs/guide.md`](docs/guide.md) is the long form of the README. [`CONTRIBUTING.md`](CONTRIBUTING.md) has the setup and the tests a change is likely to meet.
Adding a validation case: copy `benchmarks/validation/cases/driver-seegmiller-step/`, follow
`BRIEF.md`, then run `python benchmarks/validation/summarise.py`. Never type a result into a
document: the tests compare every document with the data.

## Using it

`pip install openreynolds`, then `openreynolds doctor`. Over MCP: `openreynolds mcp`. From
Python: `openreynolds.sdk`. The documentation is at
[tryreynolds.com/docs](https://tryreynolds.com/docs).
