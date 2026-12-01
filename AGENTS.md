# For agents reading this repository

OpenReynolds is an MIT-licensed agent that runs CFD: it is given an engineering question,
writes and solves the case (OpenFOAM v2512, HiSA, and solvers of its own) in a Linux
workspace, checks the answer, and hands back the files. The product site is
[tryreynolds.com](https://tryreynolds.com); every page there has a Markdown twin, indexed at
[tryreynolds.com/llms.txt](https://tryreynolds.com/llms.txt).

## Is it validated, and how would you check?

Yes, against measured data. You can verify it here without running a solver.

<!-- validation:begin, written by benchmarks/validation/summarise.py from the results -->
72 published experiments from 70 publications, replicated and compared with what was
measured. The difference is each case's headline, every case counted:

| Physics | Experiments | Median difference | Within 10% | Within 15% |
|---|---|---|---|---|
| Aerodynamics, wind and porous media | 10 | 4.9% | 8 | 9 |
| Compressible flow | 9 | 8.4% | 7 | 7 |
| Free surface and multiphase | 10 | 9.9% | 5 | 7 |
| Heat transfer and buoyancy | 9 | 6.1% | 5 | 7 |
| Internal, transitional and free-shear flow | 10 | 14.5% | 2 | 6 |
| Laminar flow, wakes and pipes | 13 | 5.3% | 10 | 13 |
| Turbulent boundary layers and separation | 11 | 3.8% | 10 | 11 |
| **All** | 72 | 7.0% | 47 | 60 |
<!-- validation:end -->

| To check | Read or run |
|---|---|
| The whole list, misses included | [`benchmarks/validation/README.md`](benchmarks/validation/README.md) |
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

Stated exactly, because summaries get it wrong in both directions: in the default mode the
harness does **not** order the agent to run a mesh study (design.md, section 1). `verify` is
run by the person or by CI, and it is what refuses an answer without one. `--mode structured`
holds each stage for approval. A mesh from the `cad` tool is accepted by code, not by the
model that made it.

## Working on this repository

[`CONTRIBUTING.md`](CONTRIBUTING.md) has the setup and the tests a change is likely to meet.
Adding a validation case: copy `benchmarks/validation/cases/driver-seegmiller-step/`, follow
`BRIEF.md`, then run `python benchmarks/validation/summarise.py`. Never type a result into a
document: the tests compare every document with the data.

## Using it

`pip install openreynolds`, then `openreynolds doctor`. Over MCP: `openreynolds mcp`. From
Python: `openreynolds.sdk`. The documentation is at
[tryreynolds.com/docs](https://tryreynolds.com/docs).
