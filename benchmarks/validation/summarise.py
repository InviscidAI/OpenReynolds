#!/usr/bin/env python3
"""Write README.md: one row per case, from each case's own result.json."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

INTRO = """# Validation against published experiments

Each directory under `cases/` replicates one published experiment: the geometry and
conditions it describes, meshed and solved in the workspace image (OpenFOAM v2512), and
compared with the numbers that were measured. The same comparisons, with their charts, are
at [tryreynolds.com/validation](https://tryreynolds.com/validation).

```bash
python benchmarks/validation/run.py driver-seegmiller-step --local        # solve in Docker, then grade
python benchmarks/validation/run.py driver-seegmiller-step --grade-only   # regrade the committed data
```

[BRIEF.md](BRIEF.md) is the rule a case is held to: the reference comes from a source that
was opened, the setup is fixed before the comparison is seen, the finest grid is what is
graded, and the difference is reported as it came out. `tests/test_validation_suite.py`
regrades every case from the committed data.

A profile's difference is the root-mean-square gap between our curve and the measured
points, as a percentage of the scale its `result.json` names.

The measured data in each `reference/` is its authors', not ours, and is not covered by this
repository's licence: `case.json` names the paper and the collection it was read from, and
that collection's terms apply (the ERCOFTAC Classic Collection, for one, is CC BY-NC-SA 4.0).

{n} cases, {e} of them against measured data.
"""


def row(r: dict) -> str:
    c = r["case"]
    h = next(m for m in r["metrics"] if m.get("headline"))
    diff = "%.1f%% rms" % h["rms_pct"] if h.get("kind") == "profile" else "%+.1f%%" % h["error_pct"]
    return "| [%s](cases/%s/) | %s (%d) | %s | %s | %s, %s |" % (
        c["title"], c["slug"], c["paper"]["authors"].split(",")[0], c["paper"]["year"],
        h["name"].replace("|", "/"), diff, c["solver"], c["model"])


def main() -> None:
    results = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((HERE / "cases").glob("*/result.json"))]
    out = [INTRO.format(n=len(results), e=sum(r["case"]["kind"] == "experiment" for r in results))]
    for family in sorted({r["case"]["family"] for r in results}):
        out += ["\n## %s\n" % family, "| Case | Paper | Quantity | Difference | Solved with |", "|---|---|---|---|---|"]
        out += [row(r) for r in results if r["case"]["family"] == family]
    (HERE / "README.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print(len(results), "cases")


if __name__ == "__main__":
    main()
