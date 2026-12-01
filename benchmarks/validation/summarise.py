#!/usr/bin/env python3
"""Write every document that reports the validation results, from the results.

    python benchmarks/validation/summarise.py

README.md here (one row per case), the block between the `validation` markers in the
repository's README.md and AGENTS.md, and overview.png. `tests/test_validation_suite.py`
fails when any of the text is not what this writes, so a number in a document is a number
in a `result.json`.
"""
import json
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MARK = re.compile(r"(<!-- validation:begin.*?-->\n).*?(<!-- validation:end -->)", re.S)

INTRO = """# Validation against published experiments

Each directory under `cases/` replicates one published experiment: the geometry and
conditions it describes, meshed and solved in the workspace image (OpenFOAM v2512), and
compared with the numbers that were measured. The charts are at
[tryreynolds.com/validation](https://tryreynolds.com/validation).

![A sample of the comparisons: measured points and our curves.](overview.png)

```bash
python benchmarks/validation/run.py driver-seegmiller-step --local        # solve in Docker, then grade
python benchmarks/validation/run.py driver-seegmiller-step --grade-only   # regrade the committed data
python -m pytest tests/test_validation_suite.py                           # regrade all of them
```

[BRIEF.md](BRIEF.md) is the rule a case is held to: the reference comes from a source that
was opened, the setup is fixed before the comparison is seen, the finest grid is what is
graded, and the difference is reported as it came out. **Every case that compares is listed
below, whatever its error.** The site shows the ones whose headline is within 15%; this list
is the whole set.

A profile's difference is the root-mean-square gap between our curve and the measured
points, as a percentage of the scale its `result.json` names.

The measured data in each `reference/` is its authors', not ours, and is not covered by this
repository's licence: `case.json` names the paper and the collection it was read from, and
that collection's terms apply (the ERCOFTAC Classic Collection, for one, is CC BY-NC-SA 4.0).
"""


def load() -> list[dict]:
    return [json.loads(f.read_text(encoding="utf-8")) for f in sorted((HERE / "cases").glob("*/result.json"))]


def headline(r: dict) -> dict:
    return next(m for m in r["metrics"] if m.get("headline"))


def off_by(r: dict) -> float:
    h = headline(r)
    return h["rms_pct"] if h.get("kind") == "profile" else abs(h["error_pct"])


def row(r: dict) -> str:
    c, h = r["case"], headline(r)
    diff = "%.1f%% rms" % h["rms_pct"] if h.get("kind") == "profile" else "%+.1f%%" % h["error_pct"]
    return "| [%s](cases/%s/) | %s (%d) | %s | %s | %s, %s |" % (
        c["title"], c["slug"], c["paper"]["authors"].split(",")[0], c["paper"]["year"],
        h["name"].replace("|", "/"), diff, c["solver"], c["model"])


def families(results: list[dict]) -> str:
    out = ["| Physics | Experiments | Median difference | Within 10% | Within 15% |", "|---|---|---|---|---|"]

    def line(name, group):
        off = [off_by(r) for r in group]
        return "| %s | %d | %.1f%% | %d | %d |" % (
            name, len(group), statistics.median(off), sum(o <= 10 for o in off), sum(o <= 15 for o in off))

    for f in sorted({r["case"]["family"] for r in results}):
        out.append(line(f, [r for r in results if r["case"]["family"] == f]))
    out.append(line("**All**", results))
    return "\n".join(out)


def papers(results: list[dict]) -> int:
    return len({(r["case"]["paper"]["authors"], r["case"]["paper"]["year"], r["case"]["paper"]["title"]) for r in results})


def readme(results: list[dict]) -> str:
    out = [INTRO, "%d experiments from %d publications.\n" % (len(results), papers(results)), families(results)]
    for family in sorted({r["case"]["family"] for r in results}):
        out += ["\n## %s\n" % family, "| Case | Paper | Quantity | Difference | Solved with |", "|---|---|---|---|---|"]
        out += [row(r) for r in results if r["case"]["family"] == family]
    return "\n".join(out) + "\n"


def block(results: list[dict]) -> str:
    """What goes between the markers: counts every case, the misses included."""
    return ("%d published experiments from %d publications, replicated and compared with what was\n"
            "measured. The difference is each case's headline, every case counted:\n\n%s\n" % (
                len(results), papers(results), families(results)))


def documents(results: list[dict]) -> dict[Path, str]:
    docs = {HERE / "README.md": readme(results)}
    for name in ("README.md", "AGENTS.md"):
        p = ROOT / name
        text = p.read_text(encoding="utf-8")
        assert MARK.search(text), name + " has no validation markers"
        docs[p] = MARK.sub(lambda m: m[1] + block(results) + m[2], text)
    return docs


def overview(results: list[dict]) -> None:
    """The first chart of the closest cases, at most two from a family so the physics varies."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    picked, per = [], {}
    for r in sorted(results, key=off_by):
        f = r["case"]["family"]
        if per.get(f, 0) < 2 and r["panels"][0]["exp"] and r["panels"][0]["sim"]:
            per[f] = per.get(f, 0) + 1
            picked.append(r)
    picked = picked[:16]
    f, ax = plt.subplots(-(-len(picked) // 4), 4, figsize=(16, 3.3 * -(-len(picked) // 4)))
    for a in ax.flat[len(picked):]:
        a.axis("off")
    for a, r in zip(ax.flat, picked):
        p = r["panels"][0]
        for i, s in enumerate(p["sim"]):
            a.plot(s["x"], s["y"], lw=1.8, color=["#2d60b4", "#c9482a", "#7a4fb0", "#00909a"][i % 4])
        for i, e in enumerate(p["exp"]):
            a.plot(e["x"], e["y"], "os^Dv"[i % 5], ms=3.6, mfc="white", mec="black", mew=.8)
        if p.get("logx"):
            a.set_xscale("log")
        if p.get("logy"):
            a.set_yscale("log")
        c = r["case"]
        a.set_title("%s\n%s (%d)" % (c["title"], c["paper"]["authors"].split(",")[0], c["paper"]["year"]), fontsize=8.5)
        a.set_xlabel(p["x"], fontsize=8)
        a.set_ylabel(p["y"], fontsize=8)
        a.tick_params(labelsize=7)
        a.grid(alpha=.25)
    f.tight_layout()
    f.savefig(HERE / "overview.png", dpi=80, facecolor="white")


def main() -> None:
    results = load()
    for path, text in documents(results).items():
        path.write_text(text, encoding="utf-8", newline="\n")
    overview(results)
    print(len(results), "cases")


if __name__ == "__main__":
    main()
