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


# What the front page names: one per kind of physics, a number a reader can picture. Which
# ones is a choice; what is printed beside them is read from the results, and the line above
# them counts every case.
FRONT = [
    ("ladson-naca0012", "Lift of a NACA 0012 at 10 degrees"),
    ("heave-decay-sphere", "A floating sphere dropped in water, first trough"),
    ("sajben-diffuser-strong", "Where the shock stands in a transonic diffuser"),
    ("solitary-runup-synolakis", "How far a solitary wave runs up a beach"),
    ("driver-seegmiller-step", "Reattachment behind a backward-facing step"),
    ("nasa-mach-2-5-impinging", "Peak pressure under a Mach 2.5 shock"),
    ("akron-hull", "Drag of an airship hull"),
    ("e387-langley", "Drag of an Eppler 387 aerofoil"),
]


def num(v: float) -> str:
    return "%.4g" % v


# What the front page names: one per kind of physics, a number a reader can picture. Which
# ones is a choice; what is printed beside them is read from the results, and the line above
# them counts every case.
FRONT = [
    ("ladson-naca0012", "Lift of a NACA 0012 at 10 degrees"),
    ("heave-decay-sphere", "A floating sphere dropped in water, first trough"),
    ("sajben-diffuser-strong", "Where the shock stands in a transonic diffuser"),
    ("solitary-runup-synolakis", "How far a solitary wave runs up a beach"),
    ("driver-seegmiller-step", "Reattachment behind a backward-facing step"),
    ("nasa-mach-2-5-impinging", "Peak pressure under a Mach 2.5 shock"),
    ("akron-hull", "Drag of an airship hull"),
    ("e387-langley", "Drag of an Eppler 387 aerofoil"),
]


def num(v: float) -> str:
    return "%.4g" % v


def block(results: list[dict]) -> str:
    """What goes between the markers. The counts are of every case, the misses included."""
    off = [off_by(r) for r in results]
    by = {r["case"]["slug"]: r for r in results}
    out = ["The solvers are validated against **%d published experiments** from %d papers, replicated and compared\n"
           "with what was measured. Half land within %.0f%% of the measurement and %d within 15%%;\n"
           "[every one is listed](https://github.com/InviscidAI/OpenReynolds/blob/main/benchmarks/validation/README.md), the misses as well.\n"
           % (len(results), papers(results), statistics.median(off), sum(o <= 15 for o in off)),
           "| | Measured | Ours | |", "|---|---|---|---|"]
    for slug, what in FRONT:
        r = by[slug]
        h, c = headline(r), r["case"]
        unit = (" " + h["unit"]) if h.get("unit") else ""
        out.append("| %s <br><sub>%s, %d</sub> | %s%s | %s%s | **%+.1f%%** |" % (
            what, c["paper"]["authors"].split(",")[0], c["paper"]["year"], num(h["ref"]), unit, num(h["ours"]), unit, h["error_pct"]))
    out.append("\nThe measured data, the case and the grader for each are in [`benchmarks/validation`]"
               "(https://github.com/InviscidAI/OpenReynolds/tree/main/benchmarks/validation), and the tests regrade all of them.\n")
    return "\n".join(out)


def documents(results: list[dict]) -> dict[Path, str]:
    docs = {HERE / "README.md": readme(results)}
    for name in ("README.md", "AGENTS.md"):
        p = ROOT / name
        text = p.read_text(encoding="utf-8")
        assert MARK.search(text), name + " has no validation markers"
        docs[p] = MARK.sub(lambda m: m[1] + block(results) + m[2], text)
    return docs


SAMPLE = ["ladson-naca0012", "rae2822-case-6", "heave-decay-sphere", "keulegan-beij-curved-pipe",
          "sajben-diffuser-strong", "nakayama-supercritical", "greenblatt-hump", "roshko-cylinder-strouhal",
          "gregory-oreilly-naca0012", "nasa-mach-2-5-impinging", "dam-break-marin", "nakayama-wake"]


SAMPLE = ["ladson-naca0012", "rae2822-case-6", "heave-decay-sphere", "keulegan-beij-curved-pipe",
          "sajben-diffuser-strong", "nakayama-supercritical", "greenblatt-hump", "roshko-cylinder-strouhal",
          "gregory-oreilly-naca0012", "nasa-mach-2-5-impinging", "dam-break-marin", "nakayama-wake"]


def overview(results: list[dict]) -> None:
    """A sample of the charts, for the README. All of them are at tryreynolds.com/validation."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    by = {r["case"]["slug"]: r for r in results}
    f, ax = plt.subplots(3, 4, figsize=(17, 10.2))
    f.patch.set_facecolor("#14151a")
    for a, slug in zip(ax.flat, SAMPLE):
        r = by[slug]
        p, c, h = r["panels"][0], r["case"], headline(r)
        a.set_facecolor("#14151a")
        for i, s in enumerate(p["sim"]):
            a.plot(s["x"], s["y"], lw=2.2, color=["#5b8fd6", "#d9654f", "#9a7ad0", "#2fa39a"][i % 4], zorder=2)
        for i, e in enumerate(p["exp"]):
            a.plot(e["x"], e["y"], "os^Dv"[i % 5], ms=4.6, mfc="#14151a", mec="#f2f1ee", mew=1.0, zorder=3)
        if p.get("logx"):
            a.set_xscale("log")
        if p.get("logy"):
            a.set_yscale("log")
        a.set_title(c["title"] if len(c["title"]) < 44 else c["title"][:42].rsplit(" ", 1)[0] + " ...", fontsize=11, color="#f2f1ee", loc="left", pad=20)
        diff = "%.1f%% rms" % h["rms_pct"] if h.get("kind") == "profile" else "%+.1f%%" % h["error_pct"]
        a.text(0, 1.03, "%s (%d)" % (c["paper"]["authors"].split(",")[0], c["paper"]["year"]), transform=a.transAxes, fontsize=9, color="#a2a3ab")
        a.text(1, 1.03, diff, transform=a.transAxes, fontsize=10, color="#7fd09a", ha="right", weight="bold")
        a.set_xlabel(p["x"], fontsize=9, color="#a2a3ab")
        a.set_ylabel(p["y"], fontsize=9, color="#a2a3ab")
        a.tick_params(labelsize=8, colors="#a2a3ab")
        a.grid(color="#2a2c34", lw=.7)
        for side in a.spines.values():
            side.set_visible(False)
    f.tight_layout(pad=1.6, h_pad=2.4)
    f.savefig(HERE / "overview.png", dpi=85, facecolor="#14151a")
    plt.close(f)


def main() -> None:
    results = load()
    for path, text in documents(results).items():
        path.write_text(text, encoding="utf-8", newline="\n")
    overview(results)
    print(len(results), "cases")


if __name__ == "__main__":
    main()
