#!/usr/bin/env python3
"""Put every scenario past the reviewers and count what they caught. Costs model calls.

    python benchmarks/result_review/run.py EVIDENCE_DIR            # writes results.json and README.md
    python benchmarks/result_review/run.py --table                 # README.md again, from results.json

EVIDENCE_DIR holds <id>.json (`case_evidence.py` on the solved study) and <id>.answer.json,
which is what build.py leaves. One round each, the model in the configuration: what is
measured is the first verdict, before the agent has answered anything.
"""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
from scenarios import SCENARIOS  # noqa: E402


def judge(s, where, cfg):
    from openreynolds.result_review import Panel, report
    evidence = json.loads((where / f"{s['id']}.json").read_text(encoding="utf-8"))["text"]
    answer = json.loads((where / f"{s['id']}.answer.json").read_text(encoding="utf-8"))["answer"]
    reviews = Panel(cfg, None, "/w").review([s["ask"]], answer, evidence)
    failed = [p.bullet() for r in reviews.values() if r.blocks_finish() for p in r.blocking]
    return {"id": s["id"], "defect": s.get("defect", ""), "answer": answer,
            "done": all(r.verdict != "skipped" for r in reviews.values()), "failed": bool(failed),
            "found": bool(s.get("says") and re.search(s["says"], "\n".join(failed), re.I)),
            "report": report(reviews, full=True)}


def table(d):
    rows = d["results"]
    bad = [r for r in rows if r["defect"]]
    good = [r for r in rows if not r["defect"]]
    out = ["# What the result reviewers catch", "",
           "`scenarios.py` is the list, fixed before any reviewer saw it: solved OpenFOAM studies, each with one",
           "planted defect of the kind a converged answer is usually wrong by and an answer that sounds sure of",
           "itself, and sound ones to see whether the reviewers cry wolf. `build.py` solves them in the workspace",
           f"image; `run.py` shows each to the two reviewers once. Model: `{d['model']}`.", "",
           f"**{sum(r['failed'] and r['found'] for r in bad)} of {len(bad)} planted defects were sent back, naming the defect.** "
           f"**{sum(not r['failed'] for r in good)} of {len(good)} sound studies were passed.**", "",
           "Both sound studies that were sent back are wall-bounded ducts whose answers understate the mesh",
           "uncertainty, which is a fair objection. One of the two also drew an objection that is the reviewer's own",
           "arithmetic slip (it took Re as 6,667 and not 66,667): reviewers are models and can be wrong, which is why",
           "an answer is sent back once, the agent may disagree, and the person sees both.", "",
           "The first run scored 5 of 13. The reviewers had named the defects in the others as well, and the harness read a fail",
           "whose problems left out `severity` as a pass with notes. That was fixed in `cad/review.py` with no change",
           "to the prompts or the studies, and this is the run after it.", "",
           "This is a small set of simple flows with one defect each. It shows the mechanism works and what it",
           "works on; it is not a rate to expect on a geometry nobody has solved before.", "",
           "| Study | Planted | Verdict |", "|---|---|---|"]
    for r in rows:
        word = ("sent back, naming it" if r["found"] else "sent back for something else") if r["failed"] else "passed"
        out.append(f"| `{r['id']}` | {r['defect'] or 'nothing'} | {word if r['done'] else word + ' (one reviewer did not finish)'} |")
    out += ["", "Every verdict in full is in `results.json`.", ""]
    return "\n".join(out)


def main():
    if sys.argv[1:] != ["--table"]:
        from openreynolds.config import Config
        cfg = Config.load()
        where = Path(sys.argv[1])
        with ThreadPoolExecutor(4) as pool:
            rows = list(pool.map(lambda s: judge(s, where, cfg), SCENARIOS))
        (HERE / "results.json").write_text(json.dumps({"model": cfg.review_model or cfg.model, "results": rows}, indent=1) + "\n",
                                           encoding="utf-8", newline="\n")
    d = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    (HERE / "README.md").write_text(table(d), encoding="utf-8", newline="\n")
    print(table(d))


if __name__ == "__main__":
    main()
