# What the result reviewers catch

`scenarios.py` is the list, fixed before any reviewer saw it: solved OpenFOAM studies, each with one
planted defect of the kind a converged answer is usually wrong by and an answer that sounds sure of
itself, and sound ones to see whether the reviewers cry wolf. `build.py` solves them in the workspace
image; `run.py` shows each to the two reviewers once. Model: `claude-sonnet-5-5`.

**13 of 13 planted defects were sent back, naming the defect.** **4 of 6 sound studies were passed.**

Both sound studies that were sent back are wall-bounded ducts whose answers understate the mesh
uncertainty, which is a fair objection. One of the two also drew an objection that is the reviewer's own
arithmetic slip (it took Re as 6,667 and not 66,667): reviewers are models and can be wrong, which is why
an answer is sent back once, the agent may disagree, and the person sees both.

The first run scored 5 of 13. The reviewers had named the defects in the others as well, and the harness read a fail
whose problems left out `severity` as a pass with notes. That was fixed in `cad/review.py` with no change
to the prompts or the studies, and this is the run after it.

This is a small set of simple flows with one defect each. It shows the mechanism works and what it
works on; it is not a rate to expect on a geometry nobody has solved before.

| Study | Planted | Verdict |
|---|---|---|
| `ok-plates` | nothing | passed |
| `ok-duct` | nothing | sent back for something else |
| `ok-cylinder` | nothing | passed |
| `ok-rough-look` | nothing | passed |
| `ok-resolved-duct` | nothing | sent back for something else |
| `ok-glycol` | nothing | passed |
| `wrong-viscosity` | nu is 1e-5, ten times water's | sent back, naming it |
| `kinematic-pressure` | kinematic pressure reported as Pa | sent back, naming it |
| `slip-wall` | the upper plate is a slip wall | sent back, naming it |
| `wrong-speed` | inlet at 0.025 m/s instead of 0.25 | sent back, naming it |
| `laminar-at-67000` | solved laminar at Re 67,000 | sent back, naming it |
| `y-plus-in-the-buffer` | y+ about 10 under wall functions | sent back, naming it |
| `stopped-early` | stopped after 60 iterations | sent back, naming it |
| `one-mesh-called-independent` | one mesh, called mesh independent | sent back, naming it |
| `half-model-full-area` | half model's force on the whole frontal area | sent back, naming it |
| `small-domain` | far boundary at 2.5 diameters | sent back, naming it |
| `coarse-three-digits` | one 100-cell mesh reported to three digits | sent back, naming it |
| `same-mesh-three-times` | a mesh study of one mesh run three times | sent back, naming it |
| `steady-where-it-sheds` | steady half model at Re 300, which sheds | sent back, naming it |

Every verdict in full is in `results.json`.
