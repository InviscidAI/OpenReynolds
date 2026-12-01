<div align="center">

# OpenReynolds

**Find out if a design works before you build it.**

Cool a PC, heat a house, size a radiator, fly a drone. Describe it in plain English; an open-source
agent runs a real simulation and hands back the answer with the files. No CFD knowledge needed.

[![PyPI](https://img.shields.io/pypi/v/openreynolds?color=2d60b4)](https://pypi.org/project/openreynolds/)
[![tests](https://github.com/InviscidAI/OpenReynolds/actions/workflows/tests.yml/badge.svg)](https://github.com/InviscidAI/OpenReynolds/actions/workflows/tests.yml)
[![Python](https://img.shields.io/pypi/pyversions/openreynolds?color=2f8f5b)](https://pypi.org/project/openreynolds/)
[![MIT](https://img.shields.io/badge/licence-MIT-black)](LICENSE)

**[tryreynolds.com](https://tryreynolds.com)** &nbsp;·&nbsp;
[Docs](https://tryreynolds.com/docs) &nbsp;·&nbsp;
[Studies](https://tryreynolds.com/studies) &nbsp;·&nbsp;
[Tutorials](https://tryreynolds.com/docs/tutorials) &nbsp;·&nbsp;
[Validation](https://tryreynolds.com/validation) &nbsp;·&nbsp;
[Isaac Sim](https://tryreynolds.com/docs/isaac-sim) &nbsp;·&nbsp;
[Pricing](https://tryreynolds.com/pricing) &nbsp;·&nbsp;
[Use it in the browser](https://app.tryreynolds.com)

<img src="https://raw.githubusercontent.com/InviscidAI/OpenReynolds/main/docs/images/pipeline.png" alt="One study, start to finish: the question, the geometry, the mesh, the solve, and the answer, 0.957 N of thrust.">

</div>

## Start in a minute

```bash
pip install openreynolds     # or: uvx openreynolds · pipx install openreynolds · npm i -g openreynolds
openreynolds login           # or use your own model key: openreynolds config
openreynolds                 # then type what you want
```

```text
> Drag on a cylinder at Re 100. Check the Strouhal number against the literature.
```

It [picks the solver](https://tryreynolds.com/docs/choosing-a-solver), writes the case,
[meshes it](https://tryreynolds.com/docs/geometry-and-meshing), runs it, watches the residuals, and leaves you
the numbers, the figures and the whole case directory. Type at any time to steer it.

**Rather not install anything?** The same agent is in your browser at
[app.tryreynolds.com](https://app.tryreynolds.com).

## What to ask it

| | |
|---|---|
| **[Your PC](https://tryreynolds.com/docs/guides/cool-a-pc)** | *"Two 120 mm fans in, one out. Does the GPU overheat, and is top or rear exhaust better?"* |
| **[Your home](https://tryreynolds.com/docs/guides/heat-a-home)** | *"A 1.5 kW radiator under the window in this 4 x 5 m room. Is the far corner warm?"* |
| **[Will it work?](https://tryreynolds.com/docs/guides/will-it-work)** | *"Can these two ducted fans lift 900 g? If not, what would?"* |
| **[Lift and drag](https://tryreynolds.com/docs/tutorials/external-aero-stl)** | *"Lift and drag of this STL at 30 m/s, 0 to 12 degrees."* |
| **[Pressure drop](https://tryreynolds.com/docs/tutorials/duct)** | *"Pressure drop through this manifold at 4 L/min of water. Which outlet starves?"* |
| **[Heat](https://tryreynolds.com/docs/guides/heat-transfer-setup)** | *"Will this heat sink keep a 15 W chip under 80 °C at 2 m/s?"* |
| **[Water](https://tryreynolds.com/docs/tutorials/free-surface)** | *"Dam break onto a box: peak pressure on the front face."* |
| **[Wind](https://tryreynolds.com/docs/guides/wind-comfort)** | *"Wind at pedestrian height round this tower, from the west at 10 m/s."* |
| **[Shocks](https://tryreynolds.com/docs/tutorials/compressible-nozzle)** | *"Where does the shock sit in this nozzle at a pressure ratio of 0.6?"* |

Give it an STL, a STEP file, a sketch or just words. More in
[writing a good request](https://tryreynolds.com/docs/guides/writing-a-good-request), and
[everything it supports](https://tryreynolds.com/docs/physics).

## What comes out

<div align="center">

<table>
<tr>
<td><img src="https://raw.githubusercontent.com/InviscidAI/OpenReynolds/main/docs/images/wing.gif" width="380" alt="Pressure on the ONERA M6 wing at Mach 0.84, turning"></td>
<td><img src="https://raw.githubusercontent.com/InviscidAI/OpenReynolds/main/docs/images/wind.gif" width="380" alt="Wind round a tower, with streamtubes"></td>
</tr>
<tr>
<td><img src="https://raw.githubusercontent.com/InviscidAI/OpenReynolds/main/docs/images/rotor.gif" width="380" alt="The slipstream through a hovering propeller, turning"></td>
<td><img src="https://raw.githubusercontent.com/InviscidAI/OpenReynolds/main/docs/images/heatsink.gif" width="380" alt="Temperature on a finned heat sink"></td>
</tr>
</table>

<sub><a href="https://tryreynolds.com/studies/onera-m6-transonic">A transonic wing</a>, <a href="https://tryreynolds.com/studies/pedestrian-wind-comfort">wind round a tower</a>, <a href="https://tryreynolds.com/studies/propeller-static-thrust">a hovering propeller</a>, <a href="https://tryreynolds.com/studies/finned-heat-sink">a heat sink</a>.<br>
Solved by the agent, drawn from the solved fields. <a href="https://tryreynolds.com/studies">The studies, with every command it ran.</a></sub>

</div>

## Can you trust the number?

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

[![Measured points and our curves.](https://raw.githubusercontent.com/InviscidAI/OpenReynolds/main/benchmarks/validation/overview.png)](https://tryreynolds.com/validation)

**And your own case?** A converged run can look right and be wrong, so the agent is not the one
who decides.

**1. `openreynolds --review` puts two independent reviewers on every solved answer.** Off by
default (two extra model calls a review). Fresh models that did not do the work and never see the
conversation: one checks the numerics (mesh independence, y+, convergence, domain), one the
physics (boundary conditions, turbulence model, properties, normalisation). They read the case
files, not the renders. A defect goes back to the agent to fix, the result is reviewed again, and
you get the verdict beside the answer.

> Given 13 solved studies with a planted mistake (wrong viscosity, a slip wall, laminar at
> Re 67,000, y+ in the buffer layer, one mesh called "mesh independent", ...), **they sent back
> all 13 and named the mistake each time**. They also sent back 2 of 6 sound ones, over mesh
> uncertainty. [Every verdict](benchmarks/result_review/README.md).

**2. [`openreynolds verify`](https://tryreynolds.com/docs/cli/verify) settles it in code**, with no model at all. Here it is on OpenFOAM's own `pitzDaily` tutorial, which its solver reports as converged:

```text
$ openreynolds verify fine medium coarse --quantity areaAverage_p
  pass      mesh          checkMesh: Mesh OK
  FAIL      walls         nutkWallFunction, y+ 0.0738 to 15.2 (mean 8.6)
  FAIL      settled       areaAverage_p moved 19% between the last two tenths of 477 rows, limit 1%
  FAIL      grid          4,380 / 12,225 / 31,240 cells: GCI 16%, limit 5%
  not verified: walls, settled, grid
```

A check nobody ran is not a pass: one mesh is refused, and the exit code makes it a gate in CI.
[How results are checked](https://tryreynolds.com/docs/guides/independent-review).

## Robots: the fluid inside Isaac Sim

<div align="center">
<table>
<tr>
<td><img src="https://raw.githubusercontent.com/InviscidAI/OpenReynolds/main/benchmarks/live/gallery/isaacsim-carry.gif" width="380" alt="A mug of water on a gripper, in Isaac Sim"></td>
<td><img src="https://raw.githubusercontent.com/InviscidAI/OpenReynolds/main/benchmarks/live/gallery/isaacsim-freesurface.gif" width="380" alt="A dam break, in Isaac Sim"></td>
</tr>
<tr>
<td><img src="https://raw.githubusercontent.com/InviscidAI/OpenReynolds/main/benchmarks/live/gallery/isaacsim-submarine.gif" width="380" alt="A submarine swimming, in Isaac Sim"></td>
<td><img src="https://raw.githubusercontent.com/InviscidAI/OpenReynolds/main/benchmarks/live/gallery/isaacsim-boat.gif" width="380" alt="A hull driven through water, in Isaac Sim"></td>
</tr>
</table>
</div>

A GPU fluid in NVIDIA Warp, in lockstep with Newton, that runs inside a live Isaac Sim process and
renders with RTX, so a drone feels its downwash and a cup on an arm spills. It comes with a
quadrotor task on Isaac Lab's interface for training with the fluid on.

```bash
pip install 'openreynolds[live]'
openreynolds live cases                          # what can be run
python -m openreynolds.live.isaac --steps 250    # the hover task
```

**[The Isaac Sim docs](https://tryreynolds.com/docs/isaac-sim)**: [install](https://tryreynolds.com/docs/isaac-sim/install) ·
[couple a robot](https://tryreynolds.com/docs/isaac-sim/coupling) ·
[train with Isaac Lab](https://tryreynolds.com/docs/isaac-sim/isaac-lab) ·
[what works today](https://tryreynolds.com/docs/isaac-sim/status)

## Where it runs

| | You need | Start it with |
|---|---|---|
| **[Hosted workspace](https://tryreynolds.com/docs/deploy/hosted)** | an account | `openreynolds` |
| **[Your machine, Docker](https://tryreynolds.com/docs/install/docker)** | Docker and a model key | `openreynolds --local` |
| **[Your own OpenFOAM](https://tryreynolds.com/docs/install/native-openfoam)** | OpenFOAM and a model key | `openreynolds --native` |
| **[No OpenFOAM at all](https://tryreynolds.com/docs/install/local-solvers)** | `pip install 'openreynolds[toolbox]'` | the [built-in solvers](https://tryreynolds.com/docs/install/local-solvers) |

Any model that can see: Reynolds' own, Anthropic, OpenAI, or a local one through Ollama.
[Providers](https://tryreynolds.com/docs/models/providers) ·
[Install guides](https://tryreynolds.com/docs/install) ·
[Deploying it](https://tryreynolds.com/docs/deploy)

## Use it from something else

<details open>
<summary><b>Claude Code, Cursor, or any MCP client</b></summary>

```bash
claude mcp add reynolds -- openreynolds mcp
```

[Setup for other clients](https://tryreynolds.com/docs/reference/mcp)
</details>

<details>
<summary><b>Python</b></summary>

```python
from openreynolds import sdk

study = sdk.start("Pressure drop through a mitred 90 degree bend, 100 mm square duct, air at 10 m/s")
```

[The SDK](https://tryreynolds.com/docs/sdk)
</details>

<details>
<summary><b>CI</b></summary>

```yaml
- uses: InviscidAI/OpenReynolds@v0.6.0
  with:
    task: Drag of hull.stl at 6 knots, SI units
    api-key: ${{ secrets.ANTHROPIC_API_KEY }}
```

[The GitHub Action](https://tryreynolds.com/docs/reference/github-action)
</details>

<details>
<summary><b>Every command</b></summary>

| Command | |
|---|---|
| `openreynolds` | start a study; `-p "..."` runs one and exits, `--study ID` resumes |
| `openreynolds login` · `openreynolds logout` · `openreynolds config` · `openreynolds doctor` | set up, and check the setup |
| `openreynolds verify` | judge a finished case, in code |
| `openreynolds studies` · `openreynolds dashboard` · `openreynolds label` · `openreynolds history` | find your studies |
| `openreynolds compare` · `openreynolds clone` · `openreynolds rerun` | work from an earlier one |
| `openreynolds view` · `openreynolds renders` · `openreynolds video` | look at the results |
| `openreynolds files` · `openreynolds pull` · `openreynolds push` · `openreynolds stop` | the workspace |
| `openreynolds mcp` · `openreynolds serve` · `openreynolds webhook` | from other programs |
| `openreynolds live cases` · `openreynolds live run` · `openreynolds live bench` · `openreynolds live crosscheck` | the GPU fluid for robots |
| `openreynolds site` · `openreynolds sharing` · `openreynolds capture` | site data; what is shared, and catching it up |

[Each one, with its options](https://tryreynolds.com/docs/cli)
</details>

## Read more

- **[Documentation](https://tryreynolds.com/docs)** and **[tutorials](https://tryreynolds.com/docs/tutorials)**
- **[The guide](docs/guide.md)**: the long form of this page, in the repository
- **[Design](docs/design.md)**: what the harness may and may not do, and why
- **[For agents](AGENTS.md)**: how to check this repository's claims
- **[Contributing](CONTRIBUTING.md)** · [Changelog](CHANGELOG.md) · [Security](SECURITY.md)

MIT licensed. Built by [InviscidAI](https://inviscidai.com), backed by Y Combinator (W26). **[tryreynolds.com](https://tryreynolds.com)**
