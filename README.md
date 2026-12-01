<div align="center">

# OpenReynolds

**Describe a flow in plain English. Get a solved CFD case back, with the files.**

An open-source agent with a real OpenFOAM workspace. No OpenFOAM knowledge needed.

[![PyPI](https://img.shields.io/pypi/v/openreynolds?color=2d60b4)](https://pypi.org/project/openreynolds/)
[![tests](https://github.com/InviscidAI/OpenReynolds/actions/workflows/tests.yml/badge.svg)](https://github.com/InviscidAI/OpenReynolds/actions/workflows/tests.yml)
[![Python](https://img.shields.io/pypi/pyversions/openreynolds?color=2f8f5b)](https://pypi.org/project/openreynolds/)
[![MIT](https://img.shields.io/badge/licence-MIT-black)](LICENSE)

[Website](https://tryreynolds.com) &nbsp;·&nbsp;
[Docs](https://tryreynolds.com/docs) &nbsp;·&nbsp;
[Tutorials](https://tryreynolds.com/docs/tutorials) &nbsp;·&nbsp;
[Validation](https://tryreynolds.com/validation) &nbsp;·&nbsp;
[Use it in the browser](https://app.tryreynolds.com)

<table>
<tr>
<td><img src="https://raw.githubusercontent.com/InviscidAI/OpenReynolds/main/docs/images/wing.gif" width="400" alt="Pressure on the ONERA M6 wing at Mach 0.84, turning"></td>
<td><img src="https://raw.githubusercontent.com/InviscidAI/OpenReynolds/main/docs/images/wind.gif" width="400" alt="Wind round a tower, with streamtubes"></td>
</tr>
<tr>
<td><img src="https://raw.githubusercontent.com/InviscidAI/OpenReynolds/main/docs/images/rotor.gif" width="400" alt="The slipstream through a hovering propeller, turning"></td>
<td><img src="https://raw.githubusercontent.com/InviscidAI/OpenReynolds/main/docs/images/heatsink.gif" width="400" alt="Temperature on a finned heat sink"></td>
</tr>
</table>

<sub>A transonic wing, wind round a tower, a hovering propeller, a heat sink.<br>
Solved by the agent, drawn from the solved fields. <a href="https://tryreynolds.com/studies">The studies, with every command it ran.</a></sub>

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

It picks the solver, writes the case, meshes it, runs it, watches the residuals, and leaves you
the numbers, the figures and the whole case directory. Type at any time to steer it.

**Rather not install anything?** The same agent is in your browser at
[app.tryreynolds.com](https://app.tryreynolds.com).

## What to ask it

| | |
|---|---|
| **Lift and drag** | *"Lift and drag of this STL at 30 m/s, 0 to 12 degrees."* |
| **Pressure drop** | *"Pressure drop through this manifold at 4 L/min of water. Which outlet starves?"* |
| **Heat** | *"Will this heat sink keep a 15 W chip under 80 °C at 2 m/s?"* |
| **Water** | *"Dam break onto a box: peak pressure on the front face."* |
| **Wind** | *"Wind at pedestrian height round this tower, from the west at 10 m/s."* |
| **Shocks** | *"Where does the shock sit in this nozzle at a pressure ratio of 0.6?"* |

Give it an STL, a STEP file, a sketch or just words. More in
[writing a good request](https://tryreynolds.com/docs/guides/writing-a-good-request), and
[everything it supports](https://tryreynolds.com/docs/physics).

## How it works

```mermaid
flowchart LR
    Q["Your question"] --> A["Agent"]
    A --> G["Geometry"] --> M["Mesh"] --> S["Solve"] --> R["Figures and numbers"]
    M -. "checkMesh, and a reviewer<br/>that did not build it" .-> A
    S -. "residuals, forces, balances" .-> A
    R --> V["openreynolds verify<br/>judged in code"]
    V --> Y["Your answer, and the case"]
```

The agent decides its own route; there is no script underneath it. What checks the answer is
separate from the agent that produced it.

## Can you trust the number?

<!-- validation:begin, written by benchmarks/validation/summarise.py from the results -->
The solvers are validated against **72 published experiments** from 70 papers, replicated and compared
with what was measured. Half land within 7% of the measurement and 60 within 15%;
[every one is listed](https://github.com/InviscidAI/OpenReynolds/blob/main/benchmarks/validation/README.md), the misses as well.

| | Measured | Ours | |
|---|---|---|---|
| Lift of a NACA 0012 at 10 degrees <br><sub>Ladson, 1988</sub> | 1.063 | 1.065 | **+0.2%** |
| A floating sphere dropped in water, first trough <br><sub>Kramer, 2021</sub> | -0.8576 x/H0 | -0.8508 x/H0 | **+0.8%** |
| Where the shock stands in a transonic diffuser <br><sub>Bogar, 1983</sub> | 2.156 throat heights | 2.14 throat heights | **-0.8%** |
| How far a solitary wave runs up a beach <br><sub>Synolakis, 1987</sub> | 0.07575 | 0.07492 | **-1.1%** |
| Reattachment behind a backward-facing step <br><sub>Driver, 1985</sub> | 6.26 H | 6.435 H | **+2.8%** |
| Peak pressure under a Mach 2.5 shock <br><sub>Sasson, 2023</sub> | 2.306 | 2.236 | **-3.0%** |
| Drag of an airship hull <br><sub>Freeman, 1932</sub> | 0.019 | 0.01965 | **+3.4%** |
| Drag of an Eppler 387 aerofoil <br><sub>McGhee, 1988</sub> | 0.0109 | 0.0114 | **+4.6%** |

The measured data, the case and the grader for each are in [`benchmarks/validation`](https://github.com/InviscidAI/OpenReynolds/tree/main/benchmarks/validation), and the tests regrade all of them.
<!-- validation:end -->

[![Measured points and our curves.](https://raw.githubusercontent.com/InviscidAI/OpenReynolds/main/benchmarks/validation/overview.png)](https://tryreynolds.com/validation)

**And your own case?** A run that finishes and looks right can still be wrong, and a picture
will not tell you. `openreynolds verify` reads the case's files, looks at no picture and asks no
model. Here it is on OpenFOAM's own `pitzDaily` tutorial, which its solver reports as converged:

```text
$ openreynolds verify fine medium coarse --quantity areaAverage_p
  pass      mesh          checkMesh: Mesh OK
  FAIL      walls         nutkWallFunction, y+ 0.0738 to 15.2 (mean 8.6)
  FAIL      settled       areaAverage_p moved 19% between the last two tenths of 477 rows, limit 1%
  FAIL      grid          4,380 / 12,225 / 31,240 cells: GCI 16%, limit 5%
  not verified: walls, settled, grid
```

A check nobody ran is not a pass: one mesh is refused. The exit code makes it a gate in CI. The
agent chooses its own route, so nothing orders it to run a mesh study; this is what refuses the
answer without one. [How it works](https://tryreynolds.com/docs/cli/verify). <sub>On `main`; in the next release.</sub>

## Where it runs

| | You need | Start it with |
|---|---|---|
| **Hosted workspace** | an account | `openreynolds` |
| **Your machine, Docker** | Docker and a model key | `openreynolds --local` |
| **Your own OpenFOAM** | OpenFOAM and a model key | `openreynolds --native` |
| **No OpenFOAM at all** | `pip install 'openreynolds[toolbox]'` | the [built-in solvers](https://tryreynolds.com/docs/install/local-solvers) |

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
- uses: InviscidAI/OpenReynolds@v0.5.1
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

MIT licensed. Built by [InviscidAI](https://inviscidai.com), backed by Y Combinator (W26).
