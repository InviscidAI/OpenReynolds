# OpenFOAM field notes

Distilled from a longer architecture document (`openfoam-agent-architecture.md`, in this
directory). These are observations, not a procedure — nothing here is a step you owe anyone.

---

## The cost asymmetry

Mistakes are cheap while you are authoring files and expensive once you have committed
compute to them.

| What you are about to do | What a mistake costs |
|---|---|
| Write a dictionary | seconds |
| `snappyHexMesh` build | 20 minutes to hours |
| Production solve | hours to days |
| Report a wrong number | the whole study |

Everything below is a consequence of that table. The cheapest checks — `foamDictionary`
parsing a file, `foamToC` telling you what this build actually compiled in, a one-iteration
solver probe on a trivial mesh, an arithmetic cell-count estimate — cost less than a minute
and sit directly upstream of the expensive things.

## What a transient run's wall clock is actually made of

Three numbers set it, and they are not equally large. Measured on a 2D laminar cylinder
at Re=100, one cell in z, `pimpleFoam`:

**Cores.** A solver started plainly occupies one, however many the container has.
`decomposePar` then `mpirun -np N solver -parallel` occupies N. What the extra ranks
return tracks cells *per rank*, not rank count: at 33.6k cells, 4 ranks ran 2.9x, 8 ranks
3.6x, 16 ranks 4.6x; at 5.8k cells, 8 ranks returned nothing 4 had not already. Below
roughly two thousand cells a rank the halo costs more than the arithmetic saved.

**`endTime`.** This is the one that dwarfs the others, and on a bluff body it is mostly
spent waiting for symmetry to break. From an unperturbed symmetric initial field the
instability grows out of round-off: |Cl| was 1.3e-4 at t=35 and only 0.25 by t=90 — some
fifteen shedding periods bought nothing but exponential growth from noise. The same case
started with a small transverse component in the internal field, `internalField uniform
(1 0.05 0)`, reached saturated amplitude by t≈55. Identical physics and Strouhal number
(0.169 measured against 0.164 published); less than half the solver time. An `endTime` of
200-plus is usually the cost of an unperturbed start rather than a requirement of the flow.

**Write frequency.** `writeInterval 0.1` against `endTime 250` is 2,500 write times. On a
40k-cell case that is several gigabytes and thousands of directories, which is also what
the mirror and the file tree have to walk. Frames for an animation can be subsampled from
sparse writes; they rarely need every one.

One thing that looks like a fourth lever and is not: raising `maxCo`. At `nOuterCorrectors
1` the solver is in PISO mode and `maxCo 5` diverged outright (Cl to 1e42). Adding outer
correctors bought stability at `maxCo 2` and was still *slower* to the same solver time
than plain PISO under Co<1, because each step then costs three. The timestep is not where
this class of case is won.

## Verifying against the installation rather than from memory

There is no complete static grammar for OpenFOAM dictionaries. It is distributed across the
C++ classes that consume each dict, differs by fork and version, and grows with every
compiled library. The grammar does exist in one authoritative place: the binaries in front
of you.

- `foamDictionary -expand <file>` resolves includes and variables. Good for reading; do not
  write the expanded form back, since it flattens exactly what you wanted to keep.
- `foamToC -functionObjects` / `foamToC -table <name>` enumerate the selection tables a
  build has — schemes, boundary-condition types, turbulence models, function objects —
  and the answer is specific to that build *and* to the `libs` entries in the case.
  **It is not installed in the hosted image**, so there the tutorials and the solver's own
  rejection messages are what is left.
- A deliberately invalid token in a selection slot produces a fatal error listing the valid
  options. It works everywhere, but it is fatal by construction (one enumeration per run)
  and serially dependent (the error only reaches the slot you care about if everything
  constructed before it is already valid). One `foamToC` pass beats a chain of these.
- Cloning `system/ constant/ 0/` onto a trivial blockMesh whose patch names match, then
  running the solver for one iteration, catches missing keys, invalid enums, dimension
  mismatches and failed model construction in seconds. It does not work on cases that need
  zones created by snappy, cyclicAMI pairing, `setFields`, or nonuniform internal fields
  sized to the real mesh — on those it is silent rather than wrong.
- After the mesh exists, one iteration on the *real* mesh has no false-alarm case at all,
  and it still runs before the expensive solve.

## Before a snappy build

Each of these takes seconds against the STL and dictionaries alone, and each catches
something you would otherwise discover an hour later:

- **Look at the surface** — `geometry_view.py` in this directory draws every STL from four
  fixed views with the facet edges and the bounding-box ticks on, and prints open edges,
  non-manifold edges, connected bodies, extents and face-area range. Wrong units, a stray
  solid, a hole, and geometry that does not sit where you thought it did are all obvious
  in the picture and invisible in a directory listing.
- **`locationInMesh`** — is the point actually inside the fluid region, not inside a wall,
  and not so close to a surface that it lands in a cell that gets removed? This is the
  classic cause of an empty or inverted mesh.
- **Region names** — every name in `refinementSurfaces`, `refinementRegions`, `layers` and
  `geometry` should resolve to a real solid or patch name in the STL. Snappy silently
  ignores entries it cannot resolve, and you get an unrefined surface with no error.
- **Cell count** — `cells_estimate.py` in this directory. A level that implies hundreds of
  millions of cells, or a mesh too coarse to resolve the region you care about, is visible
  before the build rather than after it.
- **Layer feasibility** — total layer thickness (first layer × expansion^n) against the
  local cell size after refinement. An incompatible spec produces collapse, not an error.
- **`snappyHexMesh -dry-run`** where the build offers it.

Predicted-versus-realized cell count is itself a signal afterwards: a large divergence
usually means a leak.

`preflight.py` in this directory runs the first, third and fourth of those as checks
alongside eight more, and answers each with what it measured, what that means and a
repair rather than with a log; `first_look.py` puts the geometry, the whole mesh, a
close-up on whatever was refined, the named patches and the counts on one contact sheet,
which is one `read_file` rather than five.

## Which mesher puts layers on a wall, and what each one costs

snappyHexMesh's layer stage is a loop: it shrinks the mesh back from the wall, inserts
prisms into the void, and then deletes them wherever a quality metric fails, `nLayerIter`
times over. On the Wigley hull on 2026-08-31 that loop reached **88.6% coverage on its
first growth iteration and eroded to 66.7% by its fiftieth** — and then printed 66.7% and
exited 0. cfMesh's `cartesianMesh` extrudes a boundary-layer sheet over the patch and
optimises quality *afterwards*, so nothing in it can un-extrude a face; on the same hull
it covered 100.0%. Both numbers are the same measurement, `layer_report.py` in this
directory, which is the only reason they can sit in one table: snappy reports its own
layer table, cfMesh reports nothing comparable, and the hybrid route reports nothing at
all. Where snappy does report a number the measurement agreed with it, 65.2% against
66.7%, which is what licenses believing the 100.0%.

Four rounds of that replication read the missing layers as a dictionary problem and spent
their budget on layer parameters. They are not a dictionary problem, and the measurements
say so in both directions: ESI's own `airfoilWithLayers` settings copied wholesale give
**0%** on this hull rather than fixing it — its *thickness spec* is the poison
(`relativeSizes true`, `minThickness 0.1`), because on this background a thickness
expressed as a fraction of the local cell is larger than the cell it has to fit in — while
the *termination controls* everyone expects to be the answer (`featureAngle 180`,
`maxFaceThicknessRatio 1000`, `nGrow -1`, `slipFeatureAngle 10`) are worth **+1.6 points**,
66.7% → 68.3%. They are worth adopting and they are not the missing ingredient.

Which to reach for is a real choice with a real cost either way:

- **snappyHexMesh** is the only one of the two that takes an absolute first-layer
  thickness, so it is the only one where a **y⁺ target** can be *asked for*. Its coverage
  then has to be measured rather than read off its own report.
- **cfMesh `cartesianMesh`** covers the wall, and has **no y⁺ control at all**: the stack
  is sized from the local cell, first cell = `edge / (1 + r + … + r^(n-1))`, and
  `maxFirstLayerThickness` is a cap on that rather than a target. The 1.21 mm first cell
  measured on the Wigley hull is a consequence of the cell size. Its octree is isotropic,
  so a fine wall is fine everywhere, and the domain box is *geometry* — a closed
  multi-solid surface, no `locationInMesh`, no `blockMesh`.
- **The hybrid** — snappy's geometry with cfMesh's `generateBoundaryLayers` — reached
  86.9% at a 10.68 mm first cell, took 21 minutes on a 246k-cell mesh, and left a mesh
  that had to be repaired before anything would open it.

cfMesh is **already on the image**, prebuilt in the `openfoam2512` package: no build, no
volume, no exports. It was there for all four rounds. `cfmesh.py` in this directory is the
route — `where` says whether it is still true of the image you are on, `box` writes the
body and its domain box as one closed STL, `case` writes the `meshDict`, `prepare` makes
an existing snappy mesh readable, and `check` reads back what the mesh actually got.

Two things about that `meshDict` cost a round each and are worth carrying separately,
because neither announces itself:

- **The keys and the `surfaceFile` decide each other.** `surfaceFeatureEdges` splits
  each solid at the feature angle and renames the pieces `<solid>_<index>`, so against
  the `.ftr` it writes, every key has to be the regex `"hull_.*"` — a literal matches
  nothing, warns *once* on the mesh side and **nothing at all** on the surface side
  (that warning is compiled out), then meshes with no refinement and no layers at exit
  0. Against a **raw** `.stl` or `.fms` the opposite holds: no rename has happened, the
  solid names arrive verbatim, the literal is the right key, and `"hull_.*"` is the one
  that misses. Most of cfMesh's own tutorials are the second kind. Read `surfaceFile`
  before judging a key; `cfmesh.py check` does.
- **`renameBoundary` merges everything it was not told about.** Because `defaultName` is
  present, cfMesh folds every unnamed solid into *one* patch — added only where a solid
  is in fact left unnamed, so naming all of them leaves no `farField` at all — and a
  dictionary that names only the hull produces a **two-patch mesh**: `hull` and a `farField`
  carrying all six domain-box faces, pointing six ways. There is then no inlet and no
  outlet to attach a directional boundary condition to, and `case_gen.py`, which infers
  the inlet from a patch's own normal aimed at the domain centre, cannot recover them.
  Name the faces the case needs (`--patch xMin:patch`, `--symmetry yMin`) at the moment
  the dictionary is written. A mesh that cannot be given an inlet and an outlet is not
  the basis of the grid-convergence study the rest of this section is arguing for.

The reason any of this matters beyond one hull: the erosion is **silent and monotonic**,
so a study reads snappy's own number, calls it a mesh-quality problem and re-tunes. An
earlier grid study had to be thrown away because coverage varied 75/88/91% across its
members while Cv/Cf drifted 1.009 → 1.159 — it had measured mesh-dependent wall treatment
and called it discretisation error. **Until layer coverage is reproducible across a grid
family there is no defensible grid-convergence study on any body with a thin trailing edge
or a sharp bilge**, which is most of marine and most of external aero. Measure coverage on
every member of a ladder before extrapolating anything from it.

## Before a solve

The mesh being built is not the same question as the case being runnable, and the
second one has its own short list, all of it answerable in seconds against files that
already exist: does every patch in the mesh have an entry in every field, does a 2D
case have its `empty` patch declared in both places, does the viscosity match the
Reynolds number somebody has in mind, is the timestep going to put the Courant number
somewhere sensible, and is there disk for the write cadence. `preflight.py` asks all of
those and reports `ok`/`warn`/`fail`/`skipped` per check with a suggested repair -- the
repair being a suggestion, since it does not know what the study is for. A one-iteration
solver probe on a copy of the case is in there too, which is the cheapest way to find
out that the solver will start at all.

## Failure signatures

**Geometry** — not watertight; units or scale wrong; inverted normals; self-intersections;
multi-solid or region-name mismatch.

**Mesh** — high non-orthogonality; high skewness; negative volumes; layer collapse; a
snappy leak (realized cell count far outside the volume estimate); refinement not realized;
snap failure at sharp features; invalid `locationInMesh`; unresolved region reference.

**Case** — patch/field mismatch; parse error; solver and model incompatible; unstable
boundary-condition pairing; bad initialization.

**Run** — residual divergence; Courant explosion; bounding spam; timestep collapse;
residuals plateauing high; oscillating quantity of interest; growing continuity error;
crash or floating-point exception; wall time or disk exhausted.

Reading a long solver or mesher log by grepping it several times is slower than it
looks: each `grep` is a round trip to the instance, and one live session spent a
full minute on three passes over the same 1,700-line `log.snappy`.
`log_digest.py` in the toolbox turns a solver log into a residual plot, a
last-iteration table and the continuity/bounding summary in one call, and
`mesh_digest.py` does the same for `checkMesh`.

**Verify** — quantity of interest never plateaued; grid-convergence index too high or
non-monotone; mass imbalance; result outside its expected band; dimension mismatch;
definitional mismatch (right units, right plumbing, measuring a different quantity).

On layer collapse specifically: widespread collapse usually responds to fewer layers or a
gentler expansion ratio; collapse localized at features responds to lower `minThickness` and
a higher `featureAngle`; curvature-driven collapse responds to one more level of local
surface refinement. Partial coverage away from the region you care about is often simply
acceptable — worth saying so out loud rather than chasing it.

## When `mpirun` will not start

The signature is PMIx, not MPI:

```
[modal:35552] PMIX ERROR: ... The PMIx server's listener thread failed to start
```

and, if you go looking, `/sys/class/net` is missing and `ip addr` shows nothing.
It reads like a broken MPI install. It is not. The instance runs with egress
restricted to loopback, and PMIx's default `ds12` component wants to enumerate
network interfaces before it will open its rendezvous socket. With nothing to
enumerate it gives up, `mpirun` dies, and a parallel decomposition that was going
to use every core runs on one.

`PMIX_MCA_gds=hash` selects the component that needs no interfaces and works under
the same policy. Instances now start with it set, along with
`OMPI_ALLOW_RUN_AS_ROOT` and `OMPI_ALLOW_RUN_AS_ROOT_CONFIRM` (the container is
root, and OpenMPI refuses root without both). So `mpirun -np 4 …` should simply
work; if it does not, that env var is the first thing to check and
`export PMIX_MCA_gds=hash` the first thing to try.

This cost two studies an afternoon between them on 2026-08-27. One spent five
minutes probing `ompi_info`, `/sys`, and interface indices, concluded "MPI is
unusable in this container", and ran an eight-core instance serially for an hour.
The other found the hint in OpenMPI's own error text — it suggests `gds=hash` if
you read far enough down — and had four ranks a minute later. The difference was
entirely in how far down the error each of them read.

A related habit worth having: an OpenFOAM or OpenMPI error that suggests a setting
is usually suggesting the right one. The tail of the message is where the remedy
lives, and `tail -30` of a log often skips it.

## Traps that produce a confident wrong number

**Kinematic versus dynamic pressure.** In incompressible OpenFOAM, `p` has dimensions m²/s²
— it is pressure divided by density. For air the difference between that and a pressure in
pascals is a factor of 1.204, which hides inside any tolerance band wide enough to be
useful. For water it is 998 and any band catches it. A tolerance band is not the mechanism
that saves you here; checking dimensions is. The field header states the dimensions, so
there is no need to assume them. A compressible case is the other side of the same coin —
its `p` really is in pascals, `[1 -1 -2 0 0 0 0]`, and the same factor of ρ is waiting in
the opposite direction; "Dressing a mesh for a compressible run" below has the rest of it.

**Definitional mismatch.** Two instruments can have identical dimensions, agree with each
other to a fraction of a percent, and measure a different physical quantity than the
reference they are being compared against. A published elbow loss coefficient is defined on
*total* pressure loss; differencing area-averaged *static* pressure across the elbow gives a
different number, and after a sharp bend the outlet velocity profile is still recovering at
20 diameters, so the kinetic-energy correction differs between the two stations. Worth
saying, for any number reported, what quantity it is, on what surfaces, and with what
convention.

**Millimetres versus metres.** CAD exports in millimetres constantly. A bounding box three
orders of magnitude off the expected characteristic length is the tell.

**A steady solver on genuinely unsteady flow.** This is the dangerous one, because the
obvious detector misses it. The visible version is a solver struggling in public: residuals
plateau high and the quantity of interest oscillates. The dangerous version is the opposite
— first-order upwinding, heavy under-relaxation and steady SIMPLE together damp the physical
instability, residuals fall several orders, the quantity sits perfectly flat, and the answer
is a well-converged wrong number with no oscillation and no elevated residuals at all.

Two probes work where passive detection does not. First, start a URANS run from the
converged steady field *plus a small deliberate perturbation* in the expected separation
region, and fit a growth rate to the envelope rather than thresholding amplitude: a
perturbation that decays is real evidence of stability, and a perturbation that grows is a
positive detection while the amplitude is still invisible. Started from an unperturbed
steady field, a bluff body typically needs tens of shedding cycles before amplitude shows,
so a short window returns a false negative with a certificate attached. Second, vary the
numerics along an axis that actually has headroom — if the baseline is already second-order,
"rerun on second-order schemes" varies nothing and reports a reassuring zero. If relaxing
under-relaxation makes a marginally stable steady solve diverge, that is not a numerics
failure to be patched; it is among the strongest evidence available that the steady
formulation was holding an unsteady flow together by numerical damping.

**A boundary that does work on the fluid.** Mass conservation does not catch this one:
flux balances exactly while the domain quietly receives more power than anything in it
could deliver. Two common choices do it.

A `fixedValue` velocity patch with `zeroGradient` pressure is a pump with no stall curve —
it delivers its flow rate at whatever back pressure the interior develops, so once the
static pressure at the patch falls below `-0.5|U_patch|²` the sign of its head flips and
the boundary does unbounded work. Observed: a 3 m/s fixed-velocity fan extracting from a
2D room held full flow against −53.6 Pa, roughly twice a domestic fan's shutoff, and drove
the room to 21 m/s mean and 36 m/s peak. Replacing it with `fanPressure` and a
pressure–flow curve cut the peak to 1.1 m/s. Anything driven by a real device wants that
device's characteristic, not a velocity.

A `fixedValue` static pressure on an opening that has *inflow* through it is the same
failure wearing different clothes: it pins static pressure while the incoming air arrives
carrying kinetic energy, so the total head there is `+0.5|U|²` instead of zero, and all of
it is free. Measured on a room with a 1 m² opening, that boundary supplied 91 of the 103
units of mechanical power the room received — about 124 W of air power where the fan
delivers 5 to 15. `totalPressure` with `p0 = 0` sets `p = p0 − 0.5|U|²` on inflow and pins
total head to zero, which is what an opening to still air actually does.

The detector is one sum per patch:

```
Σ_faces (p + 0.5|U|²)(U·n) dA        p kinematic, n outward
```

A patch with a negative total is giving energy to the fluid, and the sum over all patches
is the power being fed in. Compare it against what the physical device could plausibly
deliver. **The asymmetry is the tell**: an opening that is an outlet in one run of a
matched pair and an inlet in the other misbehaves in only one of them, so a supply/exhaust
pair disagreeing far more than the geometry suggests is worth budgeting before it is worth
explaining.

**A steady solve can relax into a state transient integration never reaches.** Distinct
from the trap above, and it survives converged residuals. The same 2D room gave a
domain-mean speed of 0.484 m/s under steady SIMPLE against 0.236 m/s transient — a factor
of two — while the *other* direction of the same matched pair agreed between solvers to
0.5%. Where the answer being reported is a transient one, verify it transiently, and
prefer a cold start from rest, which inherits nothing from either solver and so cannot be
sitting in a basin one of them found and the other does not visit.

## When the picture and the answer say different numbers

Three studies have now shipped a deliverable that contradicted itself, and all three
failed the same way: the claim and the artefact that was supposed to support it were
produced by different code, and nothing ever put the two numbers side by side.

**The backward-facing step.** The reattachment length was computed twice, by two
scripts written in the same session. One walked the wall shear, found sign changes at
0.21, 6.32, 7.86 and 9.97, and read x_r/h = 6.32 -- the right crossing; 0.21 is the
corner eddy and 6.32 closes the primary bubble. The other, the one that drew the
delivered figure, took the next crossing up and read 7.5667, 16% away. The written
answer quoted 6.4, pointed the reader at the figure, and the figure was annotated
"reattachment x/h=7.57" with a green line drawn there. Nothing reconciled the three
numbers. A reader who trusts the picture — which is what a picture is for — came away
with the wrong one, and both numbers had been printed minutes apart in the same
session's tool output.

There is a second thing in that study worth knowing, found later: it reported 6.32 as
4% above Gartling's 6.1, and that comparison did not exist. **Gartling's 6.1 is in
units of the downstream channel height**, which on an expansion ratio of 2 is 12.2
step heights, and both of the study's numbers are in step heights. The same mistake
set the case up at Re 1600 on the channel height where the benchmark's 800 is on that
same length, because it took Gartling's unit length to be the step height throughout.
One wrong unit length, two factors of two, and a printed agreement that was neither.

A reattachment length, a Reynolds number and a drag coefficient all carry a length
whose choice is somebody else's convention, and the cheap habit is to write down which
length is in each of them before comparing with anything. Here the two conventions are
unusually easy to confuse, because the step height and the *inlet* channel height are
the same 0.5 and only the *downstream* channel height differs, so "Re on the channel
height" and "Re on the step height" differ by exactly the factor nobody notices.
`benchmarks/README.md` has this case written out, with the page of Gartling (1990) that
settles the normalisation: his p. 954 defines `Re = u_avg H / nu` on the downstream
channel height, and his p. 957 puts the reattachment at "approximately 12 step heights".

**The ONERA M6 round-1 notes** said the upper-surface contour "shows the classic
lambda-shock herringbone pattern clearly". It does not. The structure in that image is
a trailing-edge numerical artefact, on the wrong part of the chord and running the
wrong way, and only a person looking at the picture caught it. That is the expensive
version: it turns a clean negative result into a false positive.

**The Tesla-valve geometry** passed its island count and violated every geometric
clause it had been given — the branch was 60° where shallow was asked for, the return
ran with the flow instead of against it, the outer radius was 4 mm instead of 6.
It passed because the report measured none of those three properties, so there was
nothing for a reviewer to disagree with.

What follows from that, concretely:

- **A figure should carry the number it was drawn from.** `claims.py` stamps it into
  the PNG as a `tEXt` chunk, where it survives everything that moves the file's bytes
  around -- fetching it to a laptop, renaming it, mailing it, embedding it in
  `gallery.html`, whose images are the file's own bytes in base64. It does not survive
  anything that *redraws* the picture, and the contact sheet redraws every panel, so
  the sheet carries pixels and no claim. `claims.py check` then puts every claim next
  to every other claim of the same quantity and next to what the written answer says.
  A contradiction inside one deliverable is arithmetic, not judgement, and it is cheap
  to find.
- **Two numbers only compare if they are in the same units, and a unit nobody measured
  is worse than no unit at all.** The first version of `reattach.py` stamped "m" onto
  a number it had no way to know the unit of; `claims.py` will not compare across a
  unit mismatch, so that one invented word silently switched off the very comparison
  both files existed for, and the report printed its all-clear over the F-36 pair. A
  pair that cannot be compared is now printed as not compared. Neither tool guesses a
  conversion, and neither is allowed to be quiet about declining.
- **A report of a shape is worth what it measured.** If the brief says shallow, the
  report says what angle. If it says 6 mm, the report says what radius came out.
  A property nobody measured cannot be disagreed with, and an unmeasured property is
  where a wrong answer sits comfortably.
- **A picture is a claim.** Saying an image shows something is an assertion about the
  image, and it can be wrong on its own — read the picture again against what would
  have to be true for the claim to hold (where on the chord, running which way) before
  writing the sentence.

## Wall shear, reattachment, and the sign you do not have to know

Reattachment and separation are read off the sign changes of the streamwise wall shear
along the wall. The crossings are the easy part; what to do with four of them is not,
and it is where the step study lost its number:

- The **first** sign change on a backward-facing step is the corner eddy — the small
  counter-rotating structure in the step corner, which gives the floor back to the
  recirculation at around 0.2 h. It is a separation, not the reattachment.
- The **last** is the downstream end of a secondary bubble, if the wall carries one.
- The **primary reattachment** is the downstream end of the longest reversed-flow run.
  That is a rule, not a law: where the downstream separation is the longer one -- a
  diffuser, a stalled aerofoil with a long trailing bubble -- it names that instead,
  so a wall carrying more than one bubble is a wall where the rule has to be stated.
- A bubble still reversed at the last face on the patch has not reattached anywhere the
  mesh can see, and there is no number to report: the domain is too short for the
  question.

Which sign of tau means attached flow is a convention, not physics. OpenFOAM's
`wallShearStress` function object and a hand-computed `nu dU/dy` do not agree about it,
which is why wrong-signed wall plots keep turning up. You do not have to know it: along
one wall tau tracks the near-wall velocity up to a single constant sign, so the sign
relation is measurable off `U` — and which way downstream is comes from the mean
velocity over the *whole* domain, not off the wall, because a wall truncated before its
flow reattaches is mostly bubble and anything that asks the wall gets it backwards.
`reattach.py` does all of that, prints the two naive answers beside the primary one,
reports the local face spacing as the resolution of the number, and rounds the answer
to what the wall can actually see. 7.5667 asserts a ten-thousandth of a step height on
a wall that could not place it better than a face.

## Reading a mesh's quality

Warn-tier metrics couple to numerics rather than being pass/fail: high non-orthogonality
wants non-orthogonal correctors and limited gradients; high skewness wants limited
divergence schemes. Accepting a warn-tier mesh and *not* adjusting the schemes is the
combination that bites.

The numbers summarize; a picture localizes. `render.py --scene mesh` draws fixed-camera
cuts through the built mesh, and `read_file` on the PNG hands the picture back to look
at — refinement bands that did not reach the surface, layers that collapsed on one
patch, a snap that shredded a sharp feature, all show up in a cut and vanish into a
max/average in `checkMesh`. The same holds for geometry before the build
(`geometry_view.py`) and for fields after the solve. Renders left in the workspace are
mirrored to the user's machine within moments, so the picture that convinced you is
also the picture they see.

y⁺ is not a 30–100 band to be tested over a histogram, **provided the wall treatment is a
blended one**. That qualifier is the whole of it, and it was missing here for a while:
`nutUSpaldingWallFunction` blends through the viscous sublayer, the buffer layer and the
log layer and really is y⁺-insensitive; `nutkWallFunction` is the plain high-Re
Launder–Spalding form and is valid to roughly y⁺ 300, above which skin friction comes from
an extrapolation nothing supports. A generated case writes Spalding on every model, so the
insensitivity holds — but a case that came from somewhere else may not, and the note used
to reassure exactly where the exposure was. Check `0/nut` before believing it.

With a blended treatment, every real geometry still has stagnation points and separation
lines where y⁺ → 0 no matter how good the mesh is. The useful question is what fraction of
the wetted area on the surfaces that matter sits in the wall treatment's valid range.

Grid convergence: Richardson extrapolation presumes monotone convergence, and real triplets
often do not deliver it. If the sign of the change reverses across three grids, the honest
output is the spread across the ladder as an interval, labelled oscillatory — not a
grid-convergence percentage that presumes the thing it is missing. It also presumes the
wall treatment is the same on every member, which snappy's layer erosion quietly breaks —
measure coverage on each grid before extrapolating across them, and see "Which mesher puts
layers on a wall" above.

## Per-class starting points

Solver names are ESI. These are places to start, not defaults to defend.

| Class | Solver | Turbulence | Domain | Note |
|---|---|---|---|---|
| internal duct, steady | `simpleFoam` | `kOmegaSST` | fit + development lengths, ~10D in / 20D out | usually well behaved |
| external aero, steady | `simpleFoam` | `kOmegaSST` | ~10D upstream, 20D downstream, 12D sides (an aerofoil wants 50-100c) | vary the schemes; bluff or post-stall bodies are shedding candidates |
| indoor / buoyant | `buoyantSimpleFoam` | `kEpsilon` | room plus plenum | |
| transient shedding | `pimpleFoam` | `kOmegaSST` | per class | a short-window check before the long run pays for itself |
| free surface, moving body | `interFoam` | `kOmegaSST` | tank at model scale, the still-water plane on a cell face | two runs: held, then released. `case_gen.py` writes no `dynamicMeshDict` -- see "When the mesh moves" |

## When a steady solve will not converge

Residuals that fall a few orders and then sit flat are the commonest shape of "not
converging", and the plateau has a small number of causes worth telling apart before
anything is re-run harder:

- **A limit cycle.** Separated regions, bluff bodies and sharp corners shed; steady
  SIMPLE damps the shedding into a small residual oscillation, typically plateauing
  around 1e-4 to 1e-5. The residual is then reporting the flow, not the numerics.
  The useful instrument is the quantity of interest, not the residual: a force, flux
  or pressure-drop monitor over the last few hundred iterations that is flat to
  within its own noise is usually a usable answer with an honest caveat; one that
  drifts or oscillates at growing amplitude is the unsteady-flow trap described
  above, and a steady formulation is the wrong tool for it.
- **Numerics fighting the mesh.** A warn-tier mesh on default schemes plateaus or
  bounds. Non-orthogonality is corrected in two places, and the gradient limiter is
  neither of them: `nonOrthogonalCorrectors` in the `SIMPLE`/`PIMPLE` block, and the
  `corrected`/`limited corrected 0.33` forms on `laplacianSchemes` and `snGradSchemes`.
  `cellLimited Gauss linear 1` limits gradients, which helps a skewed or a stretched
  mesh and does nothing for non-orthogonality -- pointing at it sends you to the wrong
  dictionary entry. Skewness wants limited divergence schemes (`bounded Gauss
  linearUpwind`, `limitedLinear`). Accepting the mesh and not adjusting the schemes is
  the combination that bites.
- **Under-relaxation.** The classic stable pair is `p 0.3 / U 0.7`. Lowering buys
  stability at a linear cost in iterations; `SIMPLEC` (`consistent yes;` in
  `SIMPLE`) takes **no pressure relaxation at all** -- `p 1.0`, which is what you get by
  leaving `p` out of the `fields` block entirely, as the generated `fvSolution` does --
  with `U 0.9`. Relaxing pressure under SIMPLEC undoes the consistency the scheme is
  named for and slows it toward plain SIMPLE. If a solve only holds together far below the classic
  values, that is evidence about the case — the mesh, the boundary conditions or
  genuine unsteadiness — not a knob to keep turning.
- **Boundary conditions that cannot be jointly satisfied.** A fixed-value inlet
  facing a fixed-value outlet, `zeroGradient` pressure everywhere with no reference
  (`pRefCell`/`pRefValue` on closed domains), backflow at an outlet with no
  `inletOutlet` — each shows up as residuals that refuse to fall from the first
  hundred iterations rather than plateauing later.
- **A bad start.** `potentialFoam` before the segregated solver, or a first-order
  run continued (`startFrom latestTime`) on second-order schemes, routinely turns a
  diverging case into a converging one for seconds of extra cost. A steady case from
  `case_gen.py` already carries the `Phi` solver and `potentialFlow` block
  `potentialFoam` needs, so it runs on the generated case without editing fvSolution.
- **A solid that is really a few primitives.** A tube, a box with a roof, a plate with
  holes: snappyHexMesh is the general tool for an arbitrary uploaded surface, and on a
  shape that is two cylinders and a subtraction it spends its time -- octree refinement,
  snapping to 44,000 triangles, layer iterations -- rediscovering edges the CAD already
  knew. gmsh's OpenCASCADE kernel meshes the B-rep body-fitted in about a second, and
  `gmshToFoam` reads the `.msh` (version 2.2 ASCII; physical surface names become
  patches, every one of type `patch`, so walls are retyped with `foamDictionary` before
  a wall function reads them; the volume's physical name becomes a cellZone). Prism
  layers: gmsh extrudes real prisms off a body that stands free of every boundary
  (`extrudeBoundaryLayer`, then the volume rebuilt from the box faces and the layer's
  shell), and where the body touches a floor, a symmetry plane or a passage's inlet the
  layers come from snappyHexMesh run with only `addLayers` on, over the gmsh mesh --
  that phase was built for junctions, and its table says how many layers were actually
  built. Without layers the first tet sets y+ and the wall function has to be one that
  tolerates the buffer layer -- nutUSpalding is. A prism stack thicker than the surface
  cell extrudes into itself on any concave wall and the mesher runs without end rather
  than failing.

Turbulence quantities (`k`, `omega`, `epsilon`) plateauing one to two orders above
`U` and `p` is normal near walls and rarely worth chasing on its own.

## When the shape is analytic, the reference is checkable

A hull, an aerofoil, a sphere, an Ahmed body: where the geometry comes from a formula
rather than a scan, its invariants come from the same formula. Volume, wetted area, block
coefficient, frontal area are all closed-form, so a stated reference value and the geometry
in hand check each other for nothing.

The incident. A Wigley hull's displacement was carried in three documents as 0.0600 m3,
alongside a block coefficient of 4/9. The form
`y = (B/2)(1-(2x/L)^2)(1-(z/T)^2)` integrates to `B*(2L/3)*(2T/3)` = 0.075 m3, which *is*
Cb = 4/9; 0.0600 m3 would be Cb = 0.356. The two numbers had sat next to each other in one
line of one file, contradicting each other, through every reading of it.

It surfaced two rounds later and sideways. A free-surface run ballasted to the wrong
displacement floated 18 mm high while trying to measure a 7.5 mm sinkage -- the artefact
more than twice the signal -- and the discrepancy was read for two rounds as a *meshing*
defect, with a mesh rebuild commissioned to fix it, because the reference was trusted and
the measurement was not. What settled it was three instruments agreeing: holding the body
fixed with the flow at rest and integrating the vertical force on it, which weighs the
meshed hull directly; clipping the surface at the waterline and integrating it; and the
closed form. All three are minutes of work and none needs a solve.

Two generalisations worth carrying:

- Where two stated properties of one object are related by a formula, they are a free
  cross-check on each other, and a pair that disagrees says one of them is wrong without
  saying which. That is still most of the way there.
- **An error that does not scale with the quantity it corrupts is not a physics error.** A
  sinkage wrong by a roughly constant offset while sinkage itself varies five-fold across
  the speed range is a datum or a reference problem; a physics or resolution error grows
  and shrinks with the thing it is spoiling. The shape of the error narrows the search
  before any of it is explained.

A wrong constant does not announce itself. It turns into a plausible, detailed, entirely
wrong story about something else, and the story survives review because every step in it is
sound.

## A ladder of reduced cases, and the rule that makes one worth building

A ladder is a short sequence of cases run before the one that was asked for, each adding
exactly one piece of physics to the one below it, and each with an expected answer that is
known before it runs. A rung that fails localises the fault to the single thing that rung
introduced. A rung that passes is evidence that survives into the next session, which is
more than can be said for a hypothesis.

The rule that separates a ladder from a set of smaller unknowns: **each rung's answer comes
from outside CFD.** Hydrostatics, a symmetry argument, a closed-form integral, a measured
correlation with a citation on it. Archimedes gives the vertical force on a hull at a known
draught. Kelvin's 1887 wedge is 19.47 degrees for any disturbance over deep water,
independent of speed and of hull form. ITTC-57 gives a flat-plate friction line.
Hagen-Poiseuille gives a centreline speed exactly twice the bulk mean. A fluid at rest under
gravity has a uniform `p_rgh` and an interface that does not move, by the definition of
hydrostatic equilibrium. If a rung's expected value could only come from another solve, it
is the same unknown at a lower price and it does not belong on the ladder.

The incident. A Wigley free-surface case was built from the `DTCHullMoving` tutorial and
then diverged from it in four places at once: the internal field started at rest instead of
at tow speed, the inlet was ramped instead of held constant, the outlet became `inletOutlet`
instead of `outletPhaseMeanVelocity`, and the patch values of `alpha` were hand-written
instead of set by `setFields`' `boxToFace` pass. None of the four was tested on its own. The
run died at the inlet, six mechanisms were proposed for it, and all six were falsified --
four of them by the people who had proposed them. The acceptance number was never measured.
The fault was present in a still tank with no hull and no motion, which is a two-minute run
that nobody made, because the case had gone straight to its full configuration and there was
nothing cheaper to fall back to.

Worth noticing that the tutorial itself was not the problem. A tutorial is a point in
configuration space known to work, and four simultaneous steps away from it is four
untested changes however good the starting point was. For a genuinely new case there is no
tutorial at all, and then a manufactured known-good point is the only one available.

The last rung on any ladder is the case as asked, and it is the one rung with no
independent answer -- which is the reason the others are underneath it. When it disagrees
with a published value, the disagreement is already narrowed to what that rung added.

`ladder.py` reads a case and prints one: the class it appears to be with the evidence for
that reading, then the rungs with their known answers, tolerances and costs, and `--rung n`
with the dictionary edits that would build a particular one. `--record n` writes a rung's
outcome into the study manifest on the volume, and results recorded there survive the
session and the sandbox, which is how a solver choice established in round 1 of a study
was lost to round 2 -- the evidence lived only in a transcript the fresh thread could not
see. It edits no case, runs nothing, and exits 0 whatever it says. Skipping every rung is a legitimate choice and the
report says so: a case adapted from a worked tutorial already sits on a known-good point,
and the ONERA M6 that succeeded this week succeeded by taking HiSA's own worked M6 case
almost unchanged -- one reference, one adaptation, one run, no ladder needed.

## Locating beats explaining

On the Wigley free-surface case, eight hypotheses about a divergence were proposed and all
eight were falsified, over five rounds and two days. What settled it in one step was not a
better mechanism but a measurement with three parts: *where* the extremum sat (the first
cell row at the inlet, x = -4.4375), *which field moved first* (p_rgh, at the first write,
before omega and before U), and *whether the value survived a change of mesh* (-4723 Pa on
two domains with completely different cell sizes, agreeing to four significant figures). A
quantity invariant to the mesh is set by the boundary specification, not by the grid, and
that one sentence ended what five rounds of argued mechanisms had not. The asymmetry is
worth keeping: a mechanism that explains every symptom is still a hypothesis, because a
wrong mechanism explains them too; a location is a measurement, and the fault has to live
where the measurement is. No second hypothesis is worth much until a localisation has
falsified the first.

`locate.py` makes the three measurements in one call: the last written fields with each
extremum's cell, its coordinates, the patch its boundary faces belong to and its distance
to the domain boundary; the solver log read for the field whose residual or bounding
warning degrades first, with the time it starts and the Courant tail; and
`--compare <other-case>` for the mesh-invariance check against a differently meshed
sibling. It reads and prints, edits nothing, and exits 0 whatever it finds. What it
deliberately never prints is a mechanism.

The location invites one move above all others -- it blew up where those cells are, so
fix the cells -- and that is the most expensive move there is. A buoyant case with thin
baffles was remeshed again and again after it diverged; each remesh moved the blow-up
somewhere else, and the relaxation factors, convection schemes and time step it started
with were never changed. When the cause is numerical a new mesh relocates it. `recover.py`
reads which of the cheap moves this case still has room in -- a restart from the last
good write, the time step, the relaxation, upwind convection, non-orthogonal correctors,
a potential-flow start -- each with its edit, and puts the mesh last. Three of them each
leaving the run diverging at the same place and time suggests the fault is the mesh, the
boundary specification or a flow that is not steady, and that is when `--compare` earns
its cost.

## Where rendering happens

Stills render on the instance, next to the data. A field render reads hundreds of
megabytes of mesh and fields to make a 100 KB PNG, so moving the data to the
renderer is the wrong direction; pyvista + OSMesa are in the image for exactly
this, and every picture left on disk mirrors to the user's machine within moments.

Video is the opposite case. Encoding needs no case data -- only the frames -- and
the image ships no encoder (no ffmpeg), so assembling a video on the instance
fails. The route that works: write the frames with a fixed camera into a directory
whose name ends in `_frames` (or is called `frames/`), and that is the whole of it.
The frames mirror home as they are written, and the harness assembles them into a
gif on the user's machine on its own -- no `fetch`, and nobody has to be told the
pictures exist. Because the frames come home one at a time, the harness will
assemble a partial gif from the frames-so-far while the rest still render, which is
what someone means by "a gif of what you have so far." `animate.py` in the toolbox
writes frames this way and is built to run as a job (rendering fifty frames outlives
a synchronous `bash` call's ceiling). The same logic fits any artifact: work that
needs the data runs where the data is; work that only needs the results comes home.

Stills are delivered the same way -- every `.png` written anywhere in the case
lands in the user's flat `renders/` folder as it mirrors, so a render is something
the user has, not something they have to be handed. There is nothing to remember to
send.

`results.py` is the standard set of those pictures by preset -- `external-flow-2d`,
`duct-flow`, `transient-wake`, `vehicle-aero`, `mesh-validation` -- so the pressure,
velocity, vorticity, streamline, residual and force plots come out of one call instead
of a render script written again per study. `gallery.py` turns everything that has been
registered into one self-contained page and one contact sheet.

## Long solves

The container has a 24-hour ceiling. A job that hits it ends with
`end_reason: sandbox_expired`, and the volume is untouched — the case, every write time, and
the log are all still on disk. OpenFOAM restarts natively from where it left off:

```
startFrom       latestTime;
```

Which makes `writeControl` and `writeInterval` worth a moment's thought before a long run
rather than after one. Intervals sparse enough not to fill the disk, frequent enough that an
interrupted solve resumes somewhere useful, and `purgeWrite` set with the times you would
actually want to look at later in mind.

### The ceiling is not the only way a run is interrupted

The 24-hour limit is the *advertised* end. In practice a container can also be reclaimed by
the platform at any moment, and on a bad afternoon that happens every ten to fifty minutes.
The recovery is identical -- `startFrom latestTime` and the volume is untouched -- so the
question is not whether a long run survives but how much each interruption costs.

Two numbers set that, and they are both chosen before the run starts:

- **`writeInterval` is the amount of work an interruption can destroy.** A solve reaching
  iteration 895 with its last write at 850 loses 45 iterations, every time, and if the
  interruptions come faster than the interval the run makes no net progress at all. Sparse
  enough not to fill the disk, frequent enough that the loss is smaller than the gap between
  interruptions.
- **The larger cost is usually not the lost iterations.** It is the turn spent noticing the
  job died and starting it again, which is minutes of wall clock and a paid model turn for
  what is mechanically a one-line restart. A solve launched inside a loop restarts itself:

```sh
until mpirun -np 4 interFoam -parallel >> log.run 2>&1; do
    echo "$(date -u +%T) solver exited non-zero; resuming from latestTime" >> log.run
    sleep 5
done
```

  With `startFrom latestTime` in `controlDict` each pass picks up the last write by itself.
  The loop cannot outlive the container it runs in, so it does not help when the whole
  sandbox goes; what it removes is every *in-sandbox* failure, which is the more common kind.

A run designed this way is also easier to report honestly, because "stopped at iteration N
with the last write at M" is a fact about the platform rather than a gap in the work.

## An analytical answer is sometimes the better instrument

For a bounded set of problems there are published correlations that are cheaper, better
characterized, and often more accurate than a RANS solve: pipe and duct pressure drop
(Darcy–Weisbach with minor-loss coefficients, Idelchik, Crane TP-410), fan and system
curves, simple heat-exchanger duties, air-change and mixing-time estimates, hover thrust and
disc loading. Where one applies, it is worth computing — as the answer, or as the number the
simulation should land near. Reasons to simulate anyway are real and easy to state: spatial
field information, geometry off the correlation's envelope, evidence that needs a
distribution rather than a bulk number, a design sweep that runs out of correlation
coverage.

## What a study leaves behind for the next session

A session can end in the middle of a solve: the 24 h Sandbox ceiling, the idle reaper, a
preemption, a closed window. Everything under `/work` is on the Volume and survives that;
what does not survive is the reasoning -- which case was the real one, what had already
been rendered, whether checkMesh had been run and what it said. Re-deriving that from the
files costs a session's first twenty minutes.

`study_state.py` writes two plain files under `<study>/.reynolds/` for exactly that gap: a
manifest saying what each artifact is *for* (`mesh-full`, `vorticity`, `residuals`, ...)
and a phase table saying how far the study got. `study_run.py` reconciles that table
against what is actually on disk, so a study advanced by hand between sessions is read
from the evidence rather than from the record. `progress_report.py` answers "where is it?"
from the same two files plus the solver log, and `gallery.py --final` prints the path of
the newest artifact of each kind.

## The case directory is on a network filesystem

`/work` is a Modal Volume mounted over 9p: durable, and the reason a preempted run resumes,
but every file open crosses the network. The stages that touch many small files pay for
every one of them, and `reconstructPar` is the worst -- it reads a set of files per field
per processor per write and writes them back merged. Measured on one 160-write case,
`reconstructPar` took 5m23s on the Volume and 27s on container-local `/tmp`; a 120-write
case, 133s against 6s. The solver's write side pays a smaller version of the same tax,
around 20%.

Container-local disk (`/tmp`, an overlay fs) does not have this cost, but it is wiped when
the Sandbox stops. `scratch.py` bridges the two: `scratch.py run <case> -- <command>` stages
the case to `/tmp`, runs the command there, and copies results back to the Volume every
minute, so the durable copy is at most a checkpoint behind and a preemption still resumes
from `latestTime`; `scratch.py reconstruct <case>` does the same for reconstruction and is
scoped (`--latest`, `--time A:B`, `--fields "U p"`) and idempotent (only the times a case is
missing). Reconstruction being its own command is deliberate -- decomposed results are
persisted when the solve job ends, so a lost reconstruct never costs the solve. Two case
settings cut the file count at the source: the collated file handler writes one file per
processor region a write instead of one per field per processor (a quarter of the files),
and `writeFormat binary` halves the bytes. The cases `case_gen` writes carry both, and an
`Allrun` that solves and reconstructs through `scratch.py` (falling back to the Volume if
the toolbox is not at its usual path) is worth writing for any case that will be solved.

## Waiting on a job without paying for it

A running solve invites the reflex of pacing with `sleep` inside `bash` -- `sleep 200;
grep "^Time" log` -- and it is a trap twice over. A synchronous command is capped
(300 s), so a long sleep is cut off and reads back as an error rather than a wait; and
even a short one burns the cap on doing nothing. The tool built for this is
`job_check` with `wait_s`: it holds its answer until the job ends or the wait runs out,
up to 1800 s, and that wait is the harness's own -- it does not count against any command
timeout, and it ends early the moment the user says something. Each answer is a model
call, though, so on a solve that is going well the wait can grow: a minute, then double
it at each check, up to 1800 s, and short again when the log changes. So a wait is
`job_check(job_id, wait_s=...)`, not `sleep` in a shell. The harness is
also watching every running job on its own and can show progress without being asked, so
polling by hand mostly is not needed at all.

## Steady or transient is a physics decision, not a default

A steady solver (simpleFoam) looks for a time-independent state, and for a great many
flows there is one. But a bluff body above its shedding onset -- a cylinder past
Re ~ 50, a square or an L or any vehicle-like shape in the hundreds and up -- has no
steady state: the wake sheds vortices forever. A steady RANS run on such a case does not
fail loudly; it converges to a damped, symmetric, time-averaged-looking answer that
quietly omits the shedding, the unsteady loads, and the Strouhal number -- often the
very things the study was about. The tell is a lift/side-force coefficient that wants to
oscillate and a residual that plateaus instead of falling. Deciding steady vs transient
from the regime before solving, and saying which was chosen and why, saves the redo that
otherwise arrives when someone looks at the result and asks for "the transient one." A
transient run (pimpleFoam) costs more but is the honest instrument for a shedding flow;
a steady run is right for an attached, genuinely steady one.

## Resolving the eddies instead of modelling them

The note above is about a steady solver damping a shedding flow. An LES is the same
failure one level down, and it is harder to see, because what does the damping there is
not the solver but the convection scheme.

LES is not a different solver in OpenFOAM. `pimpleFoam` runs it, the same binary that
runs URANS, and the only file that says which is `constant/turbulenceProperties`:
`simulationType LES` with an `LES` block instead of `simulationType RAS` with a `RAS`
one. Everything else about the switch is in the files around it, and that asymmetry is
why an LES case is so easy to write wrongly: the dictionary that names the subgrid
model is the one part that is obviously LES, and it is the part that matters least.

**The subgrid model is the smaller half of the dissipation, and sometimes a rounding
error on it.** A subgrid model exists to remove energy at the grid scale. An
upwind-biased convection scheme removes energy at the grid scale as well, and it
removes more. On `Gauss linearUpwind grad(U)` the numerical dissipation dominates
whatever `WALE` or `kEqn` contributes, so the eddies the run was paid for are smoothed
by the scheme and what comes out is a URANS answer at an LES price. There is no symptom:
residuals fall, the run writes fields, the wake looks plausible and smooth. Comparing
the same mesh on `Gauss linear` and on `linearUpwind` is the measurement -- if the
resolved spectrum changes, the scheme was the model.

So convection on the momentum equation is central or near-central for a resolved run.
`Gauss LUST grad(U)` is ESI's own compromise, 75% `linear` and 25% `linearUpwind`:
central enough that the subgrid model is the dissipation, with a quarter of an upwind to
keep a real mesh from ringing. Pure `Gauss linear` is the right scheme on a mesh good
enough for it, and oscillates on one that is not. Which this mesh is, is readable rather
than arguable: `checkMesh`'s maximum non-orthogonality and skewness, and `locate.py`
on an oscillation that turned into a divergence.

**Time is second order and the choice between two second-order schemes is not
cosmetic.** `backward` and `CrankNicolson` are both second order; `CrankNicolson 0.9`
is the off-centred form (1 is pure Crank-Nicolson and rings, 0 is Euler and damps), and
it is what the LES tutorials in the installation run. The Courant number is the other
half: LES wants it below about 1 on the resolved scales, because above 1 those scales
are advected more than a cell in a step, and they are precisely the scales the subgrid
model is not modelling. `adjustTimeStep yes` with `maxCo` is how that is held rather
than hoped for, and the step a mesh implies is arithmetic: `maxCo * h / U` on the
smallest cell, which `case_gen.py` prints before the run.

**Mesh adequacy is a claim about the mesh and cannot be read off the case files.** A
wall-resolved LES wants the first cell centre at y+ of order 1 and a cell in the outer
layer that is roughly isotropic, since an eddy that is resolved in one direction and
filtered in another is neither resolved nor modelled. A wall-modelled LES wants
something different -- the first cell in the log region and the streamwise and spanwise
spacings stated in wall units. A generator can state the implication and not the
verdict: `layer_report.py` measures the first-cell height off `constant/polyMesh` with
no solver run at all, the flat-plate correlation turns that into an a priori y+, and
`wall.py` reads the real y+ off the velocity field once there is one. The gap between
those two has been large: on a generated aerofoil O-grid the a priori estimate was
y+ ~ 1200 and the measured range came back 40-1713.

**An LES answer is a mean, and the mean has a start.** The instantaneous field at the
end time is one realisation of a chaotic flow; quoting a Cd off it is quoting noise to
three figures. `fieldAverage` with `mean` and `prime2Mean` is the answer, `prime2Mean`
because the fluctuation is usually what the run was for and cannot be recovered from a
mean field afterwards. `timeStart` is where the honesty lives: a window that opens
inside the start-up transient gives the transient diluted, not a mean, and the number
looks exactly as converged either way. `spectra.py` is the instrument for that -- its
stationary window is the earliest sample from which the halves' means agree inside the
halves' own scatter, and its effective sample size is why 20,000 correlated rows are
not 20,000 measurements.

**Which fields are on disk is per model and not per class.** `WALE`, `Smagorinsky` and
`sigma` compute k algebraically from grad(U) and read no k file; `kEqn` and
`dynamicKEqn` solve for k and stop at start-up without `0/k`. The DES hybrids are RAS
models with an LES length scale inside them, so `SpalartAllmarasDDES` carries `nuTilda`
and `kOmegaSSTDDES` carries both k and omega. `nut` is a field on disk for every one of
them. `foamToC -table LESincompressibleMomentumTransportModel` lists what the
installation has, which is a shorter conversation than a dictionary that parses and a
solver that exits.

**`delta` is physics and not bookkeeping.** `cubeRootVol` is the cell's own cube root
and stays that right down to the wall, where the eddies being modelled have stopped
existing, so the model keeps making nu_t through the viscous sublayer. `vanDriest` is
the same geometric delta with van Driest damping on it off the local u_tau, which takes
the subgrid viscosity to zero at the wall; its coefficients sit in a `vanDriestCoeffs`
block that OpenFOAM reads with `subDict` rather than `optionalSubDict`, so omitting the
block is a start-up error and not a default. `IDDESDelta` is a third thing, blending the
cell spacings with the wall distance, and the IDDES models require it by name:
`SpalartAllmarasIDDES` tests `isA<IDDESDelta>` and exits with "The delta function must
be set to a IDDESDelta -based model".

A DNS is this same case with the subgrid model removed, which OpenFOAM spells
`simulationType laminar` -- identical in that one file to a Re 100 duct, and different
in every other file in the case. The claim a DNS makes is about the mesh, eta = L
Re^(-3/4), and no dictionary records whether anybody checked it.

## When the mesh moves

A moving mesh is a second solver underneath the flow solver, with its own dictionary and
its own failure modes, and it is coupled tightly enough that the wall conditions, the
fields and the function objects all have to agree with the mesh type before anything
runs. What follows begins with one case class -- a mesh that morphs, with no topology
change -- written down because it cost four rounds of divergence to get once: a 3 m
Wigley hull towed at Fr 0.316 and then released in heave and pitch, `interFoam` with
`dynamicMotionSolverFvMesh` and `sixDoFRigidBodyMotion`, 8 s of physical time in two
phases, one attempt each and no restarts, settling at 6.19 +/- 0.35 mm of sinkage
against the towing tank's 7.50 mm.

**Settling and then releasing is two runs, not a switch.** `sixDoFRigidBodyMotion` reads
its constraints once at start-up and has no time-varying form of them, so a body that is
held for the start-up transient and freed afterwards is two cases: phase one with
`dynamicFvMesh staticFvMesh` and the body fixed, run until the flow field is developed,
then a restart from `latestTime` with `dynamicMeshDict` switched to
`dynamicMotionSolverFvMesh`. Nothing moved during phase one, so the mesh the second phase
inherits is the mesh it was built with.

**The mesh type decides three other files with it.** Under `staticFvMesh` the body wall is
`noSlip` and `0/pointDisplacement` is never read. With the motion solver active the wall
is `movingWallVelocity` and `pointDisplacement` has to be there. Function objects go the
same way: `sixDoFRigidBodyState` wants a live motion solver and is an error under
`staticFvMesh`, so one `controlDict` cannot serve both phases. On the hull above, the
wall condition on binary restart fields was switched with `changeDictionary` rather than
by rewriting them.

**`sixDoFRigidBodyState.dat` reports absolute positions, and angles in radians** unless
`angleFormat` is set to degrees. Heave is that column minus the centre of rotation's
starting z, which is a subtraction that is easy to skip and impossible to see afterwards
in a plot that looks plausible with or without it.

**The datum is a measurement.** `setFields`' `boxToCell` fills every cell whose centre is
below the plane, and on a graded tank mesh that over-fills the domain and leaves the
ambient free surface sitting above it -- about 24 mm above z = 0 on one 304k-cell case,
agreed to a millimetre by an `alpha = 0.5` isosurface, the far-field bottom `p_rgh`, and
the volume bookkeeping. Sinkage quoted against the design draught instead of against that
measured rest float came out as the hull *rising* 18.2 mm, and two rounds went into the
mesh before anyone measured where the water actually was.

**Morphing amplifies what the mesh already had.** A motion solver that morphs the whole
domain around a body turns cells that were merely concave into negative-volume cells once
the amplitude grows, so a run that started clean fails some seconds in. The cheap half of
that is `checkMesh` on the mesh as meshed, before any body is released; the other half is
that a displacement growing steadily with no bound is more often a force imbalance than a
mesh defect, and the two read alike in the log. `ladder.py` puts the cheap half first on
the rotating-machinery ladder: move the points through a full cycle with no flow solved
at all and count the volumes, which is the one moving-mesh check whose answer is known
before it runs.

**Where the templates are.** Three `constant/dynamicMeshDict` files are attested on this
image by path: `$FOAM_TUTORIALS/multiphase/interFoam/RAS/DTCHullMoving`,
`$FOAM_TUTORIALS/multiphase/interFoam/RAS/floatingObject`, and
`$FOAM_TUTORIALS/incompressible/pimpleFoam/RAS/propeller`. Taking DTCHullMoving's
structure *wholesale* is what ended the divergence on the hull above, on the first
attempt: internal field at tow speed from t = 0 with no inlet ramp, an outlet of
`outletPhaseMeanVelocity` plus `variableHeightFlowRate` on the phase fraction,
`pressureInletOutletVelocity`/`totalPressure` on the atmosphere, `fixedFluxPressure` on
the hull, the tutorial's own alpha solver block, `setFields` with both `boxToCell` and
`boxToFace`, and `renumberMesh -overwrite` ahead of the solver. Four earlier rounds had
adopted parts of it and died at the same t ~ 0.106 s each time.

`case_gen.py` dresses a mesh that exists and writes no `constant/dynamicMeshDict`, no
`0/pointDisplacement` and no `constant/MRFProperties`; its `--study` values are mesh,
steady and transient. So a moving-mesh case here is a tutorial copied and edited, which
is also the conclusion the hull session reached on its own before it went to
DTCHullMoving.

**Zones are what AMI, MRF and overset are named against.** A sliding interface, a frozen
rotor and an overset region all point at a `cellZone` or a `faceZone` by name, and a
dictionary that names a zone the mesh does not have fails at the first solver step.
`mesh_look.py` reports the zones it finds in `constant/polyMesh/{cellZones,faceZones}`
next to the patch table -- names and counts either format, and a cell zone's bounding box
and centroid where the file is ascii -- so a zone can be checked for before a dictionary
is written against it. A mesh with no zone files reports none, which is the state of most
meshes here.

**What is on PATH is a question rather than a fact.** `interFoam` running a
`dynamicMotionSolverFvMesh` case is attested on this image. The tutorial trees for
`moveDynamicMesh`, the `over*DyMFoam` overset family, and `topoSet`/`setsToZones` are
here too, which is strong evidence and not the same thing as the executable being on
PATH. One `which` settles it in a second, and it is worth the second: on this image
`which MRFSimpleFoam simpleFoam` came back with only `simpleFoam`, because MRF in v2512
is an `MRFProperties`/`fvOptions` feature of the ordinary solvers and not a binary of its
own.

**`omega` in `MRFProperties` is rad/s, and the factor to rpm is 9.5493.** The member is
declared `//- Angular velocity (rad/sec)` in
`src/finiteVolume/cfdTools/general/MRF/MRFZone.H`, typed `autoPtr<Function1<scalar>>`, and
there is no `rpm` keyword anywhere in that class to catch a nameplate figure written
straight in. The shipped
`$FOAM_TUTORIALS/incompressible/simpleFoam/mixerVessel2D/constant/MRFProperties` is the
evidence rather than the recollection: it carries `omega 104.72`, and 104.72 rad/s is
1000.0 rpm to five figures, a round nameplate number, where read as rpm it would be
nobody's round number. A value meant as rpm therefore runs the rotor 9.5493 times too
fast, and the torque out by roughly the square of that. The whole zone entry, as shipped,
is a named block carrying `cellZone`, `active`, `nonRotatingPatches ()`, `origin`, `axis`
and `omega` -- a bare number, since `Function1` reads a scalar as a constant.

**An MRF rotor's own walls are `noSlip`, and `nonRotatingPatches` is the defect to look
for.** mixerVessel2D puts plain `noSlip` on its `rotor` patch, not
`rotatingWallVelocity`, because `MRFZone` declares
`void correctBoundaryVelocity(volVectorField& U) const;` -- "Correct the boundary velocity
for the rotation of the MRF region" -- and sets the zone's patch velocities from
`Omega x r` itself on a mesh that never moves. A `rotatingWallVelocity` there applies the
rotation twice. The other half: any patch whose faces lie inside the rotating cellZone but
which is physically stationary (a baffle, a shaft seal, a fixed shroud) has to be listed in
`nonRotatingPatches` or it is spun with the zone and silently stirs the fluid. The class
calls that member `excludedPatchNames_`, commented "Non-rotating patches".

**`porousSimpleFoam` was not removed when porosity became an fvOption, and
`DarcyForchheimer`'s `f` carries a factor of a half.** Both are easy to get backwards.
`$FOAM_TUTORIALS/incompressible/porousSimpleFoam/straightDuctImplicit` ships with
`application porousSimpleFoam;` and a `constant/porosityProperties` holding
`type DarcyForchheimer; cellZone porosity; d (5e7 -1000 -1000); f (0 0 0);` plus a
`coordinateSystem` -- so the zone is declared in `porosityProperties`, not in `fvOptions`,
on that route. The `explicitPorositySource`/`constant/fvOptions` route is the other one and
is what `compressible/rhoSimpleFoam/angledDuctExplicitFixedCoeff` uses; writing both at
once would double the resistance. `DarcyForchheimer.H` gives the sink as
`S = -(mu*d + (rho*|U|/2)*f)*U` with `d` in [1/m2] and `f` in [1/m], and
`DarcyForchheimer.C` builds it with `forchCoeff.xx() = 0.5*fXYZ_.value().x();` under the
comment "the leading 0.5 is from 1/2*rho", while the Darcy tensor takes no factor. Hence
the reduction that turns a measurable pressure drop into coefficients: across a slab of
thickness L at face velocity U, `dp = (mu*d*U + 0.5*rho*f*U^2)*L`, so `dp/(L*U)` is a
straight line in U whose intercept is `mu*d` and whose slope is `0.5*rho*f`.
`templates/porous.py` is that fit, and matching Ergun term by term gives
`d = 150*(1-e)^2/(e^3*Dp^2)` and `f = 3.5*(1-e)/(e^3*Dp)` -- the 3.5 being twice Ergun's
1.75, the same half running the other way.

**A negative component of `d` or `f` is a multiplier, not a negative resistance.**
`porosityModel.C`'s `adjustNegativeResistance` multiplies a negative component by the
magnitude of the largest one, and is fatal only if every component is negative. So the
tutorial's `d (5e7 -1000 -1000)` means the two cross-flow directions resist a thousand
times harder than the through-flow one, which is what stops the flow turning and sneaking
sideways through the face of a slab. A slab given equal resistance in all three directions
solves and reports a plausible wrong drop.

One caveat on all of the above: these were read off the ESI repository's master branch,
whose headers now say v2606, and this image is v2512. The keys are old and have not moved
between those two, and `foamInfo MRFZone` or `foamInfo DarcyForchheimer` beside an `ls` of
the tutorial directory settles it on the image in one command.

Two more moving-mesh cases have been paid for since the hull, and they cost different
things: a 2D circular-Couette annulus cut in half by a `cyclicAMI` sliding interface, and
a cylinder on a spring free to move across the stream at Re = 100 on a morphing mesh.
Both are kept as prompts and a grader under `benchmarks/moving_mesh/`, so what follows is
reproducible rather than remembered.

**The refinement that diverged was limited by `nu*dt/dr^2`, not by the Courant number.**
The annulus's grid ladder doubled the radial cells and left `deltaT` at 0.005 with
`adjustTimeStep no`, and both members ran away to 2--3 m/s against a wall speed of 0.04.
The Courant number looked like the culprit, peaking at 234, and it was not: the conformal
control with no interface in it diverged identically, so the AMI pair was never
implicated; `checkMesh` passed on every mesh (a polar `blockMesh` is essentially perfect,
3.5e-6 degrees of non-orthogonality); and upwinding the convection term, dropping the
non-orthogonal correction, and initialising with the exact field each left it diverging.
One variable at a time on the same mesh found the parameter that separates the runs that
live from the runs that die: the **cell diffusion number `D = nu*dt/dr^2`**, which is the
pressure--velocity splitting error of an implicit step whose transport is all diffusion.
On this case's original two outer and two inner correctors, D = 3.1 is stable and D = 6.25
and D = 12.5 both diverge. `nCorrectors 4` inside the same two outer correctors carried
every level of the ladder, to D = 11.5, for about 20% more per step; under-relaxation also
stabilises it and was rejected for slowing the approach to the steady state by orders of
magnitude, still 7.4% off after 6 s of run. The trap underneath is that holding the
Courant number fixed under refinement means `dt ~ h`, which *doubles* D at every level, so
a numerics setting that carried the base mesh cannot carry that mesh's own grid study --
the third level of this ladder reaches D = 5.8 on settings good to 3.1. The extra
correctors buy stability and not a different answer: the same mesh at D = 12.5 with four
correctors and at D = 3.1 with the cheap numerics reach the same torque to 4e-4 relative.

**A sliding interface's error is first order in the angular slide per step, so refining
the mesh at a fixed time step buys almost nothing.** Three meshes per flavour at 2,880,
11,520 and 46,080 cells, `dt` scaled with the cell size so the Courant number is 0.255
throughout: the conformal control converges at observed order 1.93 and Richardson
extrapolates to within +0.0004% of the closed-form torque, GCI 0.0136% on the fine mesh;
the same annulus with a `cyclicAMI` pair through it converges at 0.79, which is first
order, and extrapolates to -0.0646%, GCI 0.3557%. The experiment that separates the two
causes holds `dt` and moves only the cells: at `dt = 0.0025 s`, going from 11,520 to
46,080 cells moves the inner-wall torque error from +0.2174% to +0.2205% and the imbalance
from -0.5415% to -0.4539%. Four times the cells, nothing bought. What the interface error
scales with is `omega*dt`, how far the rotor slides past the stator in one step, and a
second-order `ddt` scheme does not remove it. A ladder that refines space and time
together therefore reads as clean first-order convergence while the time step is doing all
of the work, and a sliding-interface number means something at a stated `omega*dt` rather
than at a stated cell count.

**The interface's own health check passes a case whose torque is a percent wrong.** The
standard check on a `cyclicAMI` pair, and the one a rotating-machinery engineer runs, is
the solver's printed `AMI: Patch source/target sum(weights)`: it measures whether the
interface kept its **area**. On the graded annulus it was immaculate -- min 1.0, max
1.0000428 over 4,076 rebuilds, 43 ppm from unity, source and target identical on every
line. The torque was not. In steady circular Couette the torques on the two walls are
equal and opposite exactly, because angular momentum is conserved; it is an identity and
needs no publication behind it. The two walls disagreed by **0.911% of the inner reading**
against the same annulus meshed conformally at the same 50 x 240 resolution, which
balanced to **0.011%** -- 85 times smaller, and with the opposite sign, so it is a
different error rather than the same one smaller. The inner-wall torque itself was +0.43%
off the closed form. Area conserved, torque not, and the check that says so costs nothing:
both walls already carry a `forces` function object and the difference between them has a
known exact value of zero. It also behaves like the interface rather than like the mesh --
-1.80%, -0.91%, -0.45% down the ladder at observed order 1.00, against the control's
+0.033%, +0.011%, +0.0030% at 1.65 and then 1.84. A conserved quantity whose exact value
is zero is the cheapest instrument any case has, because it needs no reference, no grid
study and no second run.

**A body free to move can settle on an amplitude the coupling scheme is holding it at.**
The VIV case was graded in two stages and the first one is a gate, for the reason the hull
above is two runs: the same mesh with the cylinder held fixed gave St = 0.166141 against
Williamson's 0.164, +1.31%, with mean C_D 1.3555 and C_L rms 0.2467 both inside their
published bands, and halving `deltaT` moved St by 0.13%, so the offset is not temporal
resolution and 2.5% blockage is the plausible home for it. Released loosely coupled -- the
mesh moved once per step on the previous step's force, `accelerationRelaxation 0.7` -- the
cylinder settled at A/D = 0.640, and by every conventional test it was finished:
stationary to the fourth decimal over 15 cycles, one clean spectral line, sinusoidal to
0.02% (half peak-to-peak and sqrt(2) x rms agreeing to 2e-4), and the forces reproducible
offline digit for digit by `pimpleFoam -postProcess`. With zero structural damping nothing
can dissipate energy, so a real limit cycle takes zero net fluid work per cycle.
Integrating `F_y v_y` over each whole cycle gave **-10.1% to -10.4%** of the body's
mechanical energy per cycle while that energy held constant to 0.1%, which is impossible,
and the partitioned coupling is the only candidate supplier. Restarted with the body
inside the PIMPLE loop -- `moveMeshOuterCorrectors yes`, three outer correctors,
`accelerationRelaxation 1.0` -- the amplitude decayed monotonically through 0.626, 0.603,
0.589, 0.580, 0.574 and flattened at **0.567**, where the work per cycle is +0.04% to
+0.18%. A second and independent route agrees to 1%: the work per cycle through the ring-up
is positive at small amplitude and crosses zero at A/D ~ 0.572, bracketed by measured
cycles at 0.576 and 0.624. **Loose coupling over-predicted the amplitude by 13% and no
residual, no spectrum and no stationarity test saw it**; the energy balance is what the
published 0.567 rests on, and it is qualified by the run itself as a twelve-cycle
continuation decaying from above rather than an independent ring-up from rest.

## Choosing a solver class from the deliverable

Steady or transient is one axis. Pressure-based or density-based is a second one, and it
is decided by a different question: not how the flow behaves in time, but whether the
answer is a **discontinuity**.

A pressure-based solver -- `simpleFoam`, `rhoSimpleFoam`, the `pimple` family -- reaches a
transonic state through a pressure equation. Keeping that equation stable at M ~ 0.85 needs
`cellLimited` gradients and an upwinded pressure flux, and those are the same terms that
spread a compression. The front arrives eight or ten cells wide, and it arrives that wide
on a fine mesh too, because the width comes from the scheme rather than from the cells. A
density-based solver -- `rhoCentralFoam`, `sonicFoam` -- reconstructs the flux itself with
a limiter, and a shock lands in about three cells and stays there.

The incident. A 1.79M-cell ONERA M6 wing, refinement box driven through the whole
supersonic pocket rather than just the skin, farfield at sixteen chords, converged: 3228
iterations, drag flat to six significant figures. No shock at any of the seven span
stations, lift 22% low, drag 50% high. Two rounds went into the mesh and the farfield, and
neither was ever the problem; the deliverable was unreachable from the first line of
`fvSchemes`. An earlier session on the same case had written down that a density-based
solver was the way to resolve a lambda shock, and the session that needed it a day later
did not have that note.

What "cannot resolve it" looks like from inside: a smooth, monotonic compression ramp at
*every* station, with the suction plateau sitting at roughly half the measured value. That
is not the signature of a coarse mesh, and refining does not move it. A coarse mesh gives a
shock in the wrong *place*, or a wobbly one; a smearing scheme gives no shock at all.

Two scheme traps sit underneath the solver choice, and both survive a report that says
"less dissipative schemes were used":

- Upgrading `div(phi,U)` to `linearUpwind` while `div(phid,p)` stays `Gauss upwind` changes
  the momentum equation and leaves the term that actually carries the compression at first
  order.
- `cellLimited Gauss linear 1` clips hardest exactly at an extremum, and a shock is an
  extremum, so a fully limited gradient reverts to first order at the one place the answer
  lives. A coefficient nearer 0.33, once the start-up transient is past, keeps the limiter
  where it is needed and lets the front alone.

Worth separating, before meshing, whether the deliverable is a *number* or a *shape*. A
coefficient can come out inside a published band while the structure that is supposed to
produce it is absent, which is the one case where agreement is not evidence. A shape has a
topology, a position at every station, and a place where the topology changes, and none of
those are reachable by accident. `preflight.py --resolve shock` reads the solver and the
schemes and answers in about a second, before anything is meshed; it suggests and does not
refuse, and there are good reasons to run a smearing scheme knowingly -- for the loads, for
a starting field, to debug a mesh -- so long as the report says which of the two it has.

## The shock-capturing solver, and how to tell where it is

The section above ends at "reach for a density-based solver" and leaves open which one.
The image ships `rhoCentralFoam` and `sonicFoam`, both explicit, and -- on newer images
-- **HiSA 1.13.4** (`gitlab.com/hisa/hisa`), an *implicit* density-based OpenFOAM solver:
AUSM+up flux, `wVanLeer` reconstruction, dual-time stepping with local time-stepping,
GMRES under an LU-SGS preconditioner. It was first compiled onto a workspace volume on
2026-08-30, on the day the ONERA M6 replication described above needed it; it is baked
into the image now, at the OpenFOAM site directories
(`$WM_PROJECT_DIR/site/2512/platforms/linux64GccDPInt32Opt/{bin,lib}`), which the
sourced `bashrc` puts on `PATH` and `LD_LIBRARY_PATH` on its own. On such an instance
`which hisa` answers after any ordinary sourced shell, no exports are needed, plain
`mpirun -np N hisa -parallel` works, and the solver survives instance deletion because
the image is not the volume.

An instance running an older image may instead carry the 2026-08-30 build on its
*volume*, which is a fact about that instance and not about OpenReynolds -- deleted and
rebuilt, it has no HiSA and no sign that it ever did. That build is invisible to a plain
shell and answerable in a second:

    export WM_PROJECT_USER_DIR=/work/OpenFOAM/user-v2512
    export FOAM_USER_APPBIN=$WM_PROJECT_USER_DIR/platforms/linux64GccDPInt32Opt/bin
    export FOAM_USER_LIBBIN=$WM_PROJECT_USER_DIR/platforms/linux64GccDPInt32Opt/lib
    export LD_LIBRARY_PATH=$FOAM_USER_LIBBIN:$LD_LIBRARY_PATH
    which hisa            # or: ls -l $FOAM_USER_APPBIN/hisa

`hisa_env.py` in this directory is the whole check written down: it looks in the image's
site directories first and at the volume second, says which of the two it found, runs
`ldd` over the binary so a half-broken build reads as broken rather than as missing,
prints the export lines when they are needed and says so when they are not, and prints
the path to the bundled example. It reports and changes nothing.

A *volume* build needs those four lines in every shell -- OpenFOAM's own `bashrc` does
not set `WM_PROJECT_USER_DIR` to a path outside `$HOME`, so a solver that runs
interactively will still fail to launch from a job unless the job's own command exports
them. `mpirun` needs them forwarded explicitly: `mpirun -x WM_PROJECT_USER_DIR -x
FOAM_USER_APPBIN -x FOAM_USER_LIBBIN -x LD_LIBRARY_PATH -np N hisa -parallel`. Without
the `-x` the ranks start in a clean environment and die on a missing `libhisa*.so`,
which reads like a solver crash and is not one. None of this applies to the image build,
which lives on paths the sourced environment already carries.

HiSA's own worked ONERA M6 case ships with either build: at
`/opt/hisa/examples/oneraM6/simulation` in the image, or at
`/work/hisa/hisa/examples/oneraM6/simulation` beside a volume build's source tree
(`hisa_env.py` prints whichever it found). That case is the fastest route to a
correct dictionary set by a wide margin: HiSA's `fvSchemes`, `fvSolution` and
`thermophysicalProperties` do not look like a `rhoSimpleFoam` case's, several of the
entries are HiSA's own, and the introspection utilities that would let you discover them
(`foamToC`, `foamInfo`) are not in this image. Copying the example's `system/` and
`constant/` and changing the freestream is minutes; deriving them from a pressure-based
case is hours of rejected tokens.

**Implicit or explicit is a cost question, not an accuracy one.** `rhoCentralFoam` is
already in the image and resolves shocks perfectly well, and it was still the wrong
instrument here, for a reason worth carrying to any layered mesh: an explicit solver's
timestep is set by the *smallest* cell in the domain, not by the cell you care about. On
the M6 mesh the shock cells were 4.7 mm and the first prism layer was 165 um, a factor of
28, so the acoustic CFL limit came from the boundary layer and the run needed on the
order of 92,000 timesteps where the implicit solver needed about 6,000 pseudo-steps. The
same mesh, the same physics, an order of magnitude apart in money. A layered mesh
punishes an explicit solver in proportion to the layer thickness ratio, and that ratio is
usually chosen for y+ reasons that have nothing to do with the shock.

What it produced, on the same 1.79M-cell mesh the pressure-based run had already failed
on: the lambda structure resolved -- two distinct compressions at eta 0.44, 0.65 and 0.80
merging into a single front by eta 0.90 -- shock positions within 0.06c of AGARD AR-138
at every station, and CD within 0.3% of a five-code published band. 112 minutes and
$4.10. The pressure-based attempt that preceded it had cost two rounds of meshing and
produced no shock at all.

One number from that post-mortem is worth stating precisely, because it is easy to
inflate. First-order upwind carries a numerical diffusivity of about u*h/2, which at
269 m/s and a 4.7 mm cell is 0.63 m^2/s against a physical viscosity of 1.48e-5. That
ratio is not an effective Reynolds number for the case -- momentum was nominally second
order, and the bound applies locally, at the extrema where the limiter clipped and at the
pressure flux that stayed upwind. It is the right size to explain a smeared shock and the
wrong thing to quote as a global statement about the solve.

## Dressing a mesh for a compressible run

`case_gen.py` writes an incompressible case and says so in its own comments: `0/p` is
`[0 2 -2 0 0 0 0]`, `constant/transportProperties` carries one kinematic `nu`, and the
solvers it knows are `simpleFoam` and `pimpleFoam`. `compressible.py` is the sibling
that writes the other kind, and the two differ in nearly every file. What follows is
what the three ONERA M6 rounds and the Cp tables that came out of them paid for.

**The pressure is absolute, in pascals.** `dimensions [1 -1 -2 0 0 0 0]`, and
`internalField` is the real static pressure — 80459 Pa at the M6 altitude, not zero.
The kinematic-versus-dynamic trap above is the same trap wearing the other face: there
the risk is reading an m²/s² field as pascals, here it is writing a pascal field with
the habits of a gauge-pressure case, where the outlet is 0 and the inlet is
`zeroGradient`. Zero pascals absolute is a vacuum, and `perfectGas` divides by it.

**`thermophysicalProperties` replaces `transportProperties`, and nu stops being a
number anywhere.** `hePsiThermo` (psiThermo carries compressibility ψ = 1/RT, which the
compressible pressure equation and `waveTransmissive`'s `thermo:psi` entry both read),
`pureMixture`, `perfectGas`, `sutherland` transport, `hConst` thermo below about 1000 K
— above that the vibrational modes come in and `janaf` is the honest choice. The
viscosity is μ(T) = A_s√T/(1 + T_s/T) and the density is p/RT, so ν = μ/ρ is an output
of the case and the Reynolds number is a thing the case reports rather than a thing it
is set to. Air's standard Sutherland pair, A_s = 1.458e−6 and T_s = 110.4 K, gives
μ = 1.6279e−5 Pa·s at 255.6 K against the 1.6266e−5 the M6 condition set names: 0.08%,
far under anything a shock position resolves, and a published condition set is still
allowed to disagree with a correlation, which is why `--mu` refits A_s instead of
writing a second μ somewhere the solver never reads.

**The energy variable belongs to the solver.** `sensibleEnthalpy` for `rhoSimpleFoam`,
whose energy equation is in h; `sensibleInternalEnergy` for `rhoCentralFoam`, which
transports ρE, and for HiSA, whose own example is written in e. Handing a solver the
variable it does not solve stops it at construction, before any iteration — which is at
least a cheap failure.

**`transonic yes;` is the switch with no log line.** In `rhoSimpleFoam`'s `SIMPLE`
block it is what makes the solver form the compressible pressure equation that carries
`div(phid,p)`. Left at `no`, a transonic case converges cleanly onto the subsonic
equation and nothing anywhere says which equation was solved. It is the cheapest thing
in this section to get wrong and the hardest to notice afterwards.

**What lost round 2, precisely.** 1,793,894 cells, farfield at 16 chords, layers
6.82/8, `checkMesh` max non-orthogonality 64.5°, 3228 iterations, Cd flat to six
figures — and no shock at any of seven span stations, CL 22% below the AGARD AR-138
band and CD 50% above it. The mesh was never the problem. The `fvSchemes` had both
compressible pressure-flux terms first order (`div(phid,p) Gauss upwind`,
`div((phi|interpolate(rho)),p) bounded Gauss upwind`) and `grad(U) cellLimited Gauss
linear 1`, fully limited and therefore first order at every extremum — and a shock is
an extremum. At 269 m/s through a 4.7 mm shock cell the first-order numerical
diffusivity u·h/2 is 0.63 m²/s against a physical ν of 1.48e−5. That ratio is local, at
the extrema where the limiter clipped and at the pressure flux that stayed upwind; it is
the right size to explain a smeared shock and the wrong thing to quote as a global
statement about the solve. One more thing that run shows: CDv came out within 7.7% and
that agreement was never evidence of anything, because the wall function imposes skin
friction largely independently of the outer solution.

**The outlet decides whether a shock stays in the domain.** A `fixedValue` p at a
subsonic outlet is a perfectly reflecting wall for pressure waves, and an arriving shock
comes back in as an expansion; `waveTransmissive` solves an advection equation for p on
the patch with `fieldInf` and a relaxation length `lInf`, so the wave leaves. Above M 1
the question dissolves: every characteristic points out, so every field is
`zeroGradient` and imposing anything there is information travelling upstream through a
supersonic flow. The inlet is the mirror image — `fixedValue` on U and T with
`zeroGradient` on p while one characteristic still runs back upstream, and the whole
state fixed once none does. HiSA has its own vocabulary for all of this, the
`characteristicFarfield*` family, and a far-field patch is none of inlet, outlet or
wall: flow crosses it both ways over one run, and a name like `farfield` reads as saying
nothing to a role resolver built for ducts, which makes it a no-slip wall 16 chords out.

**The Courant number is acoustic.** The step is Co·h/(|U| + a), not Co·h/|U|. At M 0.84
that is a factor of 2.2 and at M 0.1 a factor of 11, so an incompressible step handed to
a density-based solver diverges in the first few steps and reads like a bad mesh. The
deeper version of the same arithmetic is why implicit or explicit is a cost question:
`rhoCentralFoam`'s step comes from the *smallest* cell in the domain, which on a layered
mesh is the prism layer and not the shock cell — 165 µm against 4.7 mm on the M6, about
92,000 explicit steps against 6,000 implicit pseudo-steps for the same answer.

**`forceCoeffs` flips branch.** An incompressible case has no density field, so the
object is handed `rho rhoInf; rhoInf 1.225;`. A compressible case has one, so `rho rho;`
and the forces come out in newtons. Carrying the incompressible pair across scales every
coefficient by 1/rhoInf — a clean 1.2 in sea-level air, and ρ itself at altitude.
`preflight.py`'s `force_units_diagnosis` reads `0/p`'s dimensions and judges the two
cases in opposite directions, which is the one place in the toolbox where the
compressible/incompressible distinction is already enforced rather than documented.
`Aref` is the other half of that trap and is not derivable on a 3D wing: newtons need no
reference area, and a coefficient divided by a guessed planform is off by exactly that
ratio.

**A field that only exists here.** `alphat`, the turbulent thermal diffusivity, with
`compressible::alphatWallFunction` on the walls. The compressible RAS models read it and
refuse to start without it; the incompressible case has no energy equation for it to
diffuse anything in, so nothing in `case_gen.py` has ever written one.


## Keeping a study 2D

A "2D" case in OpenFOAM is a 3D mesh one cell thick in the third direction with the two
faces normal to it patched `empty`. The pieces that make it actually 2D, all of which
have to agree: one cell in z in `blockMesh` (or a single-layer extrude), a front and a
back patch both of type `empty` in `constant/polyMesh/boundary`, and no z-velocity
anywhere in the setup. `checkMesh` reporting the empty patches and a cell count that is
the 2D count (not multiplied by a z-resolution) is the confirmation; a geometry or mesh
render viewed edge-on confirms it to the eye before any solver time is spent. The common
way it goes wrong is a mesh built with several cells in z, or side patches left as
`patch`/`wall` instead of `empty` -- which runs, slowly, as a thin 3D case and reads as
3D to anyone looking at the result. When the request says 2D, the geometry render is the
cheap place to catch it, not the finished solve.

Two things in the toolbox already know this pairing. `case_gen.py` reads the patch types
off the mesh itself and writes `empty` into every field for every patch the mesh calls
`empty`, so the disagreement has no way to arise; `preflight.py`'s `empty` check reads the
mesh -- or the `blockMeshDict`, when the mesh has not been built -- against every field in
`0/` and says which file disagrees with which.

For an outline that is neither a template nor a star-shaped body, gmsh makes the same
kind of mesh in one pass, and the recipe is short: a plane face from the outline, meshed
in quads (`Mesh.Algorithm 8`, Blossom full-quad recombination, `setRecombine` on the
face), extruded one cell with `extrude(..., numElements=[1], recombine=True)` so every
quad becomes one hexahedron, a physical group per edge patch on the lateral surfaces and
one for the two z faces, written as msh 2.2 ASCII for `gmshToFoam`, which types every
patch `patch` -- so the walls are retyped `wall` and the z faces `empty` with
`foamDictionary` before anything reads them. Name the physical group where the surface is
created, never by asking afterwards where a face sits in the bounding box: on any L, U or
elbow that labels the wrong end and says nothing. `mesh_look.py` then draws the mesh with
one colour per patch and prints each patch's area, centre and mean normal -- the check
that the shape is the one that was meant and that the inlet is the end it should be.
`checkMesh`'s `hexahedra:` equal to its `cells:` is
the all-hex confirmation. A geometry is authored whole and looked at, which is a
different kind of task from the ladder above: its rungs are physics that a reduced case
can answer one at a time, while a shape is right or wrong as a picture and a few numbers.

Two more gotchas belong next to that recipe, both found the hard way -- run to
failure on the real instance, not read off documentation -- and both baked into
`toolbox/templates/duct2d.py` and `toolbox/templates/body_in_box.py`, which run the
whole recipe end to end rather than describe it. First: every OpenFOAM utility, not
just solvers, constructs a `Foam::Time` before it touches anything, so `gmshToFoam`
run in a directory that has nothing but a `.msh` in it fails "cannot find file
.../system/controlDict"; there is no mesh-only exemption. A minimal `controlDict`
has to exist before `gmshToFoam` runs, not after -- and `checkMesh` asks for more
than that: it builds an `fvMesh`, not just a `polyMesh` (its non-orthogonality and
skewness metrics are computed with the interpolation weights `fvSchemes` sets), so it
fails on a missing `system/fvSchemes` even once `gmshToFoam` has already succeeded on
`controlDict` alone; `fvSolution` follows for free since nothing at this stage reads
it. All three are stubs, not a real case -- enough to parse, nothing solved. Second:
`constant/polyMesh/boundary` is a bare list, not a named dictionary, so
`foamDictionary` addresses the whole thing as one pseudo-entry it calls `entry0` --
`foamDictionary constant/polyMesh/boundary -entry wall_bottom.type -set wall` fails
with "not found in dictionary", and the patch has to be reached through that wrapper,
`-entry entry0.wall_bottom.type -set wall`.

## Files the person sends up, and PDFs in particular

A hosted session's uploads land in the study's own `uploads/` directory, and the
person's message names each path when it arrives. A PDF is worth a special word
because its raw bytes read as noise: by the time the message arrives, the service
has already unpacked it into a directory named after the file, holding one PNG per
page named `page-01.png`, `page-02.png` (two digits, a dash) and the text layer as
`text.md` with per-page headings. `read_file` on one of those PNGs returns the page
as a picture, so a drawing, a title block or a plot can be looked at directly; the
message's own note names the exact files. When a name does not answer, `ls` the
directory rather than guessing variants -- the one time this went wrong, a session
guessed `page_1.png` for `page-01.png` and then spent ten minutes on the road below.

The road below: the workspace has no route to the internet. `pip install`, `apt
install`, `git clone` and every other fetch hang or fail there by design, always,
and nothing is gained by waiting on one or retrying. What the image ships is what
there is -- and it ships a lot (OpenFOAM v2512, cfMesh, HiSA, ParaView's pvpython,
Python with numpy and pyvista, and `pdftoppm`/`pdftotext` from poppler for
re-rendering a drawing at higher resolution than the unpacked 2400 px when small
dimension text needs it: `pdftoppm -r 300 -png plan.pdf out`). If a tool truly is
not there, the honest move is to say so and work with what is, the way any solve
here already does.
