# What is on this instance

Facts about the sandbox you are in, so nothing here has to be rediscovered by trying
it. Like everything in the toolbox this is a description, not an instruction.

## The network is sealed

There is no outbound network. `pip install` and `apt-get install` cannot reach an index
and will fail — fast, on purpose, with a pointer back here — so reaching for a package is
a dead end, not a slow success. Everything below is already installed. If something you
want is genuinely not here, it is a constraint to work within, not to install around.

## Python (`python3`)

One interpreter, and `python3` in a shell is it — the one the renderers use. Installed:

- **numpy**, **matplotlib**, **pandas**
- **pyvista** with **vtk-osmesa** — headless rendering through OSMesa
  (`PYOPENGL_PLATFORM=osmesa` is already set). `pyvista.OpenFOAMReader` reads a `<case>.foam`;
  when it chokes on a `0/` field that is a `$variable`, a `flowVelocity`/`Tinf` symbol or an
  `#includeEtc`, `render.py` falls back to `foamToVTK` — reach for `render.py` before writing
  pyvista by hand.
- **imageio** with the ffmpeg plugin, and a system **ffmpeg**/**ffprobe** — so frames can be
  turned into a `.gif`/`.mp4`/`.webp` *on this instance*, not only on your machine. `encode.py`
  does exactly that from a `*_frames/` directory, so a finished animation need not be hand-written.

- **gmsh** (the Python module, `import gmsh`) — the OpenCASCADE geometry kernel and the mesher
  in one: `gmsh.model.occ` builds boxes, cylinders, spheres, cones, booleans, fillets, imports
  STEP, and meshes the result body-fitted; `gmshToFoam` turns the `.msh` into a polyMesh, and
  types every patch `patch`, so walls are retyped afterwards with `foamDictionary` or
  `createPatch`. The same kernel builds a *planar* face from 2D primitives, meshes it in quads
  and extrudes it one cell thick into hexahedra with the two z faces typed `empty`, which is
  how a plane case is meshed here. Name a physical group per surface as you build it and the
  patch names come out of the geometry rather than out of where a face happens to sit.
- **ipykernel** and **jupyter_client** — an IPython kernel and the client that talks to
  one. This is what the `cad` tool's desk works in: a kernel started in the case
  directory that stays up for a run, so a B-rep costs a minute once instead of once per
  question asked of it, and so a figure a cell draws comes back as the picture rather
  than as a filename somebody had to remember to save. Nothing needs to be arranged to
  use them from a shell either: `python3 -m ipykernel` is here, and `jupyter_client`'s
  `KernelManager` starts the `python3` kernel spec.
- **build123d** — parametric CAD in readable Python on the same OpenCASCADE kernel (via OCP
  8.0.1.1.0, which binds OCCT 8 and renamed names that OCP 7.x code uses, such as
  `TopoDS.Edge_s` and `TopTools_ListOfShape`: the renames are listed in `b123d_api.md`):
  `Cylinder(5, 40) - Cylinder(4, 40)` is a penne, `export_step(part, "body.step")` writes the
  B-rep gmsh imports with `merge`/`importShapes` and meshes. This is the editable layer: a
  solid as a short script, and STEP as the file any CAD program opens.
- `mesh_look.py` in the toolbox draws any meshed case with one colour per patch and prints
  its cells, bounds, patch areas and normals and checkMesh's verdict — the fastest way to
  see whether a mesh is the shape that was meant and whether the inlet is the end you think.
- `templates/` in the toolbox holds working scripts, not snippets: `duct2d.py` (a
  closed planar outline meshed in quads, extruded one cell into hexahedra, converted with
  `gmshToFoam` and retyped), `body_in_box.py` (an OCC primitive cut out of a flow box,
  meshed body-fitted with tetrahedra, converted and retyped), `free_surface.py` (a
  two-phase VOF dam break: a tank, a water column set by `setFields` as geometry, an open
  top, and a complete `interFoam` case -- `p_rgh`, `constant/g`, two phases with their own
  `rho`/`nu` and `sigma`, `maxAlphaCo` as well as `maxCo`), `rotating.py` (a frozen-rotor
  MRF bladed mixer: two cell zones from two physical volumes, a complete `simpleFoam` case
  with `constant/MRFProperties`, `omega` in rad/s against an editable rpm and the 9.5493
  between them stated in the case and in the output, and the case itself saying that blade
  passing and the unsteady wake are absent rather than small), and `porous.py` (a
  Darcy-Forchheimer slab across a duct: `d` and `f` derived from a measured pressure-drop
  curve by a Forchheimer plot, or from a particle size and a void fraction by Ergun, with
  the arithmetic and the residual written into `constant/porosityProperties`, run by
  `porousSimpleFoam`), and `thermal_stress.py` (a constrained steel bar conducting heat
  across itself, written as a complete `solidDisplacementFoam` case with
  `thermalStress yes`, `constant/mechanicalProperties` and `constant/thermalProperties`:
  the stress analysis solver OpenFOAM has shipped all along and nothing here used, whose
  one distribution tutorial has the thermal half switched off. Its T field is a
  temperature **rise**, because the solver subtracts no reference temperature and an
  ambient 300 in that field asks for the stress of a 300 K rise), and `viv_cylinder.py`
  (a cylinder on a spring in cross-flow, written as the two `pimpleFoam` cases the study
  is: one with the body bolted still for the Strouhal number and one on
  `dynamicMotionSolverFvMesh` + `sixDoFRigidBodyMotion` with zero structural damping,
  sharing the O-grid `blockMeshDict` of the graded 2026-09-12 run. Releasing is a second
  run and not a flag, because the motion solver reads its constraints once at start-up,
  and the released case ships tightly coupled -- `moveMeshOuterCorrectors yes` with
  `accelerationRelaxation 1.0` -- because the cheaper scheme held a limit cycle 13% too
  wide and only the energy audit saw it), `evaluate_steady.py` (a cambered section over
  a ground plane, which is the build script of a parametric round: its section comes
  from a `design_constants.py` the caller writes beside it rather than from numbers
  edited at the top, and `--write-round DIR` lays the round out with a sample hooks.py
  and `goal.lock.json`), and `mhd_hartmann.py` (Hartmann flow: a conducting liquid in a
  duct across a magnetic field, as a complete `mhdFoam` case, meshed by `blockMesh`.
  `mu` in its `constant/transportProperties` is the magnetic **permeability** in H/m,
  not a dynamic viscosity, and the case does not start without a `0/pB`. Its answer is
  closed form: `u/u_c = (cosh Ha - cosh(Ha y/L))/(cosh Ha - 1)`). All but `duct2d.py`
  and `body_in_box.py` have dictionaries that are the real ones rather than stubs for
  the mesh tools, and every one of them runs `checkMesh` and ends with a `mesh_look.py`
  call. Copy one into a case directory, edit the two numbers marked at the top, and run
  it -- the whole 2D, 3D, two-phase, rotating, porous, thermal-stress, moving-body,
  parametric or MHD recipe, gotchas
  included, rather than a page to reconstruct from memory.
- `lbm.py` and `sph.py` in the toolbox are solvers, and the only two here that are not
  OpenFOAM applications: a D2Q9 two-relaxation-time lattice Boltzmann and a 2D weakly
  compressible SPH, both in numpy, which is already installed. They are in the toolbox
  and not in the image on purpose -- the toolbox is copied into `/work/.toolbox` at
  session start, so they travel with the package and cost the image nothing. Neither has
  a turbulence model, both are explicit and second order, and what each was measured
  against is in `benchmarks/lbm/` and `benchmarks/sph/`. `advise.py` lists them beside
  the image's applications for the class of case it reads. `cht_wall.py` is the newest and the one with no solved result yet: a two-region conjugate wall, two `blockMesh` blocks carrying the cell-zone names `fluid` and `solid`, `splitMeshRegions -cellZones -overwrite`, `checkMesh -allRegions` and a picture per region, with the per-region properties copied off `$FOAM_TUTORIALS` rather than invented and the exact series-conduction answer printed for whatever runs it.

Also installed, as build123d's dependencies (the image build checks both import): **scipy** 1.18 and
**scikit-learn** 1.9. Not installed: **shapely**, **PyMuPDF/`fitz`**. For PDFs use the poppler tools below,
not `fitz`.

## OpenFOAM dictionaries

Hand-written dictionaries can start directly with `FoamFile`; the large decorative
OpenFOAM C++ banner above it is optional. A partial decorative banner is not harmless:
if its opening `/*...` is copied without the matching closing line, OpenFOAM reads the
dictionary as a comment and reports that the `FoamFile` token is missing. Omit the
banner unless copying a complete known-good file.

## Binaries on PATH

- **OpenFOAM 2512** (ESI): the classic solver and utility names — `blockMesh`,
  `snappyHexMesh`, `simpleFoam`, `pimpleFoam`, `interFoam`, `foamToVTK`, `checkMesh`,
  `decomposePar`, `reconstructPar`, `postProcess`, … cfMesh's executables are here too.
- **HiSA** — implicit density-based shock-capturing solver, on PATH with no exports; see
  `hisa_env.py` and its ONERA M6 example case.
- **SU2 8.6** (`SU2_CFD`, and `SU2_CFD_AD` for the discrete adjoint; `SU2_DEF`,
  `SU2_DOT_AD`, `SU2_SOL`, `SU2_GEO`) — a second CFD code, strongest on compressible
  external aerodynamics and on shape sensitivities: the discrete adjoint gives the
  gradient of drag or lift with respect to every surface node in one extra solve.
  Runs in parallel with the same `mpirun` (`mpirun -np 4 SU2_CFD case.cfg`).
  `discrete_adjoint.py -f case.cfg -n 4` runs the primal, the adjoint and `SU2_DOT_AD`
  in one go and writes the sensitivities; the projection step needs `DEFINITION_DV` in
  the config, and without `-n` it runs on one rank. `shape_optimization.py` is on PATH
  too, and the scipy optimisers it calls (SLSQP, CG, BFGS, Powell) are installed. The Python drivers find the
  binaries through `SU2_RUN`, which Python sets for itself (`/opt/su2/bin`), and
  `import SU2` works from any script. A working case:
  `/opt/su2/examples/quickstart/` (inviscid NACA 0012, config and mesh). SU2 reads its
  own `.su2` mesh format and CGNS; gmsh writes `.su2` (`gmsh.write("mesh.su2")`).
- **CalculiX 2.21** (`ccx`) — finite elements for structures and heat: static, frequency,
  buckling and transient analyses, linear and nonlinear materials, steady and transient
  heat conduction. Input is an Abaqus-style `.inp` deck (`ccx job` reads `job.inp`),
  results go to `job.dat` (`*NODE PRINT`, `*EL PRINT`) and `job.frd`. gmsh writes `.inp`
  (`gmsh.write("part.inp")`), so a solid meshed for OpenFOAM can be meshed again for
  CalculiX from the same geometry. There is no `cgx` (its GUI).
- **gmsh** — geometry and meshing.
- **poppler-utils**: **`pdftoppm`** (PDF page → image, `-r` for DPI) and **`pdftotext`**.
  This is the PDF path; there is no `fitz`.
- **mpirun** (OpenMPI) — parallel solves work as root out of the box
  (`OMPI_ALLOW_RUN_AS_ROOT` and `PMIX_MCA_gds=hash` are set for you; no `--allow-run-as-root`
  needed, and PMIx will not fail to enumerate interfaces under the sealed network).

## Where compute runs

The image runs as **root**. Long work belongs in a **job** (`job_start`), which is detached
and survives; a synchronous `bash` command that runs past ~150 s is cut off at the edge, so
mesh, solve and `reconstructPar` on a real case belong in a job, not a foreground exec.
Do not redirect a job's stdout or stderr (`> log.*`, `2>&1`, `| tee`): the job already
captures both, and `job_start` will refuse a redirected command.

See `README.md` for the scripts that already do the common jobs (rendering, animation,
geometry views, case generation, digests) — most of what gets written by hand is in there.

## The three scripts every study reaches for

Their flags, so the first call is the real one (two studies in a row spent a round trip
on `render.py --help` before rendering anything):

- `python3 /work/.toolbox/render.py <case> [--scene all|mesh|fields] [--fields U p vorticity]
  [--time T] [--normal z] [--zoom F | --bounds xmin xmax ymin ymax zmin zmax] [--contours N]
  [--diff OTHER_CASE] [--out DIR]`
  — fixed-camera PNGs of the mesh cut and field slices; `--out` defaults to `<case>/renders`;
  without `--time` the latest time is drawn. `--contours N` adds N iso-contour lines over a
  field slice. `--diff OTHER_CASE` draws the field for both runs on one colour scale and one
  camera plus their difference, and refuses two runs that are not over the same domain.
- `python3 /work/.toolbox/mesh_look.py [<case>] [--out look.png] [--json measured.json]
  [--no-check]` — one captioned picture of a mesh plus its measured bounds, cell count and
  patch table; runs `checkMesh` unless told not to. A relative `--out` (and `--json`) is
  relative to the directory you run it from, as for every script here — not to the case —
  and without `--out` the picture is `<case>/look.png`; the report's `picture:` line is the
  absolute path it wrote.
- `python3 /work/.toolbox/results.py <case> [--preset NAME | --list] [--time latest|first|T]
  [--normal z] [--out DIR]` — the preset picture and plot set and a `results.md` from a
  finished case; `--out` defaults to `<case>/results`.

A decomposed run's time steps live in `processorN/` (or `processors<N>/` with the collated
handler) until `reconstructPar` puts them together; `reconstructPar -latestTime` reconstructs
one time, and a series (an animation) needs `reconstructPar` without it, or `-time 'a:b'`.

## A parametric study: the files two scripts agree on

`parametric.py` builds, meshes, dresses, solves and scores one candidate; `score.py`
writes its `metrics.json` and nothing else does. They meet on three files, and the
keys below are the whole of what they read (`templates/evaluate_steady.py --write-round
DIR` writes a sample of each):

- `CANDIDATE_DIR/design_constants.py` -- the caller's numbers, one `NAME = <number>` per
  line. The round's `build.py` begins with `from design_constants import *`; a `build.py`
  without that line is refused.
- `ROUND_DIR/hooks.py` (optional) -- `def case_args() -> list[str]` and imports, nothing
  else; the flags it returns go to `case_gen.py` after the lock's and may not repeat one
  of them.
- `goal.lock.json` -- harness-owned, written once: `solver` (default `simpleFoam`);
  `case_gen_args` (a list of `case_gen.py` flags: the physics); `body_patch` (where
  forces are taken, passed as `--body`); `fidelity: {ranks, iters, window, cells: {min,
  max}, yplus: {min, max}, reference}` (`iters` becomes `--iterations`, or `--end-time`
  under `--study transient`; `window` is the tail fraction the coefficients are averaged
  over, default 0.2; either side of a band may be left out; `reference` is a tag copied
  through); `trim` (optional: `{variable, metric, target, tol, max_solves}`, the
  fixed-lift secant over one design constant); `cases` and `derived` (optional: several
  solves off one mesh, and arithmetic over their metrics, see below);
  `template_version` (copied through).

`metrics.json` carries, always: `label` (`ok`, `mesh`, `diverged`, `timeout`,
`unconverged`, `yplus`, `cells`), `detail`, `fidelity`, `template_version`,
`build_sha256`, `case_args`, `trim` (or null), `metrics` (`Cd`, `Cl`, `CmPitch` as
tail means, and `dp` when the case was dressed with `--dp`), `window` (rows averaged),
`converged`, `residual_shape`, `yplus` (`{min, max}` or null), `cells`, `wall_seconds`,
`versions` (`foam`, `gmsh`, `build123d`).

### A pressure drop, and several cases off one mesh

An internal flow is judged by its pressure drop, which is not a force on a body and so
is in none of the files above. `case_gen.py --dp` writes the two function objects it is
-- `surfaceFieldValue`, `areaAverage` of `p`, on the first inlet and the first outlet,
at every iteration, into `postProcessing/pInlet/` and `postProcessing/pOutlet/` -- and
`score.py` reports `dp = p_inlet - p_outlet` as the mean over the same
`fidelity.window` tail the coefficients use, formed per time step and not as the
difference of two tail means. `p` is the solver's own field, so on `simpleFoam` the drop
is kinematic (m²/s²); pascals are ρ times it, and a ratio of two drops is neither.

Some questions are two solves of one geometry: a valve's diodicity is the reverse drop
over the forward drop, at the same flow rate, on the same grid. The lock says so:

- `cases` -- `[{"name": "forward", "case_gen_args": ["--inlet", "west", "--outlet",
  "east"]}, {"name": "reverse", "case_gen_args": ["--inlet", "east", "--outlet",
  "west"]}]`. `parametric.py --mode solve` builds and meshes **once** in the candidate
  directory, then runs `case_gen.py` and the solver per case in `CANDIDATE_DIR/<name>/`
  with `constant/polyMesh` copied in, so the directions cannot differ by a mesh. A
  case's flags go after the lock's `case_gen_args` and before `hooks.case_args()`, and
  may not repeat a flag either of those sets: the patch flags append, so a repeat would
  be two inlets rather than a swapped one, and it is refused before anything runs.
  `--mode mesh` ignores `cases`: a probe meshes once and there is nothing per-case
  about it. A lock cannot have both `cases` and a `trim`.
- `derived` -- `{"diodicity": "reverse.dp / forward.dp"}`. Arithmetic over metric names
  and numbers: `+ - * /`, parentheses, nothing else. It is checked as a syntax tree and
  refused otherwise, because the lock is data and an objective is not a place to run
  code. A derived metric whose inputs are missing, or that divides by zero, is left out
  rather than written.

`score.py` then writes ONE `metrics.json` for the candidate: `metrics` carries each
case's numbers namespaced (`forward.dp`, `reverse.Cd`) plus the derived ones, `cases`
carries each case's own `label`, `detail`, `window`, `converged` and `case_args`, and
the candidate's `label` is the **worst** of its cases' and its mesh's (`mesh`,
`diverged`, `timeout`, `unconverged`, `yplus`, `cells`, `ok`, worst first), so a
diverged reverse solve is never averaged away by a converged forward one.
