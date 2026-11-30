# Adding a validation case

Each case replicates one published experiment and compares against its measured numbers.
`cases/driver-seegmiller-step/` is the worked example; copy its shape.

**The reference comes from a source you opened in this session.** Download the data file,
or read the table or figure, and put the URL, what it is, and how the numbers were
obtained in `case.json` (`reference.how`). `primary_read` is true only if the paper
itself was read. A number from memory, or from a search-result summary, is not a
reference: if the source cannot be opened, drop the case and take another. A figure may
be digitised when the source offers no table; say so and state the reading error. A
correlation the authors fitted to their own measurements is `kind: "correlation"`; use
`"experiment"` only when the rows in `reference/` are measured points. A reference that is
DNS or another solver is `"simulation"` and an analytic one is `"exact"`: neither counts
as an experiment.

**Check the normalisation before the run**: which length, which velocity, which density.
Read it from the source, and write it in the CSV header.

**The setup is fixed before the comparison is seen.** Choose the geometry, the inflow, the
turbulence model and its inputs from the experiment's description and standard practice,
then run. Changing the model, a constant, an inlet value or the list of compared points
*because of* the error is tuning and is not allowed. Fixing a real setup mistake (wrong
units, wrong boundary, an unconverged or too-coarse solve) is fine, and is said so.

**Grids.** At least two, preferably three, on the headline quantity; the finest is what is
graded. Check residuals, mass balance, `checkMesh`, y+ where it matters, and for a
transient case that the averaging window is long enough.

**Report what came out.** `error_pct` as computed, whatever it is. `difference` says
where the gap comes from only as far as the runs show it; otherwise "not established".
A case whose comparison is invalid (not the same experiment) is deleted, not published.
A valid comparison that disagrees is kept.

**House style** for every string: plain sentences, no em dashes, no hype. `summary` leads
with the measured agreement.

**Running.** `PYTHONUTF8=1 MODAL_PROFILE=inviscid python run.py <slug> --cores 8` solves on Modal in the
workspace image (OpenFOAM v2512, HiSA at /opt/hisa, gmsh, numpy, scipy, the toolbox at
$TOOLBOX) and grades. Use `--cores 2/4/8/16`. `--local` uses Docker on this machine: smoke
tests of a minute or two on 2 cores only, the machine is shared. `out/` is committed, so
it holds small CSVs and meta.json, not fields.

**MPI on Modal scales badly** (measured 2026-12-01: 40k cells, k-omega SST, 8 ranks,
0.053 s per iteration, about what two cores give). Below roughly 300k cells, run serial or
on 2 ranks and put the grids or Reynolds numbers side by side as concurrent processes in
one run.sh (copy the case directory per run; `fk.solve(..., parallel=False)`). Keep MPI
for 3D.

Graders are run by the test suite on Python 3.10 to 3.13 with numpy and matplotlib only: no scipy, and no f-string that reuses its own quote character inside braces.
