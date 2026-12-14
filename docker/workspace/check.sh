#!/bin/bash
# What the image promises, each checked by doing it. Run as the last build step.
# $1..$3 are the gmsh, build123d and OCP versions the build pinned.
# $4..$7 are numpy, matplotlib, pandas and pyvista. Each of those four may be
# empty, which means the build did not pin it: the version is still printed, and
# only a non-empty one is asserted. That is how the pins were established in the
# first place -- a build that printed them, on a pull request, which publishes
# nothing.
set -eo pipefail
GMSH_VERSION="$1"
BUILD123D_VERSION="$2"
OCP_VERSION="$3"
NUMPY_VERSION="${4-}"
MATPLOTLIB_VERSION="${5-}"
PANDAS_VERSION="${6-}"
PYVISTA_VERSION="${7-}"
SHIM=/usr/local/lib/libfoamnotadmin.so
source /etc/foamd/shellinit.sh  # before -u: OpenFOAM's bashrc reads unset variables
set -u

echo "== OpenFOAM and HiSA"
test "$WM_PROJECT_VERSION" = v2512
blockMesh -help > /dev/null
hisa -help > /dev/null 2>&1

echo "== shell init: the helpers reach a child bash, a script and a login shell"
env -i PATH="$PATH" bash -c 'test "$(bash -c "type -t restore0Dir" 2>/dev/null)" != function' \
    || { echo "control failed: a bare child already had the helpers"; exit 1; }
test "$(env -i PATH="$PATH" BASH_ENV=/etc/foamd/shellinit.sh bash -c 'type -t restore0Dir')" = function
printf '#!/bin/bash\ntype -t runApplication\n' > /tmp/gate.sh
test "$(env -i PATH="$PATH" BASH_ENV=/etc/foamd/shellinit.sh bash /tmp/gate.sh)" = function
test "$(env -i PATH="$PATH" bash -lc 'type -t runParallel')" = function

echo "== the #codeStream shim: loads silently, and is what lets root compile"
nm -D "$SHIM" | grep " T _ZN4Foam15isAdministratorEv" > /dev/null
nm -D "$FOAM_LIBBIN/libOpenFOAM.so" | grep " T _ZN4Foam15isAdministratorEv" > /dev/null
test -z "$(LD_PRELOAD=$SHIM /bin/echo probe 2>&1 >/dev/null)"
test -z "$(LD_PRELOAD=$SHIM python3 -V 2>&1 >/dev/null)"
rm -rf /tmp/gate-case && cp -r "$FOAM_TUTORIALS/basic/potentialFoam/cylinder" /tmp/gate-case && cd /tmp/gate-case
if blockMesh > bare.log 2>&1; then echo "the root guard did not fire without the shim"; exit 1; fi
grep -q administrator bare.log
rm -rf constant/polyMesh dynamicCode
LD_PRELOAD=$SHIM blockMesh > shim.log 2>&1
test -s constant/polyMesh/points
cd / && rm -rf /tmp/gate-case

echo "== one gmsh, with OpenCASCADE, CLI and module the same build"
cli="$(gmsh -info 2>&1 | sed -n 's/^Version *: *//p' | head -1)"
mod="$(python3 -c 'import gmsh; print(gmsh.GMSH_API_VERSION)')"
test "$cli" = "$GMSH_VERSION" && test "$mod" = "$GMSH_VERSION"
gmsh -info | grep OpenCASCADE > /dev/null
! dpkg -s gmsh > /dev/null 2>&1

echo "== CAD: the pinned build123d and OCP, a solid built, exported, re-imported, meshed"
python3 - "$BUILD123D_VERSION" "$OCP_VERSION" <<'PY'
import sys
from importlib.metadata import version

import gmsh
import build123d
from build123d import Cylinder, export_step

# The versions, not just that an import worked: `build123d>=0.9` floated to 0.13.0 and
# took the CAD desk's patch export with it, and OCP is the half that actually broke.
# b123d_api.md names the build123d version, so a bump here is a bump there.
assert build123d.__version__ == sys.argv[1], f"build123d {build123d.__version__}"
assert version("cadquery-ocp-novtk") == sys.argv[2], version("cadquery-ocp-novtk")
export_step(Cylinder(5, 40) - Cylinder(4, 40), "/tmp/gate.step")
gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
shapes = gmsh.model.occ.importShapes("/tmp/gate.step"); gmsh.model.occ.synchronize()
gmsh.model.mesh.generate(3)
tets = len(gmsh.model.mesh.getElementsByType(4)[0]); gmsh.finalize()
assert [s for s in shapes if s[0] == 3] and tets > 100, "no solid, or no tetrahedra"
print("cad ok:", tets, "tets")
PY

echo "== the Python stack: what it resolved, and the pins if there are any"
python3 - "$NUMPY_VERSION" "$MATPLOTLIB_VERSION" "$PANDAS_VERSION" "$PYVISTA_VERSION" <<'PY'
import sys
from importlib.metadata import version

# Printed in a form that can be pasted straight into the Dockerfile args, because
# the point of the unpinned build is to tell a human what to pin.
wanted = dict(zip(("numpy", "matplotlib", "pandas", "pyvista"), sys.argv[1:]))
wrong = []
for name, pin in wanted.items():
    got = version(name)
    print(f"{name.upper()}_VERSION={got}" + ("" if pin else " (not pinned)"))
    if pin and got != pin:
        wrong.append(f"{name}: asked for {pin}, got {got}")
vtk = version("vtk-osmesa")
print(f"vtk-osmesa={vtk}")
# Not pinned here: build123d brings them. ENVIRONMENT.md and the system prompt tell the
# agent both are installed (scipy's optimisers are what SU2's shape_optimization.py
# runs on), so a build123d that stopped bringing either fails here, not in a study.
if wrong:
    raise SystemExit("the pins and the image disagree: " + "; ".join(wrong))
import scipy.optimize, sklearn
print(f"scipy={version('scipy')} scikit-learn={version('scikit-learn')}")
found = scipy.optimize.minimize(lambda x: (x[0] - 3) ** 2, [0.0]).x[0]
assert abs(found - 3) < 1e-4, f"scipy.optimize.minimize found {found}, not 3"
PY

echo "== renders and animations, offline"
python3 - <<'PY'
import numpy, pyvista
pyvista.OFF_SCREEN = True
plotter = pyvista.Plotter(off_screen=True, window_size=(64, 64))
plotter.add_mesh(pyvista.Sphere()); image = plotter.screenshot(return_img=True); plotter.close()
assert image.std() > 0, "the render is blank"
import imageio.v2 as iio
frames = [(numpy.arange(64 * 64 * 3).reshape(64, 64, 3) // (i + 1) % 255).astype("uint8") for i in range(6)]
iio.mimwrite("/tmp/gate.gif", frames, fps=8, loop=0); iio.mimwrite("/tmp/gate.mp4", frames, fps=8)
assert open("/tmp/gate.gif", "rb").read(6) in (b"GIF87a", b"GIF89a")
assert open("/tmp/gate.mp4", "rb").read(8)[4:] == b"ftyp"
print("render and encoders ok")
PY
ffmpeg -version > /dev/null && ffprobe -version > /dev/null
command -v pdftoppm pdftotext > /dev/null

echo "== the kernel runs a cell"
python3 - <<'PY'
from jupyter_client.manager import KernelManager
out = []
km = KernelManager(kernel_name="python3"); km.start_kernel(extra_arguments=["--HistoryManager.enabled=False"])
kc = km.client(); kc.start_channels(); kc.wait_for_ready(timeout=60)
kc.execute_interactive("print(6 * 7)", timeout=60, output_hook=out.append)
kc.stop_channels(); km.shutdown_kernel(now=True)
text = "".join(m["content"].get("text", "") for m in out if m["msg_type"] == "stream")
assert text.strip() == "42", repr(text)
print("kernel ok")
PY

# --- stress analysis: nothing installed, so what is gated is that it is really here ---
# `solidDisplacementFoam` is a standard ESI solver and has been in this image since the
# first build; the base is a full distribution. Nothing in this repository had ever
# named it, so "the image ships a solid-mechanics solver" was an assumption, and the
# gate makes it a measurement. `-help` alone would not: the thermal half of this solver
# has no worked example in the distribution (its one tutorial, plateHole, ships
# `thermalStress no`), so what is exercised here is the path a user's case takes.
#
# The case is the constrained bar of benchmarks/thermal_stress/README.md, where the
# answer is exact: a bar held between frictionless rigid ends, resting on a
# frictionless floor, free on top. With ex_xx = 0, sigma_yy = 0 and ex_zz = 0 put into
# the solver's own constitutive law, sigma is diag(s, 0, s) with s = -E*alpha*T, so
# the solver's own `Max sigmaEq` line -- sqrt(1.5*magSqr(dev(sigma))) -- is exactly
# |s|. One number per run, no field parsing, and the two runs are 43% apart, so the
# `planeStress` switch cannot be read the wrong way round and pass. T is written as a
# RISE: this solver subtracts no reference temperature anywhere, so the stress-free
# state of the body is T = 0.
#
# That `Max sigmaEq` reports the HOT FACE's value and not the hottest cell's is
# measured rather than reasoned. T is linear across this bar, so the hottest cell
# centre sits half a cell above the hot face and carries 2.5% less of it on 20 cells;
# the first version of this gate was rewritten around that, on the reasoning that a
# maximum over cells cannot see a boundary value, and the image job then printed
# 220.0000 MPa against an exact 220.0000 MPa (0.00%) for both plane states
# (run 44689824346). `Foam::max` of a GeometricField ranges over its boundary field
# too, and T on the hot patch is a `fixedValue`. So the linear T stays: it is the case
# in which `grad(3*K*alpha*T)` is non-zero in every interior cell and is cancelled by
# the gradient of `div(sigmaD)`, rather than one where the whole load arrives through
# `tractionDisplacement`'s boundary term, and it costs the gate nothing to run it.
echo "== stress analysis: solidDisplacementFoam, on a thermal stress it gets exactly"
solidDisplacementFoam -help > /dev/null 2>&1
solidEquilibriumDisplacementFoam -help > /dev/null 2>&1
PLATE_HOLE="$FOAM_TUTORIALS/stressAnalysis/solidDisplacementFoam/plateHole"
test -d "$PLATE_HOLE"
grep -qE '^thermalStress\s+no;' "$PLATE_HOLE/constant/thermalProperties"
rm -rf /tmp/gate-stress && mkdir -p /tmp/gate-stress/base/{0,constant,system}
cd /tmp/gate-stress/base
cat > system/blockMeshDict <<'FOAM'
FoamFile { version 2.0; format ascii; class dictionary; object blockMeshDict; }
convertToMeters 1;
vertices
(
    (0 0 0) (0.04 0 0) (0.04 0.02 0) (0 0.02 0)
    (0 0 0.001) (0.04 0 0.001) (0.04 0.02 0.001) (0 0.02 0.001)
);
blocks ( hex (0 1 2 3 4 5 6 7) (40 20 1) simpleGrading (1 1 1) );
boundary
(
    end_left     { type symmetryPlane; faces ((0 4 7 3)); }
    end_right    { type symmetryPlane; faces ((1 2 6 5)); }
    hot          { type wall;          faces ((0 1 5 4)); }
    cold         { type wall;          faces ((3 7 6 2)); }
    frontAndBack { type empty;         faces ((0 3 2 1) (4 5 6 7)); }
);
FOAM
cat > 0/D <<'FOAM'
FoamFile { version 2.0; format ascii; class volVectorField; object D; }
dimensions [0 1 0 0 0 0 0];
internalField uniform (0 0 0);
boundaryField
{
    end_left  { type symmetryPlane; }
    end_right { type symmetryPlane; }
    hot       { type fixedValue; value uniform (0 0 0); }
    cold      { type tractionDisplacement; traction uniform (0 0 0);
                pressure uniform 0; value uniform (0 0 0); }
    frontAndBack { type empty; }
}
FOAM
cat > 0/T <<'FOAM'
FoamFile { version 2.0; format ascii; class volScalarField; object T; }
dimensions [0 0 0 1 0 0 0];
internalField uniform 0;
boundaryField
{
    end_left  { type symmetryPlane; }
    end_right { type symmetryPlane; }
    hot       { type fixedValue; value uniform 100; }
    cold      { type fixedValue; value uniform 0; }
    frontAndBack { type empty; }
}
FOAM
cat > constant/thermalProperties <<'FOAM'
FoamFile { version 2.0; format ascii; class dictionary; object thermalProperties; }
C     { type uniform; value 434; }
k     { type uniform; value 60.5; }
alpha { type uniform; value 1.1e-05; }
thermalStress yes;
FOAM
cat > system/controlDict <<'FOAM'
FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }
application solidDisplacementFoam;
startFrom startTime; startTime 0; stopAt endTime; endTime 60; deltaT 2;
writeControl timeStep; writeInterval 30; purgeWrite 0;
writeFormat ascii; writePrecision 10; writeCompression off;
timeFormat general; timePrecision 6; runTimeModifiable true;
FOAM
cat > system/fvSchemes <<'FOAM'
FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }
d2dt2Schemes { default steadyState; }
ddtSchemes   { default Euler; }
gradSchemes  { default leastSquares; grad(D) leastSquares; grad(T) leastSquares; }
divSchemes   { default none; div(sigmaD) Gauss linear; }
laplacianSchemes { default none; laplacian(DD,D) Gauss linear corrected;
                   laplacian(DT,T) Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default none; }
FOAM
cat > system/fvSolution <<'FOAM'
FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
solvers { "(D|T)" { solver GAMG; tolerance 1e-10; relTol 0;
                    smoother GaussSeidel; nCellsInCoarsestLevel 20; } }
stressAnalysis { compactNormalStress yes; nCorrectors 3; D 1e-09; }
FOAM
for state in yes no; do
    rm -rf "/tmp/gate-stress/$state"
    cp -r /tmp/gate-stress/base "/tmp/gate-stress/$state"
    cd "/tmp/gate-stress/$state"
    cat > constant/mechanicalProperties <<FOAM
FoamFile { version 2.0; format ascii; class dictionary; object mechanicalProperties; }
rho { type uniform; value 7854; }
nu  { type uniform; value 0.3; }
E   { type uniform; value 2e+11; }
planeStress $state;
FOAM
    LD_PRELOAD=$SHIM blockMesh > log.blockMesh 2>&1
    LD_PRELOAD=$SHIM solidDisplacementFoam > log.solve 2>&1
    grep -q "^End" log.solve
done
python3 - <<'PY'
# E*alpha*dT with the dictionaries' own numbers: 2e11 * 1.1e-5 * 100.
peak = 2.0e11 * 1.1e-05 * 100.0
nu = 0.3
want = {"yes": peak, "no": peak / (1.0 - nu)}
for state, expected in want.items():
    lines = [line for line in open(f"/tmp/gate-stress/{state}/log.solve")
             if "Max sigmaEq" in line]
    assert lines, f"planeStress {state}: the solver printed no `Max sigmaEq` line"
    got = float(lines[-1].split("=")[1])
    error = abs(got - expected) / expected
    label = "plane stress" if state == "yes" else "plane strain"
    assert error < 5e-3, f"{label}: max sigmaEq {got:.6g} Pa against an exact {expected:.6g} Pa ({error:.2%})"
    print(f"thermal stress ok: {label}, max sigmaEq {got / 1e6:.4f} MPa "
          f"against an exact {expected / 1e6:.4f} MPa ({error:.2%})")
# The two states differ by 1/(1-nu) = 1.4286, so neither number can be reached by
# reading the planeStress switch the wrong way round.
assert abs(want["no"] / want["yes"] - 1.0 / (1.0 - nu)) < 1e-12
PY
cd / && rm -rf /tmp/gate-stress
# --- end stress analysis ----------------------------------------------------------

# --- CalculiX ----------------------------------------------------------------------
echo "== CalculiX: a bar in tension, its stretch against F L / (E A)"
# One C3D8 unit cube on rollers, 1000 N on the top face. Linear elements hold a
# uniform stress exactly, so the top's displacement is F L / (E A) to round-off:
# 1000 * 1 / (210000 * 1) = 4.7619e-3.
rm -rf /tmp/gate-ccx && mkdir /tmp/gate-ccx && cd /tmp/gate-ccx
cat > bar.inp <<'INP'
*NODE
1,0,0,0
2,1,0,0
3,1,1,0
4,0,1,0
5,0,0,1
6,1,0,1
7,1,1,1
8,0,1,1
*NSET,NSET=NTOP
5,6,7,8
*ELEMENT,TYPE=C3D8,ELSET=EALL
1,1,2,3,4,5,6,7,8
*MATERIAL,NAME=STEEL
*ELASTIC
210000.,0.3
*SOLID SECTION,ELSET=EALL,MATERIAL=STEEL
*BOUNDARY
1,1,3
2,2,3
3,3,3
4,1,1
4,3,3
*STEP
*STATIC
*CLOAD
5,3,250.
6,3,250.
7,3,250.
8,3,250.
*NODE PRINT,NSET=NTOP
U
*END STEP
INP
# `ccx -v` prints its version and exits non-zero; only the words are read.
ccx_version="$(ccx -v 2>&1 || true)"
grep -q "Version 2.21" <<< "$ccx_version" || { echo "$ccx_version"; exit 1; }
ccx bar > log.ccx 2>&1 || { cat log.ccx; exit 1; }
# ccx finishes "Job finished" past a card it could not read, so a warning is a failure.
if grep -q "WARNING" log.ccx || ! test -s bar.dat; then cat log.ccx; exit 1; fi
python3 - <<'PY'
rows = {}
for line in open("/tmp/gate-ccx/bar.dat"):
    parts = line.split()
    if len(parts) == 4 and parts[0].isdigit():
        rows[int(parts[0])] = float(parts[3])
top = [rows[n] for n in (5, 6, 7, 8)]
exact = 1000.0 / 210000.0
for uz in top:
    assert abs(uz - exact) / exact < 1e-6, f"CalculiX: top uz {uz:.6g} against an exact {exact:.6g}"
print(f"CalculiX ok: top uz {top[0]:.6e} against an exact {exact:.6e}")
PY
cd / && rm -rf /tmp/gate-ccx

# --- SU2 -------------------------------------------------------------------------------
echo "== SU2: one two-rank run on OpenFOAM's mpirun, then its discrete adjoint"
# Run as a hosted command runs: `env -i`, the daemon's fixed PATH, the MPI variables
# the workspace sets, OpenFOAM's bashrc sourced, nothing from this image's ENV. The release zip would run here
# too, as two separate one-rank copies: what tells one two-rank run apart is
# "Establishing MPI communication patterns.", printed by rank 0 only when there is
# more than one rank (CPhysicalGeometry.cpp), and the banner printed once, not once
# per copy.
rm -rf /tmp/gate-su2 && cp -r /opt/su2/examples/quickstart /tmp/gate-su2
env -i PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/root LANG=C.UTF-8 \
    OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 PMIX_MCA_gds=hash \
    bash -c '
source /usr/lib/openfoam/openfoam*/etc/bashrc 2>/dev/null || true  # as the daemon does
set -euo pipefail
cd /tmp/gate-su2
sed -e "s/^ITER=.*/ITER= 5/" -e "s/^OUTPUT_FILES=.*/OUTPUT_FILES= (RESTART)/" inv_NACA0012.cfg > primal.cfg
mpirun -np 2 --oversubscribe SU2_CFD primal.cfg > log.primal 2>&1 || { tail -30 log.primal; exit 1; }
grep -q "Establishing MPI communication patterns." log.primal
test "$(grep -c "Release 8.6.0" log.primal)" = 1
test -s restart_flow.dat
cp restart_flow.dat solution_flow.dat
sed -e "s/^MATH_PROBLEM=.*/MATH_PROBLEM= DISCRETE_ADJOINT/" -e "s/^ITER=.*/ITER= 3/" \
    -e "s/^OUTPUT_FILES=.*/OUTPUT_FILES= (RESTART)/" inv_NACA0012.cfg > adjoint.cfg
mpirun -np 2 --oversubscribe SU2_CFD_AD adjoint.cfg > log.adjoint 2>&1 || { tail -30 log.adjoint; exit 1; }
set -- restart_adj_*.dat; test -s "$1"  # restart_adj_<objective>.dat, non-empty
# The drivers: on PATH, run by their own shebang, and finding SU2_RUN with none set.
test "$(python3 -c "import os; print(os.environ[\"SU2_RUN\"])")" = /opt/su2/bin
discrete_adjoint.py --help > /dev/null
python3 -c "from SU2.run import interface"
'
echo "SU2 ok: two ranks, primal and discrete adjoint, drivers without SU2_RUN set"
rm -rf /tmp/gate-su2

echo "== installs are refused, other pip use passes"
if pip install anything 2> /dev/null; then echo "pip install was not refused"; exit 1; fi
pip --version > /dev/null
rm -rf /root/.cache /root/.ipython /root/.fltk /root/.local
echo "workspace image ok"
