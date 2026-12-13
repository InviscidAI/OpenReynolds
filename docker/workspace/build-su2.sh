#!/bin/bash
# SU2 (github.com/su2code/SU2), built from source into /opt/su2, in a stage of its own
# so the compilers' leftovers stay out of the image.
#
# From source, not the release zip, for two reasons, both measured on the v8.6.0 zip:
#   * the zip's SU2_CFD is static and carries its own MPI, not OpenFOAM's Open MPI, so
#     the `mpirun` on PATH would start N one-rank runs instead of one N-rank run;
#   * the zip has no SU2_CFD_AD, the discrete adjoint that SU2's shape optimisation
#     (discrete_adjoint.py, shape_optimization.py) is built on.
# So: against the system Open MPI (the one OpenFOAM's runParallel uses), with
# automatic differentiation on, which adds SU2_CFD_AD beside SU2_CFD.
set -euo pipefail
TAG=v8.6.0
COMMIT=${SU2_COMMIT:?}
git clone --branch "$TAG" --depth 1 https://github.com/su2code/SU2.git /tmp/su2
cd /tmp/su2
test "$(git rev-parse HEAD)" = "$COMMIT"
# meson.py fetches the pinned submodules (CoDiPack, MeDiPack, meson, ninja) itself.
./meson.py setup build --prefix=/opt/su2 --buildtype=release \
    -Denable-autodiff=true -Dwith-mpi=enabled -Dwith-omp=false -Denable-pywrapper=false
./ninja -C build -j "${SU2_JOBS:-$(nproc)}" install
for b in SU2_CFD SU2_CFD_AD SU2_DEF SU2_DOT_AD SU2_SOL SU2_GEO; do
    test -x "/opt/su2/bin/$b" || { echo "missing /opt/su2/bin/$b"; ls /opt/su2/bin; exit 1; }
done
# Linked against the system Open MPI, and nothing unresolved.
lib="$(ldd /opt/su2/bin/SU2_CFD | awk '/libmpi\.so/ {print $3}')"
test -n "$lib" || { echo "SU2_CFD links no libmpi"; exit 1; }
dpkg -S "$(readlink -f "$lib")" | grep -q openmpi || { echo "SU2_CFD links $lib, not Open MPI's"; exit 1; }
if ldd /opt/su2/bin/SU2_CFD /opt/su2/bin/SU2_CFD_AD | grep "not found"; then exit 1; fi
# A working case to start from, as HiSA keeps ONERA M6: the inviscid NACA 0012 from
# SU2's own QuickStart (config and its 10k-element mesh, ~1 MB).
mkdir -p /opt/su2/examples/quickstart
cp QuickStart/inv_NACA0012.cfg QuickStart/mesh_NACA0012_inv.su2 /opt/su2/examples/quickstart/
cd / && rm -rf /tmp/su2
