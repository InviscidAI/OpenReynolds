#!/bin/bash
# SU2 (github.com/su2code/SU2), built from source into /opt/su2, in a stage of its own
# so the compilers' leftovers stay out of the image.
#
# From source, not the release zip, for two reasons, both measured on the v8.6.0 zip:
#   * the zip's SU2_CFD is static and carries its own MPI, not OpenFOAM's Open MPI, so
#     the `mpirun` on PATH would start N one-rank runs instead of one N-rank run;
#   * the zip has no SU2_CFD_AD, the discrete adjoint behind SU2's shape
#     sensitivities (discrete_adjoint.py).
# So: against the system Open MPI (the one OpenFOAM's runParallel uses), with
# automatic differentiation on, which adds SU2_CFD_AD beside SU2_CFD.
#
# For a named CPU, not this one: SU2's `cpu-arch` defaults to `native`, so the first
# build compiled for whichever CI runner it landed on, and on another runner the cached
# SU2_CFD died at its first instruction (SIGILL, OpenReynolds#334's image build). The
# image runs on hosts we do not pick -- other EC2 families, people's own machines -- so
# x86-64-v3 (AVX2: Haswell and Zen and later, every current EC2 x86 type) and no
# AVX-512, which the check below holds the binaries to. On a Mac that means Rosetta on
# macOS 15 or later; older macOS, or Docker emulating with QEMU, has no AVX2.
CPU_ARCH=x86-64-v3
set -euo pipefail
TAG=v8.6.0
COMMIT=${SU2_COMMIT:?}
git clone --branch "$TAG" --depth 1 https://github.com/su2code/SU2.git /tmp/su2
cd /tmp/su2
test "$(git rev-parse HEAD)" = "$COMMIT"
# meson.py fetches the pinned submodules (CoDiPack, MeDiPack, meson, ninja) itself.
./meson.py setup build --prefix=/opt/su2 --buildtype=release \
    -Denable-autodiff=true -Dwith-mpi=enabled -Dwith-omp=false -Denable-pywrapper=false \
    -Dcpu-arch="$CPU_ARCH"
./ninja -C build -j "${SU2_JOBS:-$(nproc)}" install
for b in SU2_CFD SU2_CFD_AD SU2_DEF SU2_DOT_AD SU2_SOL SU2_GEO; do
    test -x "/opt/su2/bin/$b" || { echo "missing /opt/su2/bin/$b"; ls /opt/su2/bin; exit 1; }
done
# Linked against the system Open MPI, and nothing unresolved.
lib="$(ldd /opt/su2/bin/SU2_CFD | awk '/libmpi\.so/ {print $3}')"
test -n "$lib" || { echo "SU2_CFD links no libmpi"; exit 1; }
dpkg -S "$(readlink -f "$lib")" | grep -q openmpi || { echo "SU2_CFD links $lib, not Open MPI's"; exit 1; }
if ldd /opt/su2/bin/SU2_CFD /opt/su2/bin/SU2_CFD_AD | grep "not found"; then exit 1; fi
# Nothing past the target: an AVX-512 register anywhere in the solvers means some flag
# still says `native` (the build machine's CPU can always run its own binary, so no
# run here could show it).
# Every executable, since all of them were (the deform and projection drivers run the
# others); %zmm, plus the registers only AVX-512 has on ymm/xmm (16-31) and its masks.
for f in /opt/su2/bin/*; do
    [ -f "$f" ] && [ "$(head -c4 "$f" | tail -c3)" = ELF ] || continue
    n="$(objdump -d --no-show-raw-insn "$f" | grep -cE '%zmm|%[xy]mm(1[6-9]|2[0-9]|3[01])\b|%k[0-7]\b' || true)"
    test "$n" = 0 || { echo "$f uses AVX-512 ($n instructions): built past $CPU_ARCH"; exit 1; }
done
# A working case to start from, as HiSA keeps ONERA M6: the inviscid NACA 0012 from
# SU2's own QuickStart (config and its 10k-element mesh, ~1 MB).
mkdir -p /opt/su2/examples/quickstart
cp QuickStart/inv_NACA0012.cfg QuickStart/mesh_NACA0012_inv.su2 /opt/su2/examples/quickstart/
cd / && rm -rf /tmp/su2
