# The Reynolds workspace: OpenFOAM ESI v2512 and everything the agent's prompt and
# toolbox expect beside it. `openreynolds --local` runs this image in Docker; the
# hosted workspace runs it too, with one private layer on top (its job supervisor).
#
# Published as ghcr.io/inviscidai/reynolds-workspace:2512 by
# .github/workflows/workspace-image.yml. Build it yourself with
#
#     docker build -t reynolds-workspace:local docker/workspace
#     OPENREYNOLDS_IMAGE=reynolds-workspace:local openreynolds --local
#
# Every layer that installs something is followed by a check that the thing works,
# not that the install exited 0: a success marker that cannot fail is not one.

# --- SU2, compiled in a stage of its own (build-su2.sh says why from source) ---------
# Only /opt/su2 is copied out, so the compile leaves nothing behind in the image.
FROM opencfd/openfoam-default:2512@sha256:33fb575aa9980d2bc42fd58c75ae698c489293ba30c991380fe3f899c622f319 AS su2
ARG DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN apt-get update && apt-get install -y --no-install-recommends git pkg-config python3 ca-certificates binutils \
    && rm -rf /var/lib/apt/lists/*
COPY build-su2.sh /tmp/build-su2.sh
ARG SU2_COMMIT=7048fd35f56d4bf52e586429d6746a36a10255f8
RUN SU2_COMMIT="${SU2_COMMIT}" bash /tmp/build-su2.sh

# Pinned by digest: a tag alone is not reproducible. Re-resolve and bump on purpose.
FROM opencfd/openfoam-default:2512@sha256:33fb575aa9980d2bc42fd58c75ae698c489293ba30c991380fe3f899c622f319

ARG DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# --- Python, headless rendering, and the X libraries gmsh and OCP link against -----
# The wheels' libgmsh.so and OCP's modules link the X stack even when no window is
# ever opened; the list is `ldd ... | grep "not found"` on this base, not a guess.
# ffmpeg alone without recommends: they are VDPAU drivers and a speech model.
RUN apt-get update && apt-get install -y \
        python3 python3-pip python3-venv git poppler-utils \
        libgl1 libosmesa6 libglu1-mesa libxcursor1 libxfixes3 libxft2 libxinerama1 \
        libxrender1 libfontconfig1 libxext6 libxi6 \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# pyvista renders off-screen through VTK built against OSMesa, which is not on PyPI:
# install the stack, drop the vtk pyvista pulled in, install vtk-osmesa in its place.
# Pinned to what this image resolved on 2026-11-21, read out of an unpinned build's own
# `check.sh` output (PR #231, run 44802168123): the args were empty, the gate printed
# what pip had chosen, and these are those five numbers. A measurement, not a guess --
# and the measurement mattered. Unpinned, this line had already carried the image to
# **pandas 3.1.1**, so pinning to a 2.x anyone would have assumed was here would have
# CHANGED the image rather than frozen it. That is the `build123d>=0.9` failure in
# miniature: a range nobody was watching, moved by PyPI, noticed only when something
# broke.
#
# These are the versions the suite passes against: the CI `image` job builds from the
# checkout, so its ~5,000 passing tests ran on exactly this set. What the published
# `:2512` tag currently holds is a separate question and is not read here.
#
# `check.sh` asserts each one, because a pin nothing asserts is a comment. An empty arg
# is still accepted and means "do not pin", which is how these were measured.
ARG NUMPY_VERSION=2.5.5
ARG MATPLOTLIB_VERSION=3.11.2
ARG PANDAS_VERSION=3.1.1
ARG PYVISTA_VERSION=0.49.2
# Plain `${VAR}` and not `${VAR:+==$VAR}`, because the shell conditional kept the
# version out of the layer cache key. BuildKit decides what to reuse by scanning a
# RUN for the build args it references, and on the first pinned build every layer
# from the pip install through check.sh came back CACHED (PR #231, run
# 44809774086, steps #8 to #21) -- so the pinned install never ran and the gate
# never asserted anything. A pin that a cache hit skips is worse than no pin: it
# reads as pinned and ships whatever the cached layer happened to have.
#
# The conditional existed so an empty arg could mean "do not pin", which is how
# these five versions were measured. That pass is done and the measurement is
# above; check.sh still accepts an empty arg, so the next measurement works the
# same way, but the Dockerfile now requires an exact version for each -- which is
# what tests/test_docker_backend.py already demands of it.
RUN python3 -m pip install --no-cache-dir --break-system-packages \
        "numpy==${NUMPY_VERSION}" \
        "matplotlib==${MATPLOTLIB_VERSION}" \
        "pandas==${PANDAS_VERSION}" \
        "pyvista==${PYVISTA_VERSION}" \
    && python3 -m pip uninstall -y --break-system-packages vtk \
    && python3 -m pip install --no-cache-dir --break-system-packages \
        --extra-index-url https://wheels.vtk.org vtk-osmesa
ENV PYOPENGL_PLATFORM=osmesa

# --- HiSA: a density-based solver for compressible, shock-capturing cases ----------
# Pinned to the validated-v2512 release commit; the sources stay in /opt/hisa.
COPY build-hisa.sh /tmp/build-hisa.sh
RUN bash /tmp/build-hisa.sh && rm /tmp/build-hisa.sh

# --- animations: imageio with its bundled ffmpeg, and no fetching at write time ----
# Quoted: an unquoted `>=` in a shell is a redirection, and the floor never reaches pip.
RUN python3 -m pip install --no-cache-dir --break-system-packages 'imageio[ffmpeg]>=2.31'
ENV IMAGEIO_NO_INTERNET=1

# --- CAD: one gmsh (CLI and module from the same pinned wheel) and build123d -------
# The wheel's `gmsh` script says `#!/usr/bin/env python`, a name Ubuntu does not
# have; pointed at python3 it is the real CLI, the same build as the module.
#
# build123d is pinned exactly for the reason the base is: a floor alone is not
# reproducible. `build123d>=0.9` resolved to 0.9.x when this layer was written and to
# 0.13.0 by November, whose OCP dropped `TopTools_IndexedMapOfShape` and changed what
# `Bnd_Box.Get()` returns -- 18 of the suite's tests with it, and the CAD desk's
# patch-export path among them. The pin went back to 0.11.1 / OCP 7.9.3.1.1 until the
# code was moved across (#131), and this pair is that move made on purpose: 0.13.0 is
# the version b123d_api.md is checked against, and OCP 8.0.1.1.0 is the one the floated
# image had resolved beside it. OCP is pinned beside build123d because OCP is what
# actually broke, and build123d bounds it only to a range of releases.
ARG GMSH_VERSION=4.15.2
ARG BUILD123D_VERSION=0.13.0
ARG OCP_VERSION=8.0.1.1.0
RUN python3 -m pip install --no-cache-dir --break-system-packages "gmsh==${GMSH_VERSION}" \
    && sed -i '1s|.*|#!/usr/bin/python3|' /usr/local/bin/gmsh && chmod +x /usr/local/bin/gmsh \
    && python3 -m pip install --no-cache-dir --break-system-packages \
        "build123d==${BUILD123D_VERSION}" "cadquery-ocp-novtk==${OCP_VERSION}"

# --- CalculiX and SU2: structures and heat beside the flow, and a second CFD code ----
# CalculiX (`ccx`) is the Ubuntu package: thermal and structural FE, Abaqus-style
# input decks, for the solid side of a conjugate-heat or loads question. SU2 is the
# stage above: compressible flow and its discrete adjoint for shape sensitivities,
# run with the same `mpirun` as OpenFOAM.
#
# Nothing here may rest on an ENV line: the hosted workspace runs every command with a
# fixed PATH and a scrubbed environment (foamd's daemon/runner.py), and sources only
# OpenFOAM's bashrc. So the programs and the Python drivers are linked into
# /usr/local/bin, and SU2_RUN/SU2_HOME, which every driver reads from os.environ, are
# set by a .pth line at interpreter start-up (setdefault: one set by hand wins).
# The drivers' shebang names `python`, which this image does not have.
RUN apt-get update && apt-get install -y --no-install-recommends calculix-ccx \
    && rm -rf /var/lib/apt/lists/*
COPY --from=su2 /opt/su2 /opt/su2
RUN for f in /opt/su2/bin/*; do \
        if [ -f "$f" ] && [ -x "$f" ]; then ln -s "$f" /usr/local/bin/; fi; \
    done \
    && sed -i '1s|^#!.*python.*$|#!/usr/bin/python3|' /opt/su2/bin/*.py \
    && printf '%s\n' /opt/su2/bin \
        'import os; os.environ.setdefault("SU2_RUN", "/opt/su2/bin"); os.environ.setdefault("SU2_HOME", "/opt/su2")' \
        > /usr/local/lib/python3.12/dist-packages/su2.pth

# --- the agent's Python kernel ---------------------------------------------------
RUN python3 -m pip install --no-cache-dir --break-system-packages \
        'jupyter_client>=8' 'ipykernel>=6' 'pyzmq>=25'

# --- OpenFOAM's helpers in every bash ----------------------------------------------
# Login shells read /etc/profile.d; any other bash reads it through BASH_ENV, which
# whoever runs the container may set to /etc/foamd/shellinit.sh.
COPY shellinit.sh /etc/foamd/shellinit.sh
RUN echo 'source /etc/foamd/shellinit.sh' > /etc/profile.d/foamd.sh

# --- #codeStream as root -----------------------------------------------------------
# OpenFOAM refuses to compile code at run time as root (Foam::isAdministrator). A
# container that runs as root (Docker Desktop on Windows; the hosted workspace)
# preloads this library, which answers "no"; one that runs as the person needs none.
RUN echo 'int _ZN4Foam15isAdministratorEv(void) { return 0; }' > /tmp/shim.c \
    && gcc -O2 -fPIC -shared -nostdlib -o /usr/local/lib/libfoamnotadmin.so /tmp/shim.c \
    && rm /tmp/shim.c

# --- no installs at run time -------------------------------------------------------
# The workspace has no network. pip and apt fail fast with a pointer to what is
# already here, instead of hanging on it. Last, so it fences none of the above.
COPY install-guard.sh /usr/local/bin/reynolds-install-guard
RUN chmod +x /usr/local/bin/reynolds-install-guard \
    && for t in pip pip3 apt apt-get; do ln -sf /usr/local/bin/reynolds-install-guard /usr/local/bin/$t; done

# --- the checks --------------------------------------------------------------------
COPY check.sh /tmp/check.sh
RUN bash /tmp/check.sh "${GMSH_VERSION}" "${BUILD123D_VERSION}" "${OCP_VERSION}" \
        "${NUMPY_VERSION}" "${MATPLOTLIB_VERSION}" "${PANDAS_VERSION}" "${PYVISTA_VERSION}" \
    && rm -rf /tmp/check.sh /tmp/gate*
