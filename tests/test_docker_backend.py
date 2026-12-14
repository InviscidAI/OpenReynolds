"""The local Docker workspace (`backend/docker.py`) and the switches that choose it.

The pure parts run everywhere. The ones that need a container run only where Docker
and the image are present (`OPENREYNOLDS_TEST_IMAGE`, or the default image already
pulled), and mesh rather than solve: blockMesh on the cavity tutorial.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from openreynolds import cli, prompt
from openreynolds.backend.base import WORKSPACE_ROOT, BackendError
from openreynolds.backend import docker as docker_module
from openreynolds.backend.docker import DEFAULT_IMAGE, DockerBackend
from openreynolds.config import Config

REPO = Path(__file__).resolve().parents[1]


posix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="symbolic links and a shell-script docker are POSIX")


# -- choosing it ---------------------------------------------------------------


@pytest.mark.parametrize("value, kind", [
    ("", None), ("0", None), ("false", None),
    ("1", "native"), ("native", "native"), ("docker", "docker"), ("Docker", "docker"),
])
def test_which_local_workspace_the_environment_asks_for(monkeypatch, value, kind):
    monkeypatch.setenv("OPENREYNOLDS_LOCAL", value)
    assert cli.local_workspace() == kind


def test_a_local_workspace_needs_only_the_models_key():
    """The open-source agent on a laptop: Docker and a model key, no service account."""
    cfg = Config(foamd_url="", foamd_api_key="", provider="anthropic", llm_api_key="sk-x")
    assert cfg.missing() == ["FOAMD_URL", "FOAMD_API_KEY"]
    assert cfg.missing(local=True) == []


def test_the_services_model_still_needs_the_services_key_locally():
    cfg = Config(foamd_url="", foamd_api_key="", provider="reynolds")
    assert "FOAMD_API_KEY" in cfg.missing(local=True)


# -- what the model is told ------------------------------------------------------


def test_every_local_swap_still_finds_its_sentence():
    """A swap whose hosted sentence was reworded would silently leave the hosted claim
    (billed, root, network volume) in the local prompt."""
    for hosted, local in prompt.LOCAL_SWAPS:
        assert hosted in prompt.SYSTEM_PROMPT
        assert hosted not in prompt.LOCAL_PROMPT
        assert local in prompt.LOCAL_PROMPT


def test_the_local_prompt_makes_no_hosted_claims():
    text = prompt.system_prompt("openfoam", local=True)
    assert "billed for all of them" not in text
    assert "runs as root" not in text
    assert "network filesystem" not in text
    assert prompt.system_prompt("openfoam") == prompt.SYSTEM_PROMPT
    assert prompt.system_prompt("felix", local=True) == prompt.FELIX_PROMPT


# -- the container, without one ----------------------------------------------------


def test_the_container_is_sandboxed_and_mounts_the_workspace_at_work(tmp_path):
    backend = DockerBackend(root=tmp_path, image="example/image:1")
    args = backend.run_args()
    assert args[args.index("--network") + 1] == "none"
    assert args[args.index("-v") + 1] == f"{tmp_path.resolve()}:{WORKSPACE_ROOT}"
    assert args[-4:] == ["--entrypoint", "sleep", "example/image:1", "infinity"]
    assert backend.workspace_root == WORKSPACE_ROOT


def test_root_in_the_container_gets_the_codestream_shim(tmp_path, monkeypatch):
    """Docker Desktop on Windows runs the container as root, where OpenFOAM refuses
    to compile #codeStream unless the image's shim is preloaded."""
    monkeypatch.delattr("os.getuid", raising=False)
    args = DockerBackend(root=tmp_path, image="x:1").run_args()
    assert "--user" not in args
    assert f"LD_PRELOAD={docker_module.ROOT_SHIM}" in args
    assert docker_module.ROOT_SHIM in (REPO / "docker/workspace/Dockerfile").read_text()


def test_the_default_image_is_the_one_this_repository_builds():
    """The workflow publishes `:<the FROM line's OpenFOAM version>`, and that is the
    tag DEFAULT_IMAGE names."""
    dockerfile = (REPO / "docker/workspace/Dockerfile").read_text()
    base = next(line for line in dockerfile.splitlines() if line.startswith("FROM "))
    assert "@sha256:" in base, "the base is pinned by digest"
    version = base.split(":")[1].split("@")[0]
    assert DEFAULT_IMAGE == f"ghcr.io/inviscidai/reynolds-workspace:{version}"
    workflow = (REPO / ".github/workflows/workspace-image.yml").read_text()
    assert f'VERSION: "{version}"' in workflow
    # SU2 is compiled in a stage of its own against this base's Open MPI and run in the
    # image built on it: the two FROM lines are one base, or it links one MPI and runs
    # with another.
    images = {line.split()[1] for line in dockerfile.splitlines() if line.startswith("FROM ")}
    assert images == {base.split()[1]}, images


def test_su2_is_built_for_a_named_cpu_and_checked_for_avx512():
    """SU2's `cpu-arch` defaults to `native`: the published SU2_CFD carried 87,390
    AVX-512 instructions from the runner that built it and died with SIGILL on one
    without (OpenReynolds#334). The target is named, and the build disassembles the
    solvers for what a run on the build machine could never show."""
    script = (REPO / "docker/workspace/build-su2.sh").read_text(encoding="utf-8")
    assert '-Dcpu-arch="$CPU_ARCH"' in script
    target = re.search(r"^CPU_ARCH=(\S+)$", script, re.M).group(1)
    assert target != "native" and target.startswith("x86-64")
    assert "objdump -d" in script and "%zmm" in script and "%k[0-7]" in script
    assert "for f in /opt/su2/bin/*" in script, "every SU2 executable is checked, not one"


def test_the_cad_wheels_are_pinned_exactly_and_the_image_checks_them():
    """`build123d>=0.9` floated to 0.13.0 and its OCP moved the API this repo's CAD
    code calls, so a floor here is a reproducibility defect, and a pin nothing asserts
    is a comment. The versions in these two files have to be the same two versions."""
    dockerfile = (REPO / "docker/workspace/Dockerfile").read_text(encoding="utf-8")
    check = (REPO / "docker/workspace/check.sh").read_text(encoding="utf-8")
    pins = dict(re.findall(r"^ARG (BUILD123D_VERSION|OCP_VERSION)=(\S+)$",
                           dockerfile, re.MULTILINE))
    assert set(pins) == {"BUILD123D_VERSION", "OCP_VERSION"}, pins
    for version in pins.values():
        assert re.fullmatch(r"[\d.]+", version), f"{version} is not an exact version"
    assert 'install --no-cache-dir --break-system-packages \\\n' \
        '        "build123d==${BUILD123D_VERSION}" "cadquery-ocp-novtk==${OCP_VERSION}"' \
        in dockerfile
    assert 'check.sh "${GMSH_VERSION}" "${BUILD123D_VERSION}" "${OCP_VERSION}"' in dockerfile
    assert 'build123d.__version__ == sys.argv[1]' in check
    assert 'version("cadquery-ocp-novtk") == sys.argv[2]' in check


def test_the_agents_environment_names_the_ocp_the_image_pins():
    """ENVIRONMENT.md tells the agent which OCP it is on, because OCP 8 renamed what
    7.x code is written with (#327). A bump of the pin has to be a bump of that line."""
    dockerfile = (REPO / "docker/workspace/Dockerfile").read_text(encoding="utf-8")
    ocp = re.search(r"^ARG OCP_VERSION=(\S+)$", dockerfile, re.MULTILINE).group(1)
    environment = (REPO / "openreynolds/toolbox/ENVIRONMENT.md").read_text(encoding="utf-8")
    assert f"OCP {ocp}," in " ".join(environment.split()), (
        f"ENVIRONMENT.md does not name OCP {ocp}, the version the image pins")


def test_the_images_python_stack_is_asked_for_by_version_and_checked():
    """The same defect as the CAD wheels above, in the line next to them.

    `pip install numpy matplotlib pandas pyvista` with no versions resolves whatever
    PyPI serves at build time, which is how `build123d>=0.9` reached 0.13.0 and took
    the hosted CAD desk down for four days. This line has more consumers than that
    one did: every toolbox script imports numpy, every figure is matplotlib, and
    `lbm.py` and `sph.py` ARE numpy -- they are the solvers a machine with no
    OpenFOAM has.

    What is pinned here was measured, not guessed: the args went in empty, an unpinned
    build printed what pip had chosen, and those are the numbers (PR #231, run
    44802168123). The measurement mattered -- unpinned, this line had already carried
    the image to pandas **3.1.1**, so pinning to a 2.x anyone would have assumed was
    here would have changed the image rather than frozen it.

    So this test now demands an exact version for all four, and the mechanism beside
    it: a pin nothing threads through to the gate is a comment. `check.sh` still
    accepts an empty arg, which is how these were measured and how the next one would
    be, but the Dockerfile may not ship one.
    """
    dockerfile = (REPO / "docker/workspace/Dockerfile").read_text(encoding="utf-8")
    check = (REPO / "docker/workspace/check.sh").read_text(encoding="utf-8")
    names = ("NUMPY", "MATPLOTLIB", "PANDAS", "PYVISTA")

    for name in names:
        declared = re.findall(rf"^ARG {name}_VERSION=(\S*)$", dockerfile, re.MULTILINE)
        assert len(declared) == 1, f"{name}_VERSION is declared {len(declared)} times"
        assert re.fullmatch(r"[\d.]+", declared[0]), (
            f"{name}_VERSION is not an exact version: {declared[0]!r}. An empty arg is "
            "how a version is measured, not how one ships -- run an unpinned build, "
            "read check.sh's output, put the number here.")
        assert f'"{name.lower()}==${{{name}_VERSION}}"' in dockerfile, (
            f"{name} is installed without consulting its arg, or consults it through a "
            "shell conditional. A plain ${VAR} is what BuildKit scans a RUN for when it "
            "decides what to reuse: with `${VAR:+==$VAR}` the first pinned build came "
            "back CACHED from the pip install through check.sh, so the pinned install "
            "never ran and the gate asserted nothing (run 44809774086, steps #8-#21).")
        assert f'"${{{name}_VERSION}}"' in dockerfile, f"{name} never reaches check.sh"

    assert 'wanted = dict(zip(("numpy", "matplotlib", "pandas", "pyvista")' in check
    assert "the pins and the image disagree" in check, "the gate reports but never fails"


def test_the_default_image_is_the_published_one(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENREYNOLDS_IMAGE", raising=False)
    assert DockerBackend(root=tmp_path).image == DEFAULT_IMAGE
    monkeypatch.setenv("OPENREYNOLDS_IMAGE", "mine:1")
    assert DockerBackend(root=tmp_path).image == "mine:1"


def test_a_missing_docker_is_said_plainly(tmp_path):
    backend = DockerBackend(root=tmp_path, docker=str(tmp_path / "no-docker-here"))
    with pytest.raises(BackendError) as caught:
        backend.exec("true")
    assert caught.value.code == "docker_missing"


def test_one_workspace_directory_is_one_container(tmp_path):
    a = DockerBackend(root=tmp_path / "a")
    assert DockerBackend(root=tmp_path / "a").container == a.container
    assert DockerBackend(root=tmp_path / "b").container != a.container


def test_a_job_id_cannot_name_a_path(tmp_path):
    backend = DockerBackend(root=tmp_path)
    with pytest.raises(BackendError):
        backend.job_status("../../etc")


def _scripted_docker(tmp_path, seen: int) -> Path:
    """A `docker` with no container yet, which starts one and then answers the question
    "is the jobs directory in it" with exit status `seen`, 3 meaning "not there". Every call is written down."""
    fake = tmp_path / "docker"
    fake.write_text(
        "#!/bin/sh\n"
        f"echo \"$@\" >> {tmp_path}/calls\n"
        "case \"$1\" in\n"
        "  inspect) exit 1 ;;\n"            # no container of this name
        "  image) exit 0 ;;\n"              # the image is here
        "  run) echo started ;;\n"
        f"  exec) [ \"$3\" = sh ] && exit {seen}; echo ran ;;\n"
        "esac\n"
    )
    fake.chmod(0o755)
    return fake


@posix_only
def test_a_directory_docker_cannot_see_is_refused_before_anything_runs_in_it(tmp_path):
    """Colima shares the home directory with its virtual machine and nothing else, and
    `docker run -v` of a directory outside it succeeds with an empty `/work`. A session
    whose workspace was under `/var/folders` then failed every command with `OCI runtime
    exec failed: ... chdir to cwd ("/work/s1") ... no such file or directory`."""
    backend = DockerBackend(root=tmp_path / "w", docker=str(_scripted_docker(tmp_path, 3)))

    with pytest.raises(BackendError) as caught:
        backend.exec("true", cwd="/work/s1")

    assert caught.value.code == "workspace_not_shared"
    assert str(backend.root) in caught.value.message
    assert "OPENREYNOLDS_LOCAL_WORK" in caught.value.message
    calls = (tmp_path / "calls").read_text().splitlines()
    # The half-made container is taken away, and the command was never sent to it.
    assert calls[-1] == f"rm -f {backend.container}"
    assert not any(call.startswith("exec") and "bash" in call for call in calls)


@posix_only
@pytest.mark.parametrize("seen", [0, 1, 125], ids=[
    "it is there", "the container is not running or is gone", "the question failed"])
def test_a_directory_docker_can_see_is_used_as_it_was(tmp_path, seen):
    """Only a plain "not there" refuses. A container that has the directory runs the
    command, and a question that could not be asked leaves the command to say why.
    The Docker CLI exits 1 when the container is not running or is gone, so 1 is not
    "not there": acting on it would blame the sharing and remove the container's logs."""
    backend = DockerBackend(root=tmp_path / "w", docker=str(_scripted_docker(tmp_path, seen)))

    backend.ensure_up()

    calls = (tmp_path / "calls").read_text().splitlines()
    assert any(call.startswith("run ") for call in calls)
    assert not any(call.startswith("rm ") for call in calls)


@posix_only
def test_a_docker_that_cannot_reach_its_daemon_is_said_plainly(tmp_path):
    fake = tmp_path / "docker"
    fake.write_text("#!/bin/sh\necho 'permission denied while trying to connect to the "
                    "Docker daemon socket at unix:///var/run/docker.sock' >&2\nexit 1\n")
    fake.chmod(0o755)
    backend = DockerBackend(root=tmp_path / "w", docker=str(fake))
    with pytest.raises(BackendError) as caught:
        backend.exec("true")
    assert caught.value.code == "docker_unavailable"
    assert "docker group" in caught.value.message


@posix_only
def test_a_link_out_of_the_workspace_is_not_followed_on_this_machine(tmp_path):
    """A link the model makes in the container is read here, on the host, where `/`
    is this machine's: writing through it wrote anywhere the person can write."""
    backend = DockerBackend(root=tmp_path / "w")
    case = backend.root / "s1"
    (case / "real").mkdir(parents=True)
    (case / "real" / "f").write_text("hi")
    (case / "root").symlink_to("/")
    (case / "up").symlink_to("../..")
    (case / "abs").symlink_to("/work/s1/real")
    (case / "rel").symlink_to("real")
    (case / "loop").symlink_to("loop")
    for path in ["/work/s1/root/etc/passwd", "/work/s1/up/x", "/work/s1/loop/x"]:
        with pytest.raises(BackendError) as caught:
            backend.get_file(path)
        assert caught.value.code == "outside_workspace", path
    with pytest.raises(BackendError):
        backend.put_file(f"/work/s1/root{tmp_path}/escaped", b"x")
    assert not (tmp_path / "escaped").exists()
    with pytest.raises(BackendError):
        backend.stat("/work/s1/root")
    assert backend.get_file("/work/s1/abs/f") == b"hi", "a link to /work is the workspace"
    assert backend.get_file("/work/s1/rel/f") == b"hi"


@posix_only
def test_a_tree_copied_out_keeps_its_links_as_links(tmp_path):
    backend = DockerBackend(root=tmp_path / "w")
    tree = backend.root / "s1" / "t"
    tree.mkdir(parents=True)
    (tree / "a").write_text("a")
    (tree / "host").symlink_to("/")
    got = backend.get_tree(["/work/s1/t"], tmp_path / "mirror")
    assert [p.name for p in got] == ["a"]
    assert (tmp_path / "mirror" / "s1" / "t" / "host").is_symlink(), "copied as a link, not as /"
    assert backend.get_tree(["/work/s1/t/host", "/work/s1/t/a"], tmp_path / "m2") == [
        tmp_path / "m2" / "s1" / "t" / "a"], "a link out, named on its own, is skipped like a missing file"


@pytest.mark.parametrize("make", ["docker", "local"])
def test_a_file_copied_out_lands_where_the_mirror_looks(tmp_path, make):
    """`mirror.local_for` predicts where a workspace path lands, as the hosted
    backend's archive keeps it: its shape under the workspace root. These backends put
    it under its bare name instead, so a study's `download_url` and `pull` found
    nothing, and two cases' `constant/polyMesh/faces` were one file."""
    from openreynolds.backend.local import LocalBackend
    from openreynolds.mirror import local_for
    backend = DockerBackend(root=tmp_path / "w") if make == "docker" else LocalBackend(root=tmp_path / "w")
    for case in ("a", "b"):
        mesh = backend.root / "s1" / case / "constant" / "polyMesh"
        mesh.mkdir(parents=True)
        (mesh / "faces").write_text(case)
    got = backend.get_tree(["/work/s1/a/constant/polyMesh/faces", "/work/s1/b"], tmp_path / "m")
    for case in ("a", "b"):
        landed = local_for(tmp_path / "m", f"/work/s1/{case}/constant/polyMesh/faces")
        assert landed in got and landed.read_text() == case


@posix_only
def test_a_tree_copied_in_does_not_write_through_a_link(tmp_path):
    backend = DockerBackend(root=tmp_path / "w")
    (backend.root / "s1").mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (backend.root / "s1" / "case").symlink_to(outside)
    upload = tmp_path / "upload"
    (upload / "sub").mkdir(parents=True)
    (upload / "sub" / "f").write_text("x")
    (upload / "sub" / "f").chmod(0o755)
    with pytest.raises(BackendError):
        backend.put_tree(upload, "/work/s1/case")
    assert list(outside.iterdir()) == []
    backend.put_tree(upload, "/work/s1/fine")
    assert (backend.root / "s1" / "fine" / "sub" / "f").read_text() == "x"
    assert (backend.root / "s1" / "fine" / "sub" / "f").stat().st_mode & 0o111, "still runnable"


@posix_only
def test_a_job_whose_files_became_links_is_refused(tmp_path):
    backend = DockerBackend(root=tmp_path / "w")
    job = "0" * 32
    folder = backend.root / ".logs" / "jobs" / job
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text("{}")
    (folder / "ended_at").symlink_to(tmp_path / "victim")
    with pytest.raises(BackendError) as caught:
        backend.job_status(job)
    assert caught.value.code == "outside_workspace"
    assert not (tmp_path / "victim").exists()


# -- the container, with one -------------------------------------------------------


def _image() -> str | None:
    import os

    if not shutil.which("docker"):
        return None
    image = os.environ.get("OPENREYNOLDS_TEST_IMAGE") or DEFAULT_IMAGE
    found = subprocess.run(["docker", "image", "inspect", image], capture_output=True)
    return image if found.returncode == 0 else None


needs_image = pytest.mark.skipif(_image() is None, reason="no Docker, or the image is not here")


@pytest.fixture
def live(tmp_path):
    backend = DockerBackend(root=tmp_path / "work", image=_image())
    try:
        backend.ensure_up()
    except BackendError as exc:
        if exc.code != "workspace_not_shared":
            raise
        # Colima on macOS: pytest's directory is under /var/folders, which the virtual
        # machine does not share. Thirteen tests used to fail here on `chdir to cwd`.
        pytest.skip(f"Docker here cannot see pytest's directory ({tmp_path})")
    yield backend
    subprocess.run(["docker", "rm", "-f", backend.container], capture_output=True)


@needs_image
def test_a_command_sees_work_and_openfoam(live):
    result = live.exec("pwd && echo $WM_PROJECT_VERSION && touch made-here", cwd="/work/s1")
    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[:2] == ["/work/s1", "v2512"]
    made = live.root / "s1" / "made-here"
    assert made.is_file(), "a file written in the container is in the host directory"
    assert made.stat().st_uid == Path(live.root).stat().st_uid, "owned by the person, not root"


@needs_image
def test_the_container_has_no_network(live):
    result = live.exec("python3 -c \"import socket; socket.create_connection(('1.1.1.1', 53), 3)\"")
    assert result.exit_code != 0


@needs_image
def test_a_command_past_its_time_is_stopped_inside_the_container(live):
    result = live.exec("sleep 30", timeout_s=2)
    assert result.exit_code == 124
    assert "timed out" in result.output
    left = live.exec("pgrep -ax sleep | grep -v infinity || true")
    assert left.output.strip() == "", "the command did not outlive its timeout"


@needs_image
def test_the_container_itself_is_not_another_sessions_work(live):
    """It said "another session is working on this workspace: docker-init" at the end
    of every local session, and left the workspace up for nobody."""
    live.exec("true")
    assert cli._neighbour_work(live, "/work/s1") == []


@needs_image
def test_blockmesh_runs_on_the_cavity(live):
    live.exec("cp -r $FOAM_TUTORIALS/incompressible/icoFoam/cavity/cavity .", cwd="/work/s1")
    result = live.exec("blockMesh", cwd="/work/s1/cavity", timeout_s=120)
    assert result.exit_code == 0, result.output[-500:]
    assert (live.root / "s1" / "cavity" / "constant" / "polyMesh" / "points").is_file()


@needs_image
def test_a_job_runs_ends_and_is_still_known_to_a_new_session(live):
    job = live.job_start("echo hello; sleep 1; echo bye", cwd="/work/s1", name="greet")
    assert live.job_status(job).running
    deadline = time.monotonic() + 30
    while live.job_status(job).running and time.monotonic() < deadline:
        time.sleep(0.2)
    done = live.job_status(job)
    assert (done.status, done.end_reason, done.exit_code) == ("exited", "completed", 0)
    assert "hello" in live.job_tail(job)[0]
    again = DockerBackend(root=live.root, image=live.image)
    assert again.job_status(job).end_reason == "completed", "a resumed session can see it"


@needs_image
def test_a_job_and_what_it_started_are_killed_together(live):
    job = live.job_start("sleep 300 & sleep 300; wait", cwd="/work/s1")
    status = live.job_kill(job)
    assert (status.status, status.end_reason) == ("killed", "killed_by_client")
    assert live.exec("pgrep -ax sleep | grep -v infinity || true").output.strip() == ""


@needs_image
def test_kill_on_stops_a_job_at_the_line(live):
    job = live.job_start("for i in $(seq 1 100); do echo step $i; sleep 0.2; done",
                         cwd="/work/s1", kill_on=[r"step 3\b"])
    deadline = time.monotonic() + 30
    while live.job_status(job).running and time.monotonic() < deadline:
        time.sleep(0.2)
    status = live.job_status(job)
    assert status.end_reason == "kill_on_match"
    assert status.killed_by == "step 3"


@needs_image
def test_shutting_down_removes_the_container_and_keeps_the_files(live):
    live.exec("echo kept > note.txt", cwd="/work/s1")
    live.shutdown()
    assert live._state() is None
    assert (live.root / "s1" / "note.txt").read_text() == "kept\n"
    assert live.exec("cat note.txt", cwd="/work/s1").output == "kept\n", "a fresh one comes up"


@needs_image
def test_a_container_stopped_under_the_session_comes_back(live):
    """Docker restarting, the laptop sleeping, `docker stop`: every command after it
    failed with "container ... is not running" for the rest of the session."""
    live.exec("true")
    subprocess.run(["docker", "stop", "-t", "1", live.container], capture_output=True)
    assert live.exec("echo back").output == "back\n"
    subprocess.run(["docker", "rm", "-f", live.container], capture_output=True)
    job = live.job_start("echo again", cwd="/work/s1")
    assert live.job_status(job).name is None


@needs_image
def test_a_job_whose_container_went_away_is_said_to_have_been_killed(live):
    job = live.job_start("sleep 300", cwd="/work/s1")
    subprocess.run(["docker", "rm", "-f", live.container], capture_output=True)
    status = live.job_status(job)
    assert (status.status, status.end_reason) == ("exited", "killed_externally")


@needs_image
def test_a_missing_image_names_itself_and_the_way_round(tmp_path):
    backend = DockerBackend(root=tmp_path / "w", image="openreynolds-test/no-such-image:0")
    with pytest.raises(BackendError) as caught:
        backend.exec("true")
    assert caught.value.code == "image_missing"
    assert "openreynolds-test/no-such-image:0" in caught.value.message
    assert "OPENREYNOLDS_IMAGE" in caught.value.message


@needs_image
def test_a_parallel_mesh_check_runs_as_this_user(live):
    """mpirun as a user the image may have no name for, which is anyone's but one."""
    setup = (
        "cp -r $FOAM_TUTORIALS/incompressible/icoFoam/cavity/cavity . && cd cavity && "
        "blockMesh > /dev/null && printf 'FoamFile{version 2.0;format ascii;class "
        "dictionary;object decomposeParDict;}\\nnumberOfSubdomains 2;\\nmethod scotch;\\n' "
        "> system/decomposeParDict && decomposePar -force > /dev/null && "
        "mpirun -np 2 checkMesh -parallel"
    )
    result = live.exec(setup, cwd="/work/mp", timeout_s=300)
    assert result.exit_code == 0, result.output[-500:]
    assert "Mesh OK" in result.output


def test_a_resume_hint_names_the_local_workspace(monkeypatch):
    monkeypatch.setenv("OPENREYNOLDS_LOCAL", "docker")
    assert cli._local_flag() == " --local"
    monkeypatch.delenv("OPENREYNOLDS_LOCAL")
    assert cli._local_flag() == ""
