"""The Modal side of run.py: one shot per run, nothing left warm. Not part of the package."""
import modal

IMAGE = "ghcr.io/inviscidai/reynolds-workspace:2512"
app = modal.App("reynolds-validation")
# The image has python3 and no `python`, which is the name Modal looks for; and its pip is
# guarded against installs, so the client comes from Modal's own mount.
image = modal.Image.from_registry(
    IMAGE, setup_dockerfile_commands=["RUN ln -sf /usr/bin/python3 /usr/local/bin/python"]).entrypoint([])


def _job(blob: bytes, cores: int, shell: str, max_out: int):
    import io, os, subprocess, tarfile
    os.makedirs("/w", exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as t:
        t.extractall("/w", filter="data")
    env = dict(os.environ, CORES=str(cores), TOOLBOX="/w/toolbox")
    env.pop("PYTHONPATH", None)  # Modal's own client, which the case has no use for
    rc = subprocess.run(["bash", "-c", shell], cwd="/w/case", env=env).returncode
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk("/w/case/out") for f in fs)
    if size > max_out:
        return 97, b""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        t.add("/w/case/out", arcname="out")
    return rc, buf.getvalue()


# One function per size: cpu is fixed at decoration. 4 h is the ceiling on any case.
def _opts(c):
    return dict(image=image, cpu=float(c), memory=2048 * max(2, c), timeout=4 * 3600, max_containers=2)


@app.function(**_opts(2))
def job2(*a):
    return _job(*a)


@app.function(**_opts(4))
def job4(*a):
    return _job(*a)


@app.function(**_opts(8))
def job8(*a):
    return _job(*a)


@app.function(**_opts(16))
def job16(*a):
    return _job(*a)
