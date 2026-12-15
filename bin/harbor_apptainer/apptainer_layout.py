"""File layout and apptainer arguments of the kit's Apptainer backend (CONTAINER_BACKEND=apptainer).

Pure Python, no harbor import: bin/runner.py (prepare-apptainer, checks) and kit_singularity_env.py (inside the
harbor process) both use it, so the .sif / overlay names always match.

Layout under APPTAINER_ROOT:
  sif/<name>.sif         task image; <name> is harbor's .sif cache name (singularity.py _convert_docker_to_sif)
  overlays/<name>/       kit_bootstrap.sh run once into this overlay dir (installs tmux; never python3)
  overlays/<name>.json   written after a good bake; trials use the overlay only when this file exists and records
                         the sha256 of the current kit_bootstrap.sh (a bake with an older script is redone)
  server-python/         standalone CPython with uvicorn + fastapi for harbor's in-container server;
                         bound read-only at /opt/harbor-python in every container
  server-python.json     written after server-python/ is ready
  apt/99harbor-apt       apt config bound into every container (see APT_CONF_TEXT)
  prepare/               prepare-apptainer logs and status files
  cache/, tmp/           default APPTAINER_CACHEDIR / APPTAINER_TMPDIR (and uv's cache)
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT_ENV = "RSI_KIT_APPTAINER_ROOT"  # how the harbor process gets APPTAINER_ROOT
TRIAL_TAG_VAR = "RSI_KIT_TRIAL"  # set in every trial container; used to find its processes on stop
APT_CONF_NAME = "99harbor-apt"
# With --fakeroot and no /etc/subuid entry only uid 0 is mapped. apt's sandbox user _apt (uid 42) and the image's
# _apt-owned dirs are then unusable: /var/cache/apt/archives/partial (all images) and /var/lib/apt/lists/partial
# (Debian images). So apt runs as root, downloads into /tmp and keeps package lists in /var/tmp.
APT_CONF_TEXT = 'APT::Sandbox::User "root";\nDir::Cache::Archives "/tmp/";\nDir::State::Lists "/var/tmp/";\n'
# harbor passes --no-mount bind-paths, which also drops the host /etc/resolv.conf (no DNS in the container).
RESOLV_CONF = "/etc/resolv.conf"
NO_MOUNT = "home,tmp,bind-paths"  # harbor's default singularity_no_mount
SERVER_PYTHON_VERSION = "3.12"
SERVER_PYTHON_MOUNT = "/opt/harbor-python"
KIT_BOOTSTRAP = Path(__file__).resolve().parent / "kit_bootstrap.sh"
KIT_BOOTSTRAP_MOUNT = "/opt/harbor-kit/bootstrap.sh"
# The command harbor's _start_server runs (bundled harbor and harbor 0.18.0); trial_argv swaps in the kit script.
HARBOR_BOOTSTRAP_CMD = 'exec /staging/bootstrap.sh "$@"'
KIT_BOOTSTRAP_CMD = f'exec {KIT_BOOTSTRAP_MOUNT} "$@"'
# harbor's server.py puts "/usr/bin:/usr/local/bin:" in front of the image's PATH for every exec and for its tmux
# server. `docker exec` uses the image's PATH, which on python images has /usr/local/bin first; with the prefix,
# python3 and pip become Debian's /usr/bin ones once apt has pulled in python3. The kit removes the prefix from
# harbor's staged copy of server.py (STAGED_SERVER in the staging dir); harbor's own file is not changed.
SERVER_PATH_PREFIX = '"/usr/bin:/usr/local/bin:" + '
STAGED_SERVER = "_hbexec.py"
KIT_SERVER_MARK = "# tb21 kit: harbor's PATH prefix removed; commands run with the image's PATH\n"


def image_name(docker_image: str) -> str:
    """harbor's .sif cache name for a docker image (singularity.py _convert_docker_to_sif)."""
    if docker_image.endswith(".sif"):
        raise ValueError(f"the kit apptainer backend needs a docker image name, got a .sif path: {docker_image}")
    if ":" not in docker_image:
        docker_image = f"{docker_image}:latest"
    return docker_image.replace("/", "_").replace(":", "_")


def sif_dir(root: Path) -> Path:
    return root / "sif"


def sif_path(root: Path, docker_image: str) -> Path:
    return sif_dir(root) / f"{image_name(docker_image)}.sif"


def overlay_dir(root: Path, docker_image: str) -> Path:
    return root / "overlays" / image_name(docker_image)


def bake_marker(root: Path, docker_image: str) -> Path:
    return root / "overlays" / f"{image_name(docker_image)}.json"


def server_python_dir(root: Path) -> Path:
    return root / "server-python"


def server_python_marker(root: Path) -> Path:
    return root / "server-python.json"


def apt_conf_path(root: Path) -> Path:
    return root / "apt" / APT_CONF_NAME


def write_apt_conf(root: Path) -> Path:
    p = apt_conf_path(root)
    if not p.is_file() or p.read_text() != APT_CONF_TEXT:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(APT_CONF_TEXT)
    return p


def server_python_ready(root: Path) -> bool:
    return server_python_marker(root).is_file() and (server_python_dir(root) / "bin" / "python3").exists()


def bootstrap_sha256() -> str:
    return hashlib.sha256(KIT_BOOTSTRAP.read_bytes()).hexdigest()


def is_baked(root: Path, docker_image: str) -> bool:
    """Marker + overlay dir + .sif, and the overlay was baked by the current kit_bootstrap.sh (the bake leaves the
    script's changes to the image in the overlay)."""
    return (bake_marker(root, docker_image).is_file() and overlay_dir(root, docker_image).is_dir()
            and sif_path(root, docker_image).is_file()
            and read_json(bake_marker(root, docker_image)).get("kit_bootstrap_sha256") == bootstrap_sha256())


def read_json(fp: Path) -> dict:
    try:
        return json.loads(fp.read_text())
    except (OSError, ValueError):
        return {}


def common_binds(root: Path) -> list[str]:
    return ["-B", f"{apt_conf_path(root)}:/etc/apt/apt.conf.d/{APT_CONF_NAME}",
            "-B", f"{RESOLV_CONF}:{RESOLV_CONF}",
            "-B", f"{server_python_dir(root)}:{SERVER_PYTHON_MOUNT}:ro",
            "-B", f"{KIT_BOOTSTRAP}:{KIT_BOOTSTRAP_MOUNT}:ro"]


def trial_exec_args(root: Path, docker_image: str, tag: str) -> list[str]:
    """Extra `singularity exec` arguments for one trial container (added to harbor's own flags, which include
    --writable-tmpfs: writes go to memory on top of the read-only baked overlay)."""
    return ["--overlay", f"{overlay_dir(root, docker_image)}:ro", *common_binds(root), "--env", f"{TRIAL_TAG_VAR}={tag}"]


def trial_argv(args: tuple[str, ...], extra: list[str]) -> tuple[str, ...]:
    """harbor's `singularity exec ...` arguments (without the program) -> the kit's: extra flags right after `exec`,
    and the kit bootstrap instead of harbor's. Raises when harbor's bootstrap command is not there."""
    if args[:1] != ("exec",) or args.count(HARBOR_BOOTSTRAP_CMD) != 1:
        raise RuntimeError(f"kit apptainer backend: unexpected harbor singularity command (no {HARBOR_BOOTSTRAP_CMD!r})")
    return ("exec", *extra, *(KIT_BOOTSTRAP_CMD if a == HARBOR_BOOTSTRAP_CMD else a for a in args[1:]))


def staged_server_path(args: tuple[str, ...]) -> Path:
    """Host path of harbor's staged server copy, from the `-B <staging dir>:/staging` bind of harbor's command."""
    for flag, val in zip(args, args[1:]):
        if flag == "-B" and val.endswith(":/staging"):
            return Path(val[: -len(":/staging")]) / STAGED_SERVER
    raise RuntimeError("kit apptainer backend: no -B <dir>:/staging bind in harbor's singularity command")


def server_source_with_image_path(text: str) -> str:
    """harbor's server.py source -> the same without the PATH prefix (see SERVER_PATH_PREFIX). Idempotent; raises
    when the source is neither harbor's (prefix present) nor already changed."""
    if text.startswith(KIT_SERVER_MARK):
        return text
    if SERVER_PATH_PREFIX not in text:
        raise RuntimeError(f"kit apptainer backend: harbor's server.py has no {SERVER_PATH_PREFIX!r}; check the PATH handling")
    return KIT_SERVER_MARK + text.replace(SERVER_PATH_PREFIX, "")


def use_image_path(staged_server: Path) -> None:
    staged_server.write_text(server_source_with_image_path(staged_server.read_text()))


# Printed by the bake: server deps import, tmux found, and whether python3 is on PATH / at /usr/bin/python3.
PROBE_PY = ("import os, shutil, uvicorn, fastapi; "
            "print('KIT_PROBE tmux=%s python3=%s usr_bin_python3=%s' % (shutil.which('tmux'), "
            "shutil.which('python3', path=os.environ.get('PATH', '')), os.path.exists('/usr/bin/python3')))")
RAW_PROBE_SH = ('echo "KIT_PROBE python3=$(command -v python3 || echo None) '
                'usr_bin_python3=$([ -e /usr/bin/python3 ] && echo True || echo False)"')


def bake_cmd(binary: str, root: Path, docker_image: str, overlay: Path, workdir: str) -> list[str]:
    """Run the kit bootstrap once with a writable overlay dir; its last step runs the server python with PROBE_PY."""
    no_mount = [a for part in NO_MOUNT.split(",") for a in ("--no-mount", part)]
    return [binary, "exec", "--fakeroot", "--overlay", str(overlay), "--containall", "--pid", *no_mount,
            *common_binds(root), str(sif_path(root, docker_image)),
            "bash", KIT_BOOTSTRAP_MOUNT, workdir, "-c", PROBE_PY]


def raw_probe_cmd(binary: str, root: Path, docker_image: str) -> list[str]:
    """python3 in the raw image (no overlay), as the agent would see it."""
    return [binary, "exec", "--containall", str(sif_path(root, docker_image)), "bash", "-c", RAW_PROBE_SH]


def parse_probe(out: str) -> dict[str, str] | None:
    line = next((ln for ln in out.splitlines() if ln.startswith("KIT_PROBE ")), None)
    return dict(kv.split("=", 1) for kv in line.split()[1:]) if line else None


def pull_cmd(binary: str, dest: Path, docker_image: str) -> list[str]:
    return [binary, "pull", str(dest), f"docker://{docker_image}"]


def dockerfile_workdir(environment_dir: Path) -> str:
    """Container workdir as harbor resolves it (singularity.py _resolve_workdir): last WORKDIR, default /app."""
    workdir = "/app"
    df = environment_dir / "Dockerfile"
    if df.is_file():
        for line in df.read_text(errors="replace").splitlines():
            line = line.strip()
            if line.upper().startswith("WORKDIR "):
                workdir = line.split(None, 1)[1].strip()
    return workdir


def root_from_env() -> Path:
    raw = os.environ.get(ROOT_ENV, "").strip()
    if not raw:
        raise RuntimeError(f"{ROOT_ENV} is not set (the kit sets it from APPTAINER_ROOT in config.env)")
    return Path(raw).expanduser().resolve()
