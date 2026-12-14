"""Run tools inside container images (apptainer / singularity / docker / podman).

This is the ONLY module that knows how to start a container. Everything else asks
for "run <command> in the image of tool <name>". A tool is described in the config:

    tools:
      boltz2:
        image: docker://ghcr.io/noahrick1/prothub-boltz2:latest   # or a path to a .sif
        gpu: true
        binds: [/some/extra/dir]          # optional; work_dir and repo are always bound
        env: {BOLTZ_CACHE: /cache/boltz}  # optional

Design rules
  * Licensed software (FoldX, PyRosetta, AlphaFold3 weights) is never baked into an image.
    The user supplies it and lists its directory in `binds`.
  * Host paths are bound at the SAME path inside the container ("identity binds"), so path
    arguments work unchanged inside and outside.
  * Images are pulled once on a machine with internet (`bindopt pull`) into
    $BL_CONTAINER_CACHE (default ~/.cache/bindopt/containers) and used offline afterwards.
  * Runtime order: apptainer, singularity, docker, podman. Force one with BL_CONTAINER_RUNTIME.

The CORE image (`docker/Dockerfile`: the whole `bindopt` conda env, no code) is the install route
that needs no conda: with `sites.<site>.container: true` (or `--container`) every worker runs as
`<runtime> exec <core image> python pipeline/worker.py ...` while the orchestrator itself stays
on the host (it needs only Python + PyYAML and has to reach `sbatch`). See core_spec().

Pure stdlib; nothing here needs a container runtime until a tool is actually run, so
selftest and CI exercise it with a fake runtime.
"""
from __future__ import annotations
import os
import re
import shutil
import subprocess
from pathlib import Path

RUNTIMES = ("apptainer", "singularity", "docker", "podman")
_SIF_RUNTIMES = ("apptainer", "singularity")


class ContainerError(RuntimeError):
    pass


def find_runtime(environ=None, which=shutil.which) -> str | None:
    """Pick the container runtime: BL_CONTAINER_RUNTIME if set, else the first one installed."""
    environ = os.environ if environ is None else environ
    forced = environ.get("BL_CONTAINER_RUNTIME", "").strip()
    if forced:
        if forced not in RUNTIMES:
            raise ContainerError(f"BL_CONTAINER_RUNTIME={forced!r}; expected one of {RUNTIMES}")
        return forced if which(forced) else None
    for rt in RUNTIMES:
        if which(rt):
            return rt
    return None


def cache_dir(environ=None) -> Path:
    environ = os.environ if environ is None else environ
    return Path(environ.get("BL_CONTAINER_CACHE") or Path.home() / ".cache" / "bindopt" / "containers")


def _strip_scheme(image: str) -> str:
    return re.sub(r"^(docker|oras|library)://", "", image)


def sif_path(image: str, cache: Path | None = None) -> Path:
    """Where the .sif for an image reference lives. A path to an existing .sif is used as is."""
    if image.endswith(".sif"):
        return Path(image)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", _strip_scheme(image))
    return (cache or cache_dir()) / f"{safe}.sif"


def image_for(runtime: str, image: str, cache: Path | None = None) -> str:
    """What to hand to the runtime: a .sif path for apptainer/singularity, an OCI ref for docker/podman."""
    if runtime in _SIF_RUNTIMES:
        return str(sif_path(image, cache))
    if image.endswith(".sif"):
        raise ContainerError(f"{runtime} cannot run a .sif file ({image}); use an OCI reference "
                             "(docker://registry/name:tag) or an apptainer/singularity runtime")
    return _strip_scheme(image)


def pull_command(runtime: str, image: str, cache: Path | None = None) -> list[str]:
    """Command that fetches an image (run on a node with internet)."""
    if image.endswith(".sif"):
        raise ContainerError("nothing to pull: image is a local .sif file")
    if runtime in _SIF_RUNTIMES:
        ref = image if "://" in image else f"docker://{image}"
        return [runtime, "pull", str(sif_path(image, cache)), ref]
    return [runtime, "pull", _strip_scheme(image)]


def _norm_binds(binds) -> list[tuple[str, str, str]]:
    """Accept 'path', 'host:container', 'host:container:ro' or tuples -> deduped (host, ctr, mode)."""
    out, seen = [], set()
    for b in binds or []:
        if isinstance(b, (tuple, list)):
            host, ctr, mode = (list(b) + ["", ""])[:3]
        else:
            parts = str(b).split(":")
            host = parts[0]
            ctr = parts[1] if len(parts) > 1 and parts[1] else host
            mode = parts[2] if len(parts) > 2 else ""
        host = os.path.abspath(host)
        ctr = ctr or host
        key = (host, ctr)
        if key not in seen:
            seen.add(key)
            out.append((host, ctr, mode or ""))
    return out


def build_command(runtime: str, image: str, cmd: list[str], *, gpu: bool = False, binds=None,
                  env: dict | None = None, workdir: str | None = None,
                  cache: Path | None = None) -> list[str]:
    """Full argv that runs `cmd` in `image`. Pure function (no I/O) so it can be unit-tested."""
    if runtime not in RUNTIMES:
        raise ContainerError(f"unknown container runtime {runtime!r}")
    img = image_for(runtime, image, cache)
    nb = _norm_binds(binds)
    argv: list[str]
    if runtime in _SIF_RUNTIMES:
        argv = [runtime, "exec", "--cleanenv"]
        if gpu:
            argv.append("--nv")
        for host, ctr, mode in nb:
            argv += ["--bind", f"{host}:{ctr}" + (f":{mode}" if mode else "")]
        for k, v in (env or {}).items():
            argv += ["--env", f"{k}={v}"]
        if workdir:
            argv += ["--pwd", workdir]
        argv += [img, *cmd]
    else:
        argv = [runtime, "run", "--rm"]
        if gpu:
            argv += ["--gpus", "all"]
        if runtime == "docker" and hasattr(os, "getuid"):
            argv += ["--user", f"{os.getuid()}:{os.getgid()}"]
        for host, ctr, mode in nb:
            argv += ["-v", f"{host}:{ctr}" + (f":{mode}" if mode else "")]
        for k, v in (env or {}).items():
            argv += ["-e", f"{k}={v}"]
        if workdir:
            argv += ["-w", workdir]
        # docker/podman run the image ENTRYPOINT; clear it so `cmd` is the whole command
        argv += ["--entrypoint", cmd[0], img, *cmd[1:]]
    return argv


# --------------------------------------------------------------------------
# config-level helpers
# --------------------------------------------------------------------------
def tool_spec(cfg: dict, name: str) -> dict:
    spec = (cfg.get("tools") or {}).get(name)
    if not spec or not spec.get("image"):
        raise ContainerError(f"tool '{name}' has no image: set tools.{name}.image in the config")
    return spec


_SYSTEM_PREFIXES = ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/proc", "/sys", "/dev",
                    "/opt", "/var", "/run", "/boot", "/root")
_ABS_PATH = re.compile(r"(?<![\w./+@%-])/[\w./+@%-]+")
_SCAN_SUFFIXES = (".yaml", ".yml", ".json", ".txt", ".csv")


def _keep(p: str) -> bool:
    return bool(p) and p != "/" and not any(p == s or p.startswith(s + "/") for s in _SYSTEM_PREFIXES)


def auto_binds(cmd: list[str], *, max_bytes: int = 2_000_000) -> list[str]:
    """Directories the tool must be able to see: every existing absolute path on the command line,
    plus every existing absolute path written INSIDE a small text input (.yaml/.json/...) it is given.

    Found by the Boltz benchmark: a YAML pointed at MSA files in another folder, the container could
    not see them, and all 137 runs failed. A file contributes its folder, a folder itself; nested
    entries are collapsed so the runtime gets few, broad binds."""
    found: set[str] = set()

    def add(p: str) -> None:
        if os.path.exists(p):
            d = p if os.path.isdir(p) else os.path.dirname(p)
            if _keep(d):
                found.add(os.path.abspath(d))

    for tok in cmd:
        for cand in re.split(r"=", str(tok)):
            if cand.startswith("/") and os.path.exists(cand):
                add(cand)
                if os.path.isfile(cand) and cand.endswith(_SCAN_SUFFIXES) and os.path.getsize(cand) <= max_bytes:
                    try:
                        text = Path(cand).read_text(errors="ignore")
                    except OSError:
                        continue
                    for m in _ABS_PATH.findall(text):
                        add(m)
    keep = sorted(found)
    return [d for d in keep if not any(d != o and d.startswith(o.rstrip("/") + "/") for o in keep)]


def tool_binds(cfg: dict, name: str, extra=None) -> list:
    """The repo and the campaign's work dir are always bound, plus the tool's own `binds`."""
    from common import REPO_ROOT, work_dir  # local import: keeps this module importable on its own
    spec = (cfg.get("tools") or {}).get(name, {})
    binds = [str(REPO_ROOT)]
    try:
        binds.append(str(work_dir(cfg)))
    except Exception:
        pass
    return binds + list(spec.get("binds") or []) + list(extra or [])


# --------------------------------------------------------------------------
# the CORE image: the pipeline's own conda env as a container
# --------------------------------------------------------------------------
CORE_IMAGE = "docker://ghcr.io/noahrick1/bindopt:latest"
# host settings the workers need to see inside the container (everything else is cleaned out)
_CORE_PASSTHROUGH = ("BL_OFFLINE", "CUDA_VISIBLE_DEVICES", "BL_FOLDX_BINARY", "BL_PROTEINMPNN_DIR",
                     "BL_THERMOMPNN_DIR", "BL_SCRIPTS")
_PREFIX_SENTINEL = "__BINDOPT_CMD__"


def core_spec(cfg: dict, environ=None) -> dict | None:
    """None unless this campaign runs its workers in the core image. Precedence:
    `--container` (cfg["_container_override"]) > `sites.<site>.container` > $BL_CORE_IMAGE.
    The value is true (default image), an image reference / .sif path, or a mapping
    {image, binds, env}; false switches it off even if $BL_CORE_IMAGE is set."""
    environ = os.environ if environ is None else environ
    val = cfg.get("_container_override")
    if val is None:
        try:
            from common import site_cfg  # local import: keeps this module importable on its own
            val = site_cfg(cfg).get("container")
        except Exception:
            val = None
    if val is None:
        val = environ.get("BL_CORE_IMAGE") or None
    if val is None or val is False or val == "":
        return None
    if val is True:
        spec: dict = {}
    elif isinstance(val, str):
        spec = {"image": val}
    elif isinstance(val, dict):
        spec = dict(val)
    else:
        raise ContainerError(f"sites.<site>.container must be true/false, an image or a mapping, got {val!r}")
    if not spec.get("image"):
        spec["image"] = CORE_IMAGE
    return spec


def core_environment(spec: dict, environ=None, extra: dict | None = None) -> dict:
    environ = os.environ if environ is None else environ
    env = dict(spec.get("env") or {})
    for k in _CORE_PASSTHROUGH:
        if k in environ and k not in env:
            env[k] = environ[k]
    # model weights live on the host: tell the code where (and bind it, see core_binds)
    env.setdefault("BL_CACHE", environ.get("BL_CACHE") or str(Path.home() / ".cache"))
    env.update(extra or {})
    return env


def core_binds(cfg: dict, spec: dict, scan: list[str]) -> list:
    """Repo, work dir, the site's extra binds, and every folder the worker command or its environment
    names (config, input files, weights cache, FoldX directory)."""
    from common import REPO_ROOT, work_dir
    binds = [str(REPO_ROOT)]
    try:
        binds.append(str(work_dir(cfg)))
    except Exception:
        pass
    return binds + list(spec.get("binds") or []) + auto_binds(scan)


def _core_argv(cfg, cmd, gpu, env, runtime, which, environ):
    spec = core_spec(cfg, environ)
    if spec is None:
        raise ContainerError("the core image is not enabled (sites.<site>.container / --container)")
    rt = runtime or find_runtime(environ, which)
    if rt is None:
        raise ContainerError("no container runtime found (apptainer, singularity, docker or podman); "
                             "install one or set BL_CONTAINER_RUNTIME")
    from common import REPO_ROOT
    cenv = core_environment(spec, environ, env)
    binds = core_binds(cfg, spec, [t for t in cmd if t != _PREFIX_SENTINEL] + list(cenv.values()))
    return build_command(rt, spec["image"], cmd, gpu=gpu, binds=binds, env=cenv,
                         workdir=str(REPO_ROOT)), rt


def core_command(cfg: dict, cmd: list[str], *, gpu: bool = False, env: dict | None = None,
                 runtime: str | None = None, which=shutil.which, environ=None) -> list[str]:
    """argv that runs `cmd` (e.g. ["python", ".../worker.py", ...]) inside the core image."""
    return _core_argv(cfg, cmd, gpu, env, runtime, which, environ)[0]


def core_prefix(cfg: dict, scan: list[str], *, gpu: bool = False, runtime: str | None = None,
                which=shutil.which, environ=None) -> list[str]:
    """Everything up to and including the image, so a batch script can append its own command:
    `eval "RUN=($BL_WORKER_PREFIX python)"`. `scan` is the worker command line, used only to find the
    folders to bind. apptainer/singularity only (docker's command position depends on the image)."""
    argv, rt = _core_argv(cfg, [_PREFIX_SENTINEL], gpu, None, runtime, which, environ)
    if rt not in _SIF_RUNTIMES:
        raise ContainerError(f"{rt} cannot be used for SLURM pilots; use apptainer or singularity "
                             "(or run with --scheduler local)")
    spec = core_spec(cfg, environ)
    # recompute binds with the real worker command line (config path, input files, ...)
    from common import REPO_ROOT
    cenv = core_environment(spec, environ)
    binds = core_binds(cfg, spec, list(scan) + list(cenv.values()))
    full = build_command(rt, spec["image"], [_PREFIX_SENTINEL], gpu=gpu, binds=binds, env=cenv,
                         workdir=str(REPO_ROOT))
    return full[:-1]


def ensure_core(cfg: dict, *, pull: bool = False, runner=subprocess.run, which=shutil.which,
                environ=None) -> str:
    """Image argument of the core image; pulled first when missing and pull=True."""
    spec = core_spec(cfg, environ)
    if spec is None:
        raise ContainerError("the core image is not enabled (sites.<site>.container / --container)")
    return ensure_image({"tools": {"core": spec}}, "core", pull=pull, runner=runner, which=which, environ=environ)


def ensure_image(cfg: dict, name: str, *, pull: bool = False, runner=subprocess.run,
                 which=shutil.which, environ=None) -> str:
    """Return the image argument for tool `name`; pull it first if missing and pull=True."""
    spec = tool_spec(cfg, name)
    rt = find_runtime(environ, which)
    if rt is None:
        raise ContainerError("no container runtime found (apptainer, singularity, docker or podman); "
                             "install one or set BL_CONTAINER_RUNTIME")
    image = spec["image"]
    img = image_for(rt, image)
    if rt in _SIF_RUNTIMES and not Path(img).exists():
        if not pull:
            raise ContainerError(f"image for '{name}' not found at {img}; run `bindopt pull` "
                                 "on a node with internet access")
        Path(img).parent.mkdir(parents=True, exist_ok=True)
        r = runner(pull_command(rt, image), capture_output=True, text=True)
        if r.returncode != 0:
            raise ContainerError(f"pull of {image} failed:\n{(r.stderr or r.stdout)[-800:]}")
    return img


def run_tool(cfg: dict, name: str, cmd: list[str], *, extra_binds=None, env: dict | None = None,
             cwd: str | None = None, runner=subprocess.run, which=shutil.which,
             environ=None, timeout: int | None = None):
    """Run `cmd` in tool `name`'s image. Returns the CompletedProcess (text mode, captured)."""
    spec = tool_spec(cfg, name)
    rt = find_runtime(environ, which)
    if rt is None:
        raise ContainerError("no container runtime found (apptainer, singularity, docker or podman)")
    merged_env = dict(spec.get("env") or {})
    merged_env.update(env or {})
    for k in ("BL_OFFLINE", "CUDA_VISIBLE_DEVICES"):  # pass through only what is set
        src = os.environ if environ is None else environ
        if k in src and k not in merged_env:
            merged_env[k] = src[k]
    argv = build_command(rt, spec["image"], cmd, gpu=bool(spec.get("gpu", False)),
                         binds=tool_binds(cfg, name, list(extra_binds or []) + auto_binds(cmd)),
                         env=merged_env, workdir=cwd)
    return runner(argv, capture_output=True, text=True, timeout=timeout)
