import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from src.verifier.schemas import VerifierConfig

IMAGE_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,200}$")
MEM_RE = re.compile(r"^[0-9]+[bkmgBKMG]?$")
CPU_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)?$")
START_MARKER = "===VERIFIER_SNAPSHOT_START==="
END_MARKER = "===VERIFIER_SNAPSHOT_END==="


@dataclass
class ContainerRunResult:
    ok: bool
    sandbox_available: bool
    snapshot: dict[str, Any] | None = None
    error: str = ""


def _safe_extract_zip(zip_path: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError(f"Symlink entry rejected in refactored zip: {info.filename}")
            rel = Path(info.filename)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Unsafe path in refactored zip: {info.filename}")
            target = (dest_resolved / rel).resolve()
            if dest_resolved not in target.parents and target != dest_resolved:
                raise ValueError(f"Zip-slip path rejected: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(info))


def check_docker_sandbox(image: str) -> tuple[bool, str]:
    """Verify Docker CLI, daemon, and verifier image availability (never executes untrusted code)."""
    if not IMAGE_NAME_RE.match(image):
        return (False, f"Invalid verifier image name: {image!r}")
    if shutil.which("docker") is None:
        return (False, "Docker CLI not found; refusing to run untrusted code on the host.")
    try:
        info = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if info.returncode != 0:
            return (False, "Docker daemon is not running; refusing to run untrusted code on the host.")
        img = subprocess.run(
            ["docker", "image", "inspect", image],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if img.returncode != 0:
            return (
                False,
                f"Verifier image '{image}' is not built. Run: docker build -t {image} -f Dockerfile.verifier .",
            )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return (False, f"Docker check failed ({type(exc).__name__}); refusing host execution.")
    return (True, "ok")


def build_verifier_docker_command(
    stage_dir: Path,
    mode: Literal["notebook", "refactored"],
    cfg: VerifierConfig,
) -> list[str]:
    if not IMAGE_NAME_RE.match(cfg.sandbox_image):
        raise ValueError(f"Invalid sandbox image: {cfg.sandbox_image!r}")
    if not MEM_RE.match(cfg.memory_limit):
        raise ValueError(f"Invalid memory limit: {cfg.memory_limit!r}")
    if not CPU_RE.match(cfg.cpus):
        raise ValueError(f"Invalid cpu limit: {cfg.cpus!r}")
    return [
        "docker",
        "run",
        "--rm",
        "--network=none",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=256m",  # nosec B108 - isolated container tmpfs mount, not host /tmp
        f"--memory={cfg.memory_limit}",
        f"--cpus={cfg.cpus}",
        "--pids-limit=128",
        "--cap-drop=ALL",
        "--security-opt",
        "no-new-privileges",
        "--user",
        "10001:10001",
        "-e",
        f"PYTHONHASHSEED={cfg.seed}",
        "-e",
        "OMP_NUM_THREADS=1",
        "-e",
        "OPENBLAS_NUM_THREADS=1",
        "-e",
        "MKL_NUM_THREADS=1",
        "-e",
        "NUMEXPR_NUM_THREADS=1",
        "-e",
        "XGBOOST_NUM_THREADS=1",
        "-v",
        f"{stage_dir.resolve()}:/workspace:ro",
        cfg.sandbox_image,
        mode,
    ]


def _parse_snapshot_stdout(stdout: str) -> dict[str, Any]:
    s_idx = stdout.rfind(START_MARKER)
    e_idx = stdout.rfind(END_MARKER)
    if s_idx == -1 or e_idx == -1 or e_idx <= s_idx:
        raise ValueError("Container did not emit a valid verifier snapshot payload.")
    raw = stdout[s_idx + len(START_MARKER) : e_idx].strip()
    return json.loads(raw)


def prepare_stage_workspace(
    dest: Path,
    notebook_path: Path,
    refactored_path: Path,
    dataset_path: Path,
    cfg: VerifierConfig,
) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(notebook_path, dest / "original.ipynb")
    shutil.copy2(dataset_path, dest / cfg.dataset_filename)
    (dest / "config.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")

    ref_dest = dest / "refactored"
    ref_dest.mkdir(parents=True, exist_ok=True)
    if refactored_path.is_dir():
        shutil.copytree(refactored_path, ref_dest, dirs_exist_ok=True)
    elif refactored_path.suffix.lower() == ".zip":
        _safe_extract_zip(refactored_path, ref_dest)
    else:
        raise ValueError("refactored_path must be a directory or a .zip archive.")


def run_in_verifier_sandbox(
    stage_dir: Path,
    mode: Literal["notebook", "refactored"],
    cfg: VerifierConfig,
) -> ContainerRunResult:
    cmd = build_verifier_docker_command(stage_dir, mode=mode, cfg=cfg)
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=cfg.timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return ContainerRunResult(
            ok=False,
            sandbox_available=True,
            error=f"Verifier container ({mode}) timed out after {cfg.timeout_seconds}s.",
        )
    except OSError as exc:
        return ContainerRunResult(
            ok=False,
            sandbox_available=False,
            error=f"Failed to launch Docker sandbox: {type(exc).__name__}",
        )

    try:
        payload = _parse_snapshot_stdout(proc.stdout)
    except ValueError as exc:
        tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-1000:]
        return ContainerRunResult(
            ok=False,
            sandbox_available=True,
            error=f"{exc} Output tail: {tail}",
        )

    if not payload.get("ok"):
        return ContainerRunResult(
            ok=False,
            sandbox_available=True,
            error=str(payload.get("error") or f"Container run ({mode}) failed."),
        )
    return ContainerRunResult(ok=True, sandbox_available=True, snapshot=payload["snapshot"])


def stage_and_run_all(
    notebook_path: Path,
    refactored_path: Path,
    dataset_path: Path,
    cfg: VerifierConfig,
) -> tuple[bool, str, ContainerRunResult | None, ContainerRunResult | None, ContainerRunResult | None]:
    """Run original notebook twice (for determinism) and refactored repo once in Docker."""
    available, reason = check_docker_sandbox(cfg.sandbox_image)
    if not available:
        return (False, reason, None, None, None)

    with tempfile.TemporaryDirectory(prefix="mlops-verifier-") as tmp:
        stage_dir = Path(tmp)
        prepare_stage_workspace(stage_dir, notebook_path, refactored_path, dataset_path, cfg)
        nb_run_1 = run_in_verifier_sandbox(stage_dir, "notebook", cfg)
        if not nb_run_1.ok:
            return (True, nb_run_1.error, nb_run_1, None, None)
        nb_run_2 = run_in_verifier_sandbox(stage_dir, "notebook", cfg)
        if not nb_run_2.ok:
            return (True, nb_run_2.error, nb_run_1, nb_run_2, None)
        ref_run = run_in_verifier_sandbox(stage_dir, "refactored", cfg)
        return (True, ref_run.error, nb_run_1, nb_run_2, ref_run)
