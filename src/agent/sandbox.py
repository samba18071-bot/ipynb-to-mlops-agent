import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

IMAGE_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,200}$")


@dataclass
class SandboxResult:
    executed: bool
    passed: bool
    output: str


def build_sandbox_command(
    project_dir: Path,
    image: str,
    timeout_seconds: int = 60,
) -> list[str]:
    """Build a hardened, network-isolated Docker command to smoke-test generated code."""
    if not IMAGE_NAME_RE.match(image):
        raise ValueError(f"Invalid sandbox image reference: {image!r}")
    resolved = str(project_dir.resolve())
    return [
        "docker",
        "run",
        "--rm",
        "--network=none",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=128m",  # nosec B108 - isolated container tmpfs mount, not host /tmp
        "--memory=512m",
        "--cpus=1",
        "--pids-limit=128",
        "--cap-drop=ALL",
        "--security-opt",
        "no-new-privileges",
        "--user",
        "10001:10001",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "HOME=/tmp",
        "-v",
        f"{resolved}:/workspace:ro",
        "-w",
        "/workspace",
        "--entrypoint",
        "pytest",
        image,
        "-q",
        "-o",
        "cache_dir=/tmp/pytest_cache",
        "tests/test_smoke.py",
    ]


def run_sandbox_smoke_tests(
    files: dict[str, str],
    image: str,
    timeout_seconds: int = 60,
    binary_files: dict[str, bytes] | None = None,
) -> SandboxResult:
    """Execute generated smoke tests strictly inside an isolated Docker container."""
    if shutil.which("docker") is None:
        return SandboxResult(
            executed=False,
            passed=False,
            output="Docker CLI not found; sandbox verification skipped.",
        )

    with tempfile.TemporaryDirectory(prefix="mlops-sandbox-") as tmp:
        tmp_root = Path(tmp)
        for rel_path, content in files.items():
            target = (tmp_root / rel_path).resolve()
            if tmp_root.resolve() not in target.parents:
                return SandboxResult(
                    executed=False,
                    passed=False,
                    output=f"Unsafe path rejected before sandbox mount: {rel_path}",
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        for rel_path, raw_data in (binary_files or {}).items():
            target = (tmp_root / rel_path).resolve()
            if tmp_root.resolve() not in target.parents:
                return SandboxResult(
                    executed=False,
                    passed=False,
                    output=f"Unsafe binary path rejected before sandbox mount: {rel_path}",
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw_data)

        cmd = build_sandbox_command(tmp_root, image=image, timeout_seconds=timeout_seconds)
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(
                executed=True,
                passed=False,
                output=f"Sandbox verification timed out after {timeout_seconds}s.",
            )
        except OSError as exc:
            return SandboxResult(
                executed=False,
                passed=False,
                output=f"Failed to invoke Docker sandbox: {type(exc).__name__}",
            )

        combined = (proc.stdout + "\n" + proc.stderr).strip()
        tail = combined[-2000:] if len(combined) > 2000 else combined
        return SandboxResult(
            executed=True,
            passed=proc.returncode == 0,
            output=tail,
        )
