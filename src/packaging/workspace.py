import io
import json
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any

from app.schemas import DiffReport

JOB_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def validate_job_id(job_id: str) -> str:
    """Reject job IDs that could escape the workspaces directory."""
    if not JOB_ID_RE.match(job_id):
        raise ValueError(f"Invalid job_id format: {job_id!r}")
    return job_id


def _safe_job_dir(workspaces_dir: Path, job_id: str) -> Path:
    validate_job_id(job_id)
    root_resolved = workspaces_dir.resolve()
    job_dir = (root_resolved / job_id).resolve()
    if job_dir.parent != root_resolved:
        raise ValueError(f"Unsafe job directory resolution for job_id: {job_id!r}")
    return job_dir


def delete_workspace(workspaces_dir: Path, job_id: str) -> bool:
    """Safely remove a validated job workspace directory if it exists."""
    job_dir = _safe_job_dir(workspaces_dir, job_id)
    if not job_dir.exists():
        return False
    shutil.rmtree(job_dir)
    return True


def _safe_target_path(root: Path, rel_path: str) -> Path:
    """Resolve a relative path inside root, rejecting any path traversal."""
    if not rel_path or "\x00" in rel_path or "\\" in rel_path:
        raise ValueError(f"Unsafe relative path detected: {rel_path}")
    root_resolved = root.resolve()
    candidate = (root_resolved / rel_path).resolve()
    if root_resolved not in candidate.parents:
        raise ValueError(f"Unsafe relative path detected: {rel_path}")
    return candidate


def write_workspace(
    workspaces_dir: Path,
    job_id: str,
    files: dict[str, str],
    diff_report: DiffReport,
    stage_logs: list[str],
    status: str,
    binary_files: dict[str, bytes] | None = None,
) -> Path:
    """Write generated files, optional binary artifacts, diff_report.json, and metadata."""
    job_dir = _safe_job_dir(workspaces_dir, job_id)
    project_dir = job_dir / "repo"
    project_dir.mkdir(parents=True, exist_ok=True)

    for rel_path, content in files.items():
        target = _safe_target_path(project_dir, rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    all_generated = set(files.keys())
    for rel_path, raw_data in (binary_files or {}).items():
        target = _safe_target_path(project_dir, rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw_data)
        all_generated.add(rel_path)

    diff_json = diff_report.model_dump_json(indent=2)
    (job_dir / "diff_report.json").write_text(diff_json, encoding="utf-8")
    (project_dir / "diff_report.json").write_text(diff_json, encoding="utf-8")

    meta: dict[str, Any] = {
        "job_id": job_id,
        "status": status,
        "stage_logs": stage_logs,
        "generated_files": sorted(all_generated),
    }
    (job_dir / "job_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return job_dir


def load_job_state(workspaces_dir: Path, job_id: str) -> dict[str, Any]:
    """Load persisted job metadata, diff report, and file previews."""
    job_dir = _safe_job_dir(workspaces_dir, job_id)
    meta_path = job_dir / "job_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Job {job_id} not found")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    diff_data = json.loads((job_dir / "diff_report.json").read_text(encoding="utf-8"))
    diff_report = DiffReport.model_validate(diff_data)

    project_dir = job_dir / "repo"
    previews: dict[str, str] = {}
    for rel_path in meta.get("generated_files", []):
        file_path = _safe_target_path(project_dir, rel_path)
        if file_path.exists():
            if file_path.suffix.lower() in {".pkl", ".joblib", ".pt", ".pth", ".h5", ".onnx"}:
                size = file_path.stat().st_size
                previews[rel_path] = f"[Binary model artifact: {size} bytes]"
            else:
                try:
                    text = file_path.read_text(encoding="utf-8")
                    previews[rel_path] = text[:1200]
                except UnicodeDecodeError:
                    previews[rel_path] = f"[Binary file: {file_path.stat().st_size} bytes]"

    return {
        "meta": meta,
        "diff_report": diff_report,
        "previews": previews,
        "project_dir": project_dir,
    }


def read_workspace_file(workspaces_dir: Path, job_id: str, rel_path: str) -> tuple[str, bool, int]:
    """Safely read full text of a generated file, or return metadata summary for binary artifacts."""
    job_dir = _safe_job_dir(workspaces_dir, job_id)
    project_dir = job_dir / "repo"
    if not project_dir.exists():
        raise FileNotFoundError(f"Job {job_id} not found")
    target = _safe_target_path(project_dir, rel_path)
    if not target.is_file():
        raise FileNotFoundError(f"File {rel_path} not found in job {job_id}")
    raw = target.read_bytes()
    size = len(raw)
    if target.suffix.lower() in {".pkl", ".joblib", ".pt", ".pth", ".h5", ".onnx"}:
        return (
            f"# Binary model artifact: {rel_path}\n# Size: {size} bytes\n# Use 'Download .zip' to export this artifact.\n",
            True,
            size,
        )
    try:
        return raw.decode("utf-8"), False, size
    except UnicodeDecodeError:
        return f"[Binary file: {rel_path} ({size} bytes)]\n", True, size


def create_workspace_zip(workspaces_dir: Path, job_id: str) -> Path:
    """Package workspaces/<job_id>/repo into a downloadable zip archive."""
    job_dir = _safe_job_dir(workspaces_dir, job_id)
    project_dir = job_dir / "repo"
    if not project_dir.exists():
        raise FileNotFoundError(f"Workspace for job {job_id} not found")

    skip_parts = {"__pycache__", ".pytest_cache", "mlruns"}
    zip_path = job_dir / f"{job_id}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(project_dir.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(project_dir)
            if any(part in skip_parts for part in rel.parts) or path.suffix == ".pyc":
                continue
            zf.write(path, arcname=rel.as_posix())

    return zip_path


def restore_workspace_from_zip_bytes(
    workspaces_dir: Path,
    job_id: str,
    zip_bytes: bytes,
    diff_report: DiffReport | None = None,
    stage_logs: list[str] | None = None,
    status: str = "completed",
) -> Path:
    """Safely rehydrate an ephemeral job workspace directory from an archived zip blob."""
    job_dir = _safe_job_dir(workspaces_dir, job_id)
    project_dir = job_dir / "repo"
    project_dir.mkdir(parents=True, exist_ok=True)
    extracted_files: list[str] = []

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            # Reject symlinks embedded in archive
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                continue
            rel_name = info.filename
            target = _safe_target_path(project_dir, rel_name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_f:
                target.write_bytes(src_f.read())
            extracted_files.append(rel_name)

    diff_path = job_dir / "diff_report.json"
    if diff_report is not None:
        diff_path.write_text(diff_report.model_dump_json(indent=2), encoding="utf-8")
    elif (project_dir / "diff_report.json").is_file():
        diff_path.write_text(
            (project_dir / "diff_report.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )

    meta: dict[str, Any] = {
        "job_id": job_id,
        "status": status,
        "stage_logs": list(stage_logs or []),
        "generated_files": sorted(set(extracted_files)),
    }
    (job_dir / "job_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return job_dir
