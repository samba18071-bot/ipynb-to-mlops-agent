import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.schemas import DiffReport
from src.packaging.workspace import validate_job_id


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobStore:
    """Thread-safe SQLite store tracking pipeline job lifecycle and live stage logs."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    notebook_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    current_stage TEXT NOT NULL DEFAULT 'queued',
                    stage_logs_json TEXT NOT NULL DEFAULT '[]',
                    warnings_json TEXT NOT NULL DEFAULT '[]',
                    generated_files_json TEXT NOT NULL DEFAULT '[]',
                    diff_report_json TEXT,
                    error TEXT,
                    pr_url TEXT,
                    pr_number INTEGER,
                    branch_name TEXT,
                    head_sha TEXT,
                    ci_status TEXT,
                    ci_summary_json TEXT NOT NULL DEFAULT '[]',
                    ci_run_url TEXT,
                    ci_gate_active INTEGER NOT NULL DEFAULT 0,
                    owner_id TEXT NOT NULL DEFAULT 'local',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS api_keys (
                    key_hash TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    is_admin INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )
            existing_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()
            }
            migrations = [
                ("pr_url", "TEXT"),
                ("pr_number", "INTEGER"),
                ("branch_name", "TEXT"),
                ("head_sha", "TEXT"),
                ("ci_status", "TEXT"),
                ("ci_summary_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("ci_run_url", "TEXT"),
                ("ci_gate_active", "INTEGER NOT NULL DEFAULT 0"),
                ("owner_id", "TEXT NOT NULL DEFAULT 'local'"),
            ]
            for col_name, col_type in migrations:
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE jobs ADD COLUMN {col_name} {col_type}")
            conn.commit()

    def ping(self) -> bool:
        try:
            with self._lock, self._connect() as conn:
                conn.execute("SELECT 1").fetchone()
            return True
        except Exception:
            return False

    def create_api_key(
        self,
        key_hash: str,
        tenant_id: str,
        display_name: str,
        is_admin: bool = False,
    ) -> None:
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO api_keys (key_hash, tenant_id, display_name, is_admin, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (key_hash, tenant_id, display_name, 1 if is_admin else 0, now),
            )
            conn.commit()

    def lookup_api_key(self, key_hash: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT key_hash, tenant_id, display_name, is_admin, created_at FROM api_keys WHERE key_hash = ?",
                (key_hash,),
            ).fetchone()
        return dict(row) if row else None

    def create_job(
        self,
        job_id: str,
        notebook_name: str,
        status: str = "queued",
        owner_id: str = "local",
    ) -> None:
        validate_job_id(job_id)
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, notebook_name, status, current_stage,
                    stage_logs_json, warnings_json, generated_files_json,
                    owner_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, '[]', '[]', '[]', ?, ?, ?)
                """,
                (job_id, notebook_name, status, status, owner_id, now, now),
            )
            conn.commit()

    def update_stage(
        self,
        job_id: str,
        stage: str,
        stage_logs: list[str],
        status: str = "running",
        warnings: list[str] | None = None,
    ) -> None:
        validate_job_id(job_id)
        now = _utc_now()
        with self._lock, self._connect() as conn:
            if warnings is not None:
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = ?, current_stage = ?, stage_logs_json = ?,
                        warnings_json = ?, updated_at = ?
                    WHERE job_id = ?
                    """,
                    (
                        status,
                        stage,
                        json.dumps(stage_logs),
                        json.dumps(warnings),
                        now,
                        job_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = ?, current_stage = ?, stage_logs_json = ?, updated_at = ?
                    WHERE job_id = ?
                    """,
                    (status, stage, json.dumps(stage_logs), now, job_id),
                )
            conn.commit()

    def complete_job(
        self,
        job_id: str,
        status: str,
        stage_logs: list[str],
        generated_files: list[str],
        diff_report: DiffReport,
    ) -> None:
        validate_job_id(job_id)
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = ?, current_stage = 'done', stage_logs_json = ?,
                    warnings_json = ?, generated_files_json = ?,
                    diff_report_json = ?, error = NULL, updated_at = ?
                WHERE job_id = ?
                """,
                (
                    status,
                    json.dumps(stage_logs),
                    json.dumps(diff_report.warnings),
                    json.dumps(generated_files),
                    diff_report.model_dump_json(),
                    now,
                    job_id,
                ),
            )
            conn.commit()

    def fail_job(self, job_id: str, error: str, stage_logs: list[str] | None = None) -> None:
        validate_job_id(job_id)
        now = _utc_now()
        with self._lock, self._connect() as conn:
            if stage_logs is not None:
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'failed', current_stage = 'failed',
                        stage_logs_json = ?, error = ?, updated_at = ?
                    WHERE job_id = ?
                    """,
                    (json.dumps(stage_logs), error[:500], now, job_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'failed', current_stage = 'failed',
                        error = ?, updated_at = ?
                    WHERE job_id = ?
                    """,
                    (error[:500], now, job_id),
                )
            conn.commit()

    def ensure_job_from_disk(
        self,
        job_id: str,
        notebook_name: str,
        status: str,
        stage_logs: list[str],
        generated_files: list[str],
        diff_report: DiffReport,
    ) -> None:
        """Insert a legacy disk-only job into SQLite if it does not yet exist."""
        validate_job_id(job_id)
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO jobs (
                    job_id, notebook_name, status, current_stage,
                    stage_logs_json, warnings_json, generated_files_json,
                    diff_report_json, created_at, updated_at
                ) VALUES (?, ?, ?, 'done', ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    notebook_name,
                    status,
                    json.dumps(stage_logs),
                    json.dumps(diff_report.warnings),
                    json.dumps(generated_files),
                    diff_report.model_dump_json(),
                    now,
                    now,
                ),
            )
            conn.commit()

    def update_ci_state(
        self,
        job_id: str,
        status: str,
        current_stage: str,
        ci_status: str,
        pr_url: str | None = None,
        pr_number: int | None = None,
        branch_name: str | None = None,
        head_sha: str | None = None,
        ci_summary: list[dict[str, str]] | None = None,
        ci_run_url: str | None = None,
        ci_gate_active: bool | None = None,
        append_log: str | None = None,
    ) -> None:
        validate_job_id(job_id)
        now = _utc_now()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                return
            logs = json.loads(row["stage_logs_json"])
            if append_log and (not logs or logs[-1] != append_log):
                logs.append(append_log)
            conn.execute(
                """
                UPDATE jobs
                SET status = ?,
                    current_stage = ?,
                    stage_logs_json = ?,
                    pr_url = COALESCE(?, pr_url),
                    pr_number = COALESCE(?, pr_number),
                    branch_name = COALESCE(?, branch_name),
                    head_sha = COALESCE(?, head_sha),
                    ci_status = ?,
                    ci_summary_json = COALESCE(?, ci_summary_json),
                    ci_run_url = COALESCE(?, ci_run_url),
                    ci_gate_active = COALESCE(?, ci_gate_active),
                    updated_at = ?
                WHERE job_id = ?
                """,
                (
                    status,
                    current_stage,
                    json.dumps(logs),
                    pr_url,
                    pr_number,
                    branch_name,
                    head_sha,
                    ci_status,
                    json.dumps(ci_summary) if ci_summary is not None else None,
                    ci_run_url,
                    (1 if ci_gate_active else 0) if ci_gate_active is not None else None,
                    now,
                    job_id,
                ),
            )
            conn.commit()

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        diff_raw = row["diff_report_json"]
        diff_report = DiffReport.model_validate_json(diff_raw) if diff_raw else None
        return {
            "job_id": row["job_id"],
            "notebook_name": row["notebook_name"],
            "status": row["status"],
            "current_stage": row["current_stage"],
            "stage_logs": json.loads(row["stage_logs_json"]),
            "warnings": json.loads(row["warnings_json"]),
            "generated_files": json.loads(row["generated_files_json"]),
            "diff_report": diff_report,
            "error": row["error"],
            "pr_url": row["pr_url"],
            "pr_number": row["pr_number"],
            "branch_name": row["branch_name"],
            "head_sha": row["head_sha"],
            "ci_status": row["ci_status"],
            "ci_summary": json.loads(row["ci_summary_json"] or "[]"),
            "ci_run_url": row["ci_run_url"],
            "ci_gate_active": bool(row["ci_gate_active"]),
            "owner_id": row["owner_id"] if "owner_id" in row.keys() else "local",
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        validate_job_id(job_id)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        return self._row_to_dict(row) if row else None

    def list_jobs(self, limit: int = 50, owner_id: str | None = None) -> list[dict[str, Any]]:
        safe_limit = max(1, min(limit, 200))
        with self._lock, self._connect() as conn:
            if owner_id is not None:
                rows = conn.execute(
                    "SELECT * FROM jobs WHERE owner_id = ? ORDER BY updated_at DESC LIMIT ?",
                    (owner_id, safe_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM jobs ORDER BY updated_at DESC LIMIT ?",
                    (safe_limit,),
                ).fetchall()
        return [self._row_to_dict(r) for r in rows]
