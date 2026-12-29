import importlib
import json
import sqlite3
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.schemas import DiffReport
from src.packaging.workspace import validate_job_id


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobStore:
    """Thread-safe dual-backend job & API-key store (SQLite locally, PostgreSQL via DATABASE_URL)."""

    def __init__(self, db_path: Path, database_url: str | None = None) -> None:
        self._db_path = db_path
        clean_url = (database_url or "").strip()
        self._is_postgres = clean_url.startswith(("postgresql://", "postgres://"))
        self._database_url = clean_url if self._is_postgres else None
        self._ph = "%s" if self._is_postgres else "?"
        self._psycopg: Any = None
        self._dict_row: Any = None
        if self._is_postgres:
            self._psycopg = importlib.import_module("psycopg")
            rows_mod = importlib.import_module("psycopg.rows")
            self._dict_row = rows_mod.dict_row
        else:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    @property
    def backend_name(self) -> str:
        return "postgres" if self._is_postgres else "sqlite"

    def _connect(self) -> Any:
        if self._is_postgres:
            return self._psycopg.connect(self._database_url, row_factory=self._dict_row)
        conn = sqlite3.connect(str(self._db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _exec(self, conn: Any, sql: str, params: tuple[Any, ...] = ()) -> Any:
        if self._is_postgres:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                return cur
        return conn.execute(sql, params)

    def _fetchone(self, conn: Any, sql: str, params: tuple[Any, ...] = ()) -> Any:
        if self._is_postgres:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                return cur.fetchone()
        return conn.execute(sql, params).fetchone()

    def _fetchall(self, conn: Any, sql: str, params: tuple[Any, ...] = ()) -> list[Any]:
        if self._is_postgres:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                return list(cur.fetchall())
        return list(conn.execute(sql, params).fetchall())

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            self._exec(
                conn,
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
                    pipeline_mode TEXT NOT NULL DEFAULT 'mlops',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """,
            )
            self._exec(
                conn,
                """
                CREATE TABLE IF NOT EXISTS api_keys (
                    key_hash TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    is_admin INTEGER NOT NULL DEFAULT 0,
                    role TEXT NOT NULL DEFAULT 'owner',
                    scopes_json TEXT NOT NULL DEFAULT '["*"]',
                    created_at TEXT NOT NULL
                )
                """,
            )
            self._exec(
                conn,
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    event_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    resource TEXT NOT NULL,
                    status TEXT NOT NULL,
                    request_id TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                )
                """,
            )
            self._exec(
                conn,
                """
                CREATE TABLE IF NOT EXISTS tenant_plans (
                    tenant_id TEXT PRIMARY KEY,
                    plan TEXT NOT NULL DEFAULT 'free',
                    stripe_customer_id TEXT,
                    updated_at TEXT NOT NULL
                )
                """,
            )
            self._exec(
                conn,
                """
                CREATE TABLE IF NOT EXISTS usage_events (
                    tenant_id TEXT NOT NULL,
                    metric TEXT NOT NULL,
                    period_ym TEXT NOT NULL,
                    count INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (tenant_id, metric, period_ym)
                )
                """,
            )
            self._exec(
                conn,
                """
                CREATE TABLE IF NOT EXISTS tenant_secrets (
                    tenant_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    ciphertext TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (tenant_id, kind)
                )
                """,
            )
            if not self._is_postgres:
                existing_cols = {
                    row["name"] for row in self._fetchall(conn, "PRAGMA table_info(jobs)")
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
                    ("pipeline_mode", "TEXT NOT NULL DEFAULT 'mlops'"),
                ]
                for col_name, col_type in migrations:
                    if col_name not in existing_cols:
                        self._exec(conn, f"ALTER TABLE jobs ADD COLUMN {col_name} {col_type}")
                key_cols = {
                    row["name"] for row in self._fetchall(conn, "PRAGMA table_info(api_keys)")
                }
                if "role" not in key_cols:
                    self._exec(conn, "ALTER TABLE api_keys ADD COLUMN role TEXT NOT NULL DEFAULT 'owner'")
                if "scopes_json" not in key_cols:
                    self._exec(conn, """ALTER TABLE api_keys ADD COLUMN scopes_json TEXT NOT NULL DEFAULT '["*"]'""")
            conn.commit()

    def ping(self) -> bool:
        try:
            with self._lock, self._connect() as conn:
                self._fetchone(conn, "SELECT 1")
            return True
        except Exception:
            return False

    def export_sqlite_bytes(self) -> bytes | None:
        """Create an atomic consistent SQLite snapshot using the SQLite backup API."""
        if self._is_postgres or not self._db_path.is_file():
            return None
        tmp_path: Path | None = None
        with self._lock:
            try:
                with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
                    tmp_path = Path(tf.name)
                src = sqlite3.connect(str(self._db_path), timeout=30.0)
                dst = sqlite3.connect(str(tmp_path), timeout=30.0)
                try:
                    src.backup(dst)
                finally:
                    dst.close()
                    src.close()
                return tmp_path.read_bytes()
            finally:
                if tmp_path is not None and tmp_path.exists():
                    tmp_path.unlink()

    def set_tenant_secret(self, tenant_id: str, kind: str, ciphertext: str) -> None:
        now = _utc_now()
        p = self._ph
        with self._lock, self._connect() as conn:
            self._exec(
                conn,
                f"INSERT INTO tenant_secrets (tenant_id, kind, ciphertext, updated_at) "
                f"VALUES ({p}, {p}, {p}, {p}) "
                f"ON CONFLICT (tenant_id, kind) DO UPDATE SET ciphertext = EXCLUDED.ciphertext, updated_at = EXCLUDED.updated_at",
                (tenant_id, kind, ciphertext, now),
            )
            conn.commit()

    def get_tenant_secret(self, tenant_id: str, kind: str) -> str | None:
        p = self._ph
        with self._lock, self._connect() as conn:
            row = self._fetchone(
                conn,
                f"SELECT ciphertext FROM tenant_secrets WHERE tenant_id = {p} AND kind = {p}",
                (tenant_id, kind),
            )
        return str(row["ciphertext"]) if row else None

    def delete_tenant_secret(self, tenant_id: str, kind: str) -> None:
        p = self._ph
        with self._lock, self._connect() as conn:
            self._exec(
                conn,
                f"DELETE FROM tenant_secrets WHERE tenant_id = {p} AND kind = {p}",
                (tenant_id, kind),
            )
            conn.commit()

    def delete_job(self, job_id: str) -> bool:
        validate_job_id(job_id)
        p = self._ph
        with self._lock, self._connect() as conn:
            cur = self._exec(conn, f"DELETE FROM jobs WHERE job_id = {p}", (job_id,))
            deleted = (cur.rowcount or 0) > 0
            conn.commit()
        return deleted

    def update_diff_report(self, job_id: str, diff_report: DiffReport) -> None:
        validate_job_id(job_id)
        now = _utc_now()
        p = self._ph
        with self._lock, self._connect() as conn:
            self._exec(
                conn,
                f"UPDATE jobs SET diff_report_json = {p}, warnings_json = {p}, updated_at = {p} WHERE job_id = {p}",
                (diff_report.model_dump_json(), json.dumps(diff_report.warnings), now, job_id),
            )
            conn.commit()

    def create_api_key(
        self,
        key_hash: str,
        tenant_id: str,
        display_name: str,
        is_admin: bool = False,
        role: str = "owner",
        scopes: list[str] | None = None,
    ) -> None:
        now = _utc_now()
        p = self._ph
        scopes_str = json.dumps(scopes if scopes is not None else ["*"])
        with self._lock, self._connect() as conn:
            self._exec(
                conn,
                f"INSERT INTO api_keys (key_hash, tenant_id, display_name, is_admin, role, scopes_json, created_at) "
                f"VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p})",
                (key_hash, tenant_id, display_name, 1 if is_admin else 0, role, scopes_str, now),
            )
            conn.commit()

    def lookup_api_key(self, key_hash: str) -> dict[str, Any] | None:
        p = self._ph
        with self._lock, self._connect() as conn:
            row = self._fetchone(
                conn,
                f"SELECT key_hash, tenant_id, display_name, is_admin, role, scopes_json, created_at FROM api_keys WHERE key_hash = {p}",
                (key_hash,),
            )
        return dict(row) if row else None

    def list_api_keys(self, tenant_id: str) -> list[dict[str, Any]]:
        p = self._ph
        with self._lock, self._connect() as conn:
            rows = self._fetchall(
                conn,
                f"SELECT key_hash, display_name, is_admin, role, scopes_json, created_at FROM api_keys WHERE tenant_id = {p} ORDER BY created_at DESC",
                (tenant_id,),
            )
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            out.append(
                {
                    "key_id": str(d["key_hash"])[:16],
                    "key_hash": str(d["key_hash"]),
                    "display_name": str(d["display_name"]),
                    "role": str(d.get("role") or "owner"),
                    "scopes": json.loads(d.get("scopes_json") or '["*"]'),
                    "created_at": str(d["created_at"]),
                }
            )
        return out

    def revoke_api_key(self, tenant_id: str, key_id_prefix: str) -> bool:
        p = self._ph
        with self._lock, self._connect() as conn:
            cur = self._exec(
                conn,
                f"DELETE FROM api_keys WHERE tenant_id = {p} AND (key_hash = {p} OR key_hash LIKE {p})",
                (tenant_id, key_id_prefix, f"{key_id_prefix}%"),
            )
            deleted = (cur.rowcount or 0) > 0
            conn.commit()
        return deleted

    def record_audit_event(
        self,
        event_id: str,
        tenant_id: str,
        actor: str,
        action: str,
        resource: str,
        status: str = "ok",
        request_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        now = _utc_now()
        p = self._ph
        with self._lock, self._connect() as conn:
            self._exec(
                conn,
                f"INSERT INTO audit_logs (event_id, tenant_id, actor, action, resource, status, request_id, metadata_json, created_at) "
                f"VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p})",
                (event_id, tenant_id, actor, action, resource, status, request_id, json.dumps(metadata or {}), now),
            )
            conn.commit()

    def list_audit_events(self, tenant_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        safe_limit = max(1, min(limit, 500))
        p = self._ph
        with self._lock, self._connect() as conn:
            if tenant_id is not None:
                rows = self._fetchall(
                    conn,
                    f"SELECT * FROM audit_logs WHERE tenant_id = {p} ORDER BY created_at DESC LIMIT {p}",
                    (tenant_id, safe_limit),
                )
            else:
                rows = self._fetchall(
                    conn,
                    f"SELECT * FROM audit_logs ORDER BY created_at DESC LIMIT {p}",
                    (safe_limit,),
                )
        return [
            {
                "event_id": r["event_id"],
                "tenant_id": r["tenant_id"],
                "actor": r["actor"],
                "action": r["action"],
                "resource": r["resource"],
                "status": r["status"],
                "request_id": r["request_id"],
                "metadata": json.loads(r["metadata_json"] or "{}"),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def get_tenant_plan(self, tenant_id: str, default_plan: str = "free") -> dict[str, Any]:
        p = self._ph
        with self._lock, self._connect() as conn:
            row = self._fetchone(
                conn,
                f"SELECT tenant_id, plan, stripe_customer_id, updated_at FROM tenant_plans WHERE tenant_id = {p}",
                (tenant_id,),
            )
        if row:
            return dict(row)
        return {"tenant_id": tenant_id, "plan": default_plan, "stripe_customer_id": None, "updated_at": ""}

    def set_tenant_plan(self, tenant_id: str, plan: str, stripe_customer_id: str | None = None) -> None:
        now = _utc_now()
        p = self._ph
        with self._lock, self._connect() as conn:
            self._exec(
                conn,
                f"INSERT INTO tenant_plans (tenant_id, plan, stripe_customer_id, updated_at) "
                f"VALUES ({p}, {p}, {p}, {p}) "
                f"ON CONFLICT (tenant_id) DO UPDATE SET plan = EXCLUDED.plan, "
                f"stripe_customer_id = COALESCE(EXCLUDED.stripe_customer_id, tenant_plans.stripe_customer_id), "
                f"updated_at = EXCLUDED.updated_at",
                (tenant_id, plan, stripe_customer_id, now),
            )
            conn.commit()

    def increment_usage(self, tenant_id: str, metric: str, period_ym: str, amount: int = 1) -> int:
        p = self._ph
        with self._lock, self._connect() as conn:
            self._exec(
                conn,
                f"INSERT INTO usage_events (tenant_id, metric, period_ym, count) "
                f"VALUES ({p}, {p}, {p}, {p}) "
                f"ON CONFLICT (tenant_id, metric, period_ym) DO UPDATE SET count = usage_events.count + EXCLUDED.count",
                (tenant_id, metric, period_ym, amount),
            )
            row = self._fetchone(
                conn,
                f"SELECT count FROM usage_events WHERE tenant_id = {p} AND metric = {p} AND period_ym = {p}",
                (tenant_id, metric, period_ym),
            )
            conn.commit()
        return int(row["count"]) if row else amount

    def get_usage_summary(self, tenant_id: str, period_ym: str) -> dict[str, int]:
        p = self._ph
        with self._lock, self._connect() as conn:
            rows = self._fetchall(
                conn,
                f"SELECT metric, count FROM usage_events WHERE tenant_id = {p} AND period_ym = {p}",
                (tenant_id, period_ym),
            )
        return {str(r["metric"]): int(r["count"]) for r in rows}

    def purge_expired_jobs(self, cutoff_iso: str) -> list[str]:
        p = self._ph
        with self._lock, self._connect() as conn:
            rows = self._fetchall(conn, f"SELECT job_id FROM jobs WHERE updated_at < {p}", (cutoff_iso,))
            ids = [str(r["job_id"]) for r in rows]
            if ids:
                self._exec(conn, f"DELETE FROM jobs WHERE updated_at < {p}", (cutoff_iso,))
            conn.commit()
        return ids

    def create_job(
        self,
        job_id: str,
        notebook_name: str,
        status: str = "queued",
        owner_id: str = "local",
        pipeline_mode: str = "mlops",
    ) -> None:
        validate_job_id(job_id)
        now = _utc_now()
        p = self._ph
        with self._lock, self._connect() as conn:
            self._exec(
                conn,
                f"INSERT INTO jobs (job_id, notebook_name, status, current_stage, "
                f"stage_logs_json, warnings_json, generated_files_json, owner_id, pipeline_mode, created_at, updated_at) "
                f"VALUES ({p}, {p}, {p}, {p}, '[]', '[]', '[]', {p}, {p}, {p}, {p})",
                (job_id, notebook_name, status, status, owner_id, pipeline_mode, now, now),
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
        p = self._ph
        with self._lock, self._connect() as conn:
            if warnings is not None:
                self._exec(
                    conn,
                    f"UPDATE jobs SET status = {p}, current_stage = {p}, stage_logs_json = {p}, "
                    f"warnings_json = {p}, updated_at = {p} WHERE job_id = {p}",
                    (status, stage, json.dumps(stage_logs), json.dumps(warnings), now, job_id),
                )
            else:
                self._exec(
                    conn,
                    f"UPDATE jobs SET status = {p}, current_stage = {p}, stage_logs_json = {p}, "
                    f"updated_at = {p} WHERE job_id = {p}",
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
        p = self._ph
        with self._lock, self._connect() as conn:
            self._exec(
                conn,
                f"UPDATE jobs SET status = {p}, current_stage = 'done', stage_logs_json = {p}, "
                f"warnings_json = {p}, generated_files_json = {p}, diff_report_json = {p}, "
                f"error = NULL, updated_at = {p} WHERE job_id = {p}",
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
        p = self._ph
        with self._lock, self._connect() as conn:
            if stage_logs is not None:
                self._exec(
                    conn,
                    f"UPDATE jobs SET status = 'failed', current_stage = 'failed', "
                    f"stage_logs_json = {p}, error = {p}, updated_at = {p} WHERE job_id = {p}",
                    (json.dumps(stage_logs), error[:500], now, job_id),
                )
            else:
                self._exec(
                    conn,
                    f"UPDATE jobs SET status = 'failed', current_stage = 'failed', "
                    f"error = {p}, updated_at = {p} WHERE job_id = {p}",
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
        owner_id: str = "local",
    ) -> None:
        validate_job_id(job_id)
        now = _utc_now()
        p = self._ph
        conflict_sql = (
            f"INSERT INTO jobs (job_id, notebook_name, status, current_stage, stage_logs_json, "
            f"warnings_json, generated_files_json, diff_report_json, owner_id, created_at, updated_at) "
            f"VALUES ({p}, {p}, {p}, 'done', {p}, {p}, {p}, {p}, {p}, {p}, {p}) ON CONFLICT (job_id) DO NOTHING"
            if self._is_postgres
            else f"INSERT OR IGNORE INTO jobs (job_id, notebook_name, status, current_stage, stage_logs_json, "
            f"warnings_json, generated_files_json, diff_report_json, owner_id, created_at, updated_at) "
            f"VALUES ({p}, {p}, {p}, 'done', {p}, {p}, {p}, {p}, {p}, {p}, {p})"
        )
        with self._lock, self._connect() as conn:
            self._exec(
                conn,
                conflict_sql,
                (
                    job_id,
                    notebook_name,
                    status,
                    json.dumps(stage_logs),
                    json.dumps(diff_report.warnings),
                    json.dumps(generated_files),
                    diff_report.model_dump_json(),
                    owner_id,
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
        p = self._ph
        with self._lock, self._connect() as conn:
            row = self._fetchone(conn, f"SELECT * FROM jobs WHERE job_id = {p}", (job_id,))
            if row is None:
                return
            logs = json.loads(row["stage_logs_json"])
            if append_log and (not logs or logs[-1] != append_log):
                logs.append(append_log)
            self._exec(
                conn,
                f"UPDATE jobs SET status = {p}, current_stage = {p}, stage_logs_json = {p}, "
                f"pr_url = COALESCE({p}, pr_url), pr_number = COALESCE({p}, pr_number), "
                f"branch_name = COALESCE({p}, branch_name), head_sha = COALESCE({p}, head_sha), "
                f"ci_status = {p}, ci_summary_json = COALESCE({p}, ci_summary_json), "
                f"ci_run_url = COALESCE({p}, ci_run_url), ci_gate_active = COALESCE({p}, ci_gate_active), "
                f"updated_at = {p} WHERE job_id = {p}",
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

    def _row_to_dict(self, row: Any) -> dict[str, Any]:
        keys = row.keys()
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
            "owner_id": row["owner_id"] if "owner_id" in keys else "local",
            "pipeline_mode": row["pipeline_mode"] if "pipeline_mode" in keys else "mlops",
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        validate_job_id(job_id)
        p = self._ph
        with self._lock, self._connect() as conn:
            row = self._fetchone(conn, f"SELECT * FROM jobs WHERE job_id = {p}", (job_id,))
        return self._row_to_dict(row) if row else None

    def list_jobs(self, limit: int = 50, owner_id: str | None = None) -> list[dict[str, Any]]:
        safe_limit = max(1, min(limit, 200))
        p = self._ph
        with self._lock, self._connect() as conn:
            if owner_id is not None:
                rows = self._fetchall(
                    conn,
                    f"SELECT * FROM jobs WHERE owner_id = {p} ORDER BY updated_at DESC LIMIT {p}",
                    (owner_id, safe_limit),
                )
            else:
                rows = self._fetchall(
                    conn,
                    f"SELECT * FROM jobs ORDER BY updated_at DESC LIMIT {p}",
                    (safe_limit,),
                )
        return [self._row_to_dict(r) for r in rows]
