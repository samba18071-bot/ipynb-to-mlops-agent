import asyncio
import csv
import io
import json
import re
import secrets
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator
from urllib.parse import urlencode

import httpx
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, RedirectResponse, StreamingResponse
from pydantic import SecretStr

from app.schemas import (
    AuthLoginRequest,
    AuthRegisterRequest,
    AuthSessionResponse,
    CIDebugResponse,
    CIStatusResponse,
    CompleteJobRequest,
    CreateScopedKeyRequest,
    DeployRequest,
    DeployResponse,
    DiffReport,
    GitHubConnectRequest,
    GitHubConnectResponse,
    HealthResponse,
    JobStatusResponse,
    JobSummary,
    LLMConnectRequest,
    LLMConnectResponse,
    UploadResponse,
)
from src.agent.debugger import debug_project_files
from src.agent.graph import build_pipeline_graph, get_pipeline_mermaid
from src.agent.llmops_graph import build_llmops_graph, get_llmops_mermaid
from src.agent.llmops_judge import judge_generated_llmops_project
from src.agent.llm_client import LLMClient, OpenAICompatibleLLMClient, get_llm_client
from src.auth import (
    ROLE_SCOPES,
    SESSION_COOKIE_NAME,
    SlidingWindowRateLimiter,
    TenantPrincipal,
    TenantSecretsVault,
    authenticate_api_key,
    generate_api_key,
    hash_api_key,
)
from src.billing import current_period_ym, get_plan_limits, verify_stripe_signature
from src.config import Settings, get_settings
from src.cloud_connectors import (
    AWSCloudLinkRequest,
    AzureCloudLinkRequest,
    CLOUD_PROVIDERS,
    GCPCloudLinkRequest,
    build_github_actions_payload,
    summarize_cloud_config,
)
from src.ingestion.parser import NotebookIngestionError, parse_notebook_bytes
from src.ingestion.pickle_inspector import parse_pickle_bytes
from src.ingestion.project_inspector import parse_project_zip_bytes
from src.observability import MetricsRegistry, log_json_event, request_observability_middleware
from src.packaging.git_ops import (
    commit_files_to_branch,
    create_github_repository,
    enable_actions_workflow_write,
    fetch_failed_ci_logs,
    get_branch_ci_status,
    get_latest_main_deploy_status,
    merge_pull_request,
    open_fix_branch_pr,
    publish_workspace_to_github,
    rerun_failed_workflow_jobs,
    sync_cloud_config_to_github,
    verify_github_connection,
)
from src.packaging.job_store import JobStore
from src.packaging.object_store import ObjectStore, build_object_store
from src.packaging.workspace import (
    create_workspace_zip,
    delete_workspace,
    load_job_state,
    read_workspace_file,
    restore_workspace_from_zip_bytes,
    validate_job_id,
)
from src.queue import RedisJobQueue

STATIC_DIR = Path(__file__).resolve().parent / "static"
APP_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,48}$")
ALLOWED_DEPLOY_TARGETS = {"azure", "aws", "gcp", "ghcr"}
ALLOWED_EXTENSIONS = (".ipynb", ".pkl", ".zip")
ALLOWED_LLMOPS_EXTENSIONS = (".ipynb", ".py", ".zip", ".pkl")
ALLOWED_PIPELINE_MODES = {"mlops", "llmops"}
TERMINAL_STATUSES = {
    "completed",
    "completed_with_warnings",
    "failed",
    "ci_passed",
    "ci_failed",
    "deployed",
    "deploy_failed",
}
PREVIEWABLE_STATUSES = {
    "completed",
    "completed_with_warnings",
    "awaiting_ci",
    "ci_passed",
    "ci_failed",
    "deploying",
    "deployed",
    "deploy_failed",
}

_base_settings = get_settings()
_executor_lock = threading.Lock()
_executor: ThreadPoolExecutor | None = None
_stores_lock = threading.Lock()
_stores: dict[str, JobStore] = {}
_obj_stores: dict[str, ObjectStore] = {}
_vault = TenantSecretsVault()
_api_limiter = SlidingWindowRateLimiter(window_seconds=60.0)
_upload_limiter = SlidingWindowRateLimiter(window_seconds=60.0)
_metrics = MetricsRegistry()


def _get_executor(max_workers: int = 2) -> ThreadPoolExecutor:
    global _executor
    with _executor_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(
                max_workers=max(1, max_workers),
                thread_name_prefix="mlops-worker",
            )
        return _executor


def get_object_store(settings: Settings = Depends(get_settings)) -> ObjectStore:
    key = f"{settings.storage_backend}:{settings.workspaces_dir}:{settings.azure_storage_container}:{settings.s3_bucket}"
    with _stores_lock:
        obj = _obj_stores.get(key)
        if obj is None:
            obj = build_object_store(
                backend=settings.storage_backend,
                workspaces_dir=settings.workspaces_dir,
                azure_connection_string=settings.azure_storage_connection_string,
                azure_container=settings.azure_storage_container,
                s3_bucket=settings.s3_bucket,
                s3_region=settings.s3_region,
                s3_endpoint_url=settings.s3_endpoint_url,
            )
            _obj_stores[key] = obj
        return obj


_snapshot_lock = threading.Lock()
_snapshot_timer: threading.Timer | None = None
_snapshot_pending: tuple[JobStore, ObjectStore] | None = None


def _snapshot_sqlite_to_object_store(store: JobStore, obj_store: ObjectStore | None) -> None:
    if obj_store is not None and store.backend_name == "sqlite" and obj_store.backend_name != "local":
        try:
            payload = store.export_sqlite_bytes()
            if payload:
                obj_store.put_bytes(
                    "system/jobs.db",
                    payload,
                    content_type="application/x-sqlite3",
                )
        except Exception as exc:
            log_json_event("db_snapshot_error", error=type(exc).__name__)


def _flush_pending_snapshot() -> None:
    global _snapshot_timer, _snapshot_pending
    with _snapshot_lock:
        _snapshot_timer = None
        pair = _snapshot_pending
        _snapshot_pending = None
    if pair is not None:
        _snapshot_sqlite_to_object_store(pair[0], pair[1])


def _schedule_snapshot_sqlite(
    store: JobStore, obj_store: ObjectStore | None, delay_seconds: float = 0.8
) -> None:
    """Coalesce rapid SQLite mutations into a single non-blocking Blob snapshot."""
    if obj_store is None or store.backend_name != "sqlite" or obj_store.backend_name == "local":
        return
    global _snapshot_timer, _snapshot_pending
    with _snapshot_lock:
        _snapshot_pending = (store, obj_store)
        if _snapshot_timer is None:
            t = threading.Timer(delay_seconds, _flush_pending_snapshot)
            t.daemon = True
            _snapshot_timer = t
            t.start()


def get_job_store(settings: Settings = Depends(get_settings)) -> JobStore:
    target_db = (
        settings.jobs_db_path
        if settings.jobs_db_path != Path("workspaces/jobs.db")
        else settings.workspaces_dir / "jobs.db"
    )
    db_key = settings.database_url or str(target_db.resolve())
    with _stores_lock:
        store = _stores.get(db_key)
        if store is None:
            if not settings.database_url and settings.storage_backend.lower() in {"azure", "s3"}:
                try:
                    tmp_obj = build_object_store(
                        backend=settings.storage_backend,
                        workspaces_dir=settings.workspaces_dir,
                        azure_connection_string=settings.azure_storage_connection_string,
                        azure_container=settings.azure_storage_container,
                        s3_bucket=settings.s3_bucket,
                        s3_region=settings.s3_region,
                        s3_endpoint_url=settings.s3_endpoint_url,
                    )
                    if not target_db.exists():
                        snapshot = tmp_obj.get_bytes("system/jobs.db")
                        if snapshot:
                            target_db.parent.mkdir(parents=True, exist_ok=True)
                            target_db.write_bytes(snapshot)
                except Exception as exc:
                    log_json_event("db_restore_error", error=type(exc).__name__)
            store = JobStore(target_db, database_url=settings.database_url)
            _stores[db_key] = store
        return store


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    _get_executor(_base_settings.max_worker_threads)
    yield
    global _executor
    with _executor_lock:
        if _executor is not None:
            _executor.shutdown(wait=True)
            _executor = None
    _flush_pending_snapshot()


app = FastAPI(
    title=_base_settings.app_name,
    version=_base_settings.app_version,
    description="Multi-tenant MLOps control plane for refactoring notebooks, .pkl models, and .zip repos into verified cloud deployments.",
    lifespan=lifespan,
)


class _SafeGZipMiddleware:
    """Apply gzip compression to API/static assets without buffering SSE streams."""

    def __init__(self, asgi_app: Any, minimum_size: int = 1024) -> None:
        self._gzip = GZipMiddleware(asgi_app, minimum_size=minimum_size)
        self._app = asgi_app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") == "http" and not str(scope.get("path", "")).endswith("/events"):
            await self._gzip(scope, receive, send)
            return
        await self._app(scope, receive, send)


app.add_middleware(_SafeGZipMiddleware, minimum_size=1024)


@app.middleware("http")
async def observability_mw(request: Request, call_next):
    return await request_observability_middleware(request, call_next, _metrics)


def _has_secret(value: Any) -> bool:
    if value is None:
        return False
    raw = value.get_secret_value() if hasattr(value, "get_secret_value") else str(value)
    return bool(raw and raw.strip())


def _extract_raw_api_key(request: Request) -> str | None:
    header_key = request.headers.get("X-API-Key")
    if header_key:
        return header_key
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    cookie_key = request.cookies.get(SESSION_COOKIE_NAME)
    if cookie_key:
        return cookie_key
    return None


def _set_session_cookie(response: Response, request: Request, raw_key: str) -> None:
    is_https = (
        request.url.scheme == "https"
        or request.headers.get("x-forwarded-proto", "").lower() == "https"
    )
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=raw_key,
        httponly=True,
        samesite="lax",
        secure=is_https,
        max_age=7 * 24 * 3600,
    )


def get_current_principal(
    request: Request,
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
) -> TenantPrincipal:
    raw_key = _extract_raw_api_key(request)
    if raw_key:
        principal = authenticate_api_key(raw_key, store, settings.admin_api_key)
        if principal is not None:
            return principal
        if settings.auth_mode.lower() == "required":
            raise HTTPException(status_code=401, detail="Invalid API key or session.")

    if settings.auth_mode.lower() == "required":
        raise HTTPException(
            status_code=401,
            detail="Authentication required. Sign in or provide X-API-Key.",
        )
    return TenantPrincipal(tenant_id="local", display_name="Local", is_admin=True)


def get_optional_principal(
    request: Request,
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
) -> TenantPrincipal | None:
    raw_key = _extract_raw_api_key(request)
    if raw_key:
        principal = authenticate_api_key(raw_key, store, settings.admin_api_key)
        if principal is not None:
            return principal
    if settings.auth_mode.lower() != "required":
        return TenantPrincipal(tenant_id="local", display_name="Local", is_admin=True)
    return None


def _enforce_rate_limit(limiter: SlidingWindowRateLimiter, key: str, limit: int) -> None:
    allowed, retry_after = limiter.check(key, limit)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please retry shortly.",
            headers={"Retry-After": str(retry_after)},
        )


def _assert_job_access(record: dict[str, Any], principal: TenantPrincipal) -> None:
    owner_id = record.get("owner_id", "local")
    if principal.is_admin or owner_id == principal.tenant_id:
        return
    raise HTTPException(status_code=403, detail="Access denied for this job.")


def _require_scope(principal: TenantPrincipal, scope: str) -> None:
    if not principal.has_scope(scope):
        raise HTTPException(
            status_code=403,
            detail=f"Role '{principal.role}' lacks required permission '{scope}'.",
        )


def _audit(
    store: JobStore,
    principal: TenantPrincipal | None,
    action: str,
    resource: str,
    status: str = "ok",
    request: Request | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    try:
        tid = principal.tenant_id if principal else "system"
        actor = f"{principal.display_name} ({principal.role})" if principal else "system"
        req_id = request.headers.get("X-Request-ID") if request else None
        store.record_audit_event(
            event_id=uuid.uuid4().hex[:16],
            tenant_id=tid,
            actor=actor,
            action=action,
            resource=resource,
            status=status,
            request_id=req_id,
            metadata=metadata,
        )
    except Exception as exc:
        log_json_event("audit_write_error", action=action, error=type(exc).__name__)


def _enforce_quota(
    store: JobStore,
    principal: TenantPrincipal,
    metric: str,
    default_plan: str = "free",
) -> None:
    if principal.is_admin:
        return
    plan_info = store.get_tenant_plan(principal.tenant_id, default_plan=default_plan)
    limits = get_plan_limits(str(plan_info.get("plan", default_plan)))
    cap = limits.get(metric, -1)
    period = current_period_ym()
    if cap >= 0:
        used = store.get_usage_summary(principal.tenant_id, period).get(metric, 0)
        if used >= cap:
            raise HTTPException(
                status_code=402,
                detail=f"Monthly quota reached for {metric} ({used}/{cap}) on '{plan_info['plan']}' plan. Upgrade to Pro or Enterprise.",
            )
    store.increment_usage(principal.tenant_id, metric, period, 1)


def get_llm_dependency(settings: Settings = Depends(get_settings)) -> LLMClient:
    client = get_llm_client(settings)
    if isinstance(client, OpenAICompatibleLLMClient):
        client._metrics_callback = _metrics.record_llm_call
    return client


def _resolve_llm_client(
    principal: TenantPrincipal,
    settings: Settings,
    fallback_client: LLMClient,
    store: JobStore | None = None,
) -> LLMClient:
    # Preserve test dependency overrides (e.g. MockLLMClient)
    if not isinstance(fallback_client, OpenAICompatibleLLMClient):
        return fallback_client
    byok = _vault.get_llm(principal.tenant_id, store=store, enc_key=settings.secrets_encryption_key)
    if byok is not None:
        return OpenAICompatibleLLMClient(
            api_key=byok["api_key"],
            model=byok["model"],
            base_url=byok["base_url"],
            max_tokens=settings.llm_max_tokens,
            metrics_callback=_metrics.record_llm_call,
        )
    fallback_client._metrics_callback = _metrics.record_llm_call
    return fallback_client


def _resolve_github_config(
    principal: TenantPrincipal,
    settings: Settings,
    store: JobStore | None = None,
) -> tuple[SecretStr | None, str | None, str, str | None, str | None]:
    """Return (token, repo, base_branch, login, source) preferring per-tenant BYOK over .env."""
    gh = _vault.get_github(principal.tenant_id, store=store, enc_key=settings.secrets_encryption_key)
    if gh is not None:
        return gh["token"], gh["repo"], gh["base_branch"], gh.get("login"), "ui"
    if principal.is_admin and _has_secret(settings.github_token) and settings.github_repo:
        return settings.github_token, settings.github_repo, settings.github_base_branch, None, "env"
    return None, (settings.github_repo if principal.is_admin else None), settings.github_base_branch, None, None


def _parse_deploy_targets(raw: str) -> list[str]:
    items = [t.strip().lower() for t in raw.split(",") if t.strip()]
    if not items:
        return ["azure"]
    invalid = [t for t in items if t not in ALLOWED_DEPLOY_TARGETS]
    if invalid:
        raise ValueError(
            f"Unsupported deploy target(s): {', '.join(invalid)}. Allowed: azure, aws, gcp, ghcr."
        )
    return list(dict.fromkeys(items))


def _run_pipeline_job(
    job_id: str,
    notebook_name: str,
    raw_bytes: bytes,
    app_name: str,
    deploy_targets: list[str],
    enable_sandbox: bool,
    settings: Settings,
    llm_client: LLMClient,
    store: JobStore,
    obj_store: ObjectStore | None = None,
    pipeline_mode: str = "mlops",
) -> dict[str, Any]:
    """Execute either the MLOps or LLMOps LangGraph pipeline while streaming live node updates."""
    import time

    started = time.perf_counter()
    initial_state = {
        "job_id": job_id,
        "notebook_name": notebook_name,
        "raw_bytes": raw_bytes,
        "app_name": app_name,
        "deploy_targets": deploy_targets,
        "max_repair_retries": settings.max_repair_retries,
        "max_debug_retries": settings.max_debug_retries,
        "workspaces_dir": str(settings.workspaces_dir),
        "enable_sandbox_verify": enable_sandbox,
        "sandbox_image": settings.sandbox_image,
        "sandbox_timeout_seconds": settings.sandbox_timeout_seconds,
    }
    graph = (
        build_llmops_graph(llm_client=llm_client)
        if pipeline_mode == "llmops"
        else build_pipeline_graph(llm_client=llm_client)
    )
    merged_state: dict[str, Any] = dict(initial_state)
    store.update_stage(job_id, "ingest", [f"queued: {pipeline_mode.upper()} worker started"], status="running")

    try:
        for update in graph.stream(initial_state, stream_mode="updates"):
            for node_name, delta in update.items():
                if isinstance(delta, dict):
                    merged_state.update(delta)
                    store.update_stage(
                        job_id,
                        node_name,
                        list(merged_state.get("stage_logs", [])),
                        status="running",
                        warnings=list(merged_state.get("warnings", [])),
                    )
        diff_report: DiffReport = merged_state["diff_report"]
        generated_files = sorted(
            set(merged_state.get("files", {}).keys())
            | set(merged_state.get("binary_files", {}).keys())
        )
        store.complete_job(
            job_id=job_id,
            status=merged_state["status"],
            stage_logs=list(merged_state.get("stage_logs", [])),
            generated_files=generated_files,
            diff_report=diff_report,
        )
        if obj_store is not None and obj_store.backend_name != "local":
            zip_file = Path(merged_state.get("zip_path", ""))
            if zip_file.is_file():
                try:
                    obj_store.put_bytes(
                        f"jobs/{job_id}/{job_id}.zip",
                        zip_file.read_bytes(),
                        content_type="application/zip",
                    )
                except Exception as exc:
                    log_json_event("artifact_upload_error", job_id=job_id, error=type(exc).__name__)
            _schedule_snapshot_sqlite(store, obj_store)
        _metrics.record_job_status(merged_state["status"])
        _metrics.record_pipeline_run(
            pipeline_mode,
            merged_state["status"],
            judge_score=diff_report.judge_score,
            duration_s=time.perf_counter() - started,
        )
        return merged_state
    except Exception as exc:
        safe_msg = (
            str(exc)
            if isinstance(exc, (NotebookIngestionError, RuntimeError, ValueError))
            else f"Pipeline execution failed: {type(exc).__name__}"
        )
        logs = list(merged_state.get("stage_logs", []))
        logs.append(f"error: {safe_msg}")
        store.fail_job(job_id, safe_msg, stage_logs=logs)
        _schedule_snapshot_sqlite(store, obj_store)
        _metrics.record_job_status("failed")
        _metrics.record_pipeline_run(pipeline_mode, "failed", duration_s=time.perf_counter() - started)
        log_json_event("job_failed", job_id=job_id, mode=pipeline_mode, error=safe_msg)
        raise


def _load_project_text_files(project_dir: Path) -> dict[str, str]:
    files: dict[str, str] = {}
    skip_parts = {"__pycache__", ".pytest_cache", "mlruns"}
    for fp in sorted(project_dir.rglob("*")):
        if not fp.is_file():
            continue
        rel = fp.relative_to(project_dir)
        if any(part in skip_parts for part in rel.parts) or fp.suffix.lower() in {
            ".pyc", ".pkl", ".joblib", ".pt", ".pth", ".h5", ".onnx",
        }:
            continue
        try:
            files[rel.as_posix()] = fp.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
    return files


def _sync_linked_clouds_to_repo(
    principal: TenantPrincipal,
    settings: Settings,
    store: JobStore,
    token: SecretStr,
    target_repo: str,
    job_id: str,
) -> list[str]:
    synced: list[str] = []
    for p in CLOUD_PROVIDERS:
        cfg = _vault.get_cloud(
            principal.tenant_id, p, store=store, enc_key=settings.secrets_encryption_key
        )
        if not cfg:
            continue
        try:
            sec_map, var_map = build_github_actions_payload(p, cfg)
            sync_cloud_config_to_github(token, target_repo, sec_map, var_map)
            synced.append(p)
        except Exception as exc:
            log_json_event("cloud_sync_warning", job_id=job_id, provider=p, error=type(exc).__name__)
    return synced


def _run_ci_auto_debug(
    job_id: str,
    token: SecretStr,
    repo: str,
    branch_name: str,
    head_sha: str | None,
    llm_client: LLMClient,
    settings: Settings,
    store: JobStore,
    obj_store: ObjectStore | None = None,
) -> CIDebugResponse:
    """Fetch failing GitHub Actions logs, apply a Judge-verified patch, and push back to PR branch."""
    rec = store.get_job(job_id)
    if rec is None:
        raise ValueError(f"Job {job_id} not found")
    diff: DiffReport | None = rec.get("diff_report")
    if diff is None:
        raise ValueError(f"Job {job_id} has no diff_report to debug.")
    if diff.debug_attempts >= settings.max_debug_retries:
        raise RuntimeError(
            f"Auto-debug retry budget exhausted ({diff.debug_attempts}/{settings.max_debug_retries})."
        )

    _ensure_workspace_restored(settings.workspaces_dir, job_id, obj_store, store)
    state = load_job_state(settings.workspaces_dir, job_id)
    project_dir: Path = state["project_dir"]
    files = _load_project_text_files(project_dir)

    job_name, fail_log = fetch_failed_ci_logs(token, repo, branch_name, head_sha=head_sha)
    is_llmops = rec.get("pipeline_mode") == "llmops"
    if is_llmops:
        from src.agent.llmops_graph import LLMOPS_REQUIRED_PY
        req_files: tuple[str, ...] | None = LLMOPS_REQUIRED_PY
    else:
        req_files = None
    result = debug_project_files(
        failure_output=fail_log,
        files=files,
        llm_client=llm_client,
        required_files=req_files,
    )
    if is_llmops:
        from src.agent.debugger import infer_fallback_ir
        v = judge_generated_llmops_project(infer_fallback_ir(result.updated_files), result.updated_files)
        result.judge_approved = v.approved
        result.judge_score = v.score
        result.judge_feedback = v.feedback
        result.judge_checks = v.checks
    attempt_num = diff.debug_attempts + 1
    entry: dict[str, object] = {
        "attempt": attempt_num,
        "source": "github_ci",
        "job_name": job_name,
        "error_type": result.diagnosis.error_type,
        "summary": result.diagnosis.summary,
        "failing_files": result.diagnosis.failing_files,
        "patched_files": result.patched_paths,
        "validation_ok": len(result.validation_errors) == 0,
        "judge_ok": result.judge_approved,
        "resolved": False,
    }
    updated_diff = diff.model_copy(
        update={
            "debug_attempts": attempt_num,
            "debug_history": [*diff.debug_history, entry],
            "validation_passed": len(result.validation_errors) == 0,
            "judge_approved": result.judge_approved,
            "judge_score": result.judge_score,
            "judge_feedback": result.judge_feedback,
            "judge_checks": result.judge_checks,
            "warnings": list(diff.warnings) + result.rejected_warnings,
        }
    )

    if not result.patched_paths or result.validation_errors:
        store.update_diff_report(job_id, updated_diff)
        (project_dir.parent / "diff_report.json").write_text(updated_diff.model_dump_json(indent=2), encoding="utf-8")
        reason = (
            f"Patch failed static validation: {'; '.join(result.validation_errors[:2])}"
            if result.validation_errors
            else "Debugger returned no safe Python file edits."
        )
        store.update_ci_state(
            job_id=job_id,
            status="ci_failed",
            current_stage="ci_failed",
            ci_status="failed",
            append_log=f"debug: CI attempt {attempt_num}/{settings.max_debug_retries} skipped commit — {reason}",
        )
        _schedule_snapshot_sqlite(store, obj_store)
        return CIDebugResponse(
            job_id=job_id,
            status="ci_failed",
            debug_attempt=attempt_num,
            max_debug_retries=settings.max_debug_retries,
            error_type=result.diagnosis.error_type,
            patched_files=[],
            head_sha=head_sha,
            message=reason,
        )

    patch_map = {p: result.updated_files[p] for p in result.patched_paths}
    new_sha = commit_files_to_branch(
        github_token=token,
        github_repo=repo,
        branch_name=branch_name,
        files=patch_map,
        commit_message=f"fix(ci): auto-debug {result.diagnosis.error_type} (attempt {attempt_num})",
    )
    for rel_path, content in patch_map.items():
        target = project_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    (project_dir.parent / "diff_report.json").write_text(updated_diff.model_dump_json(indent=2), encoding="utf-8")
    (project_dir / "diff_report.json").write_text(updated_diff.model_dump_json(indent=2), encoding="utf-8")
    store.update_diff_report(job_id, updated_diff)
    store.update_ci_state(
        job_id=job_id,
        status="awaiting_ci",
        current_stage="ci_cd",
        ci_status="pending",
        head_sha=new_sha or head_sha,
        ci_summary=[],
        append_log=(
            f"debug: CI attempt {attempt_num}/{settings.max_debug_retries} patched "
            f"{', '.join(result.patched_paths)} ({result.diagnosis.error_type}) and pushed to {branch_name}"
        ),
    )
    _schedule_snapshot_sqlite(store, obj_store)
    return CIDebugResponse(
        job_id=job_id,
        status="awaiting_ci",
        debug_attempt=attempt_num,
        max_debug_retries=settings.max_debug_retries,
        error_type=result.diagnosis.error_type,
        patched_files=result.patched_paths,
        head_sha=new_sha or head_sha,
        message=f"Patched {', '.join(result.patched_paths)} and pushed to {branch_name}; watching CI re-run.",
    )


def _poll_ci_until_done(
    job_id: str,
    token: SecretStr,
    repo: str,
    branch_name: str,
    head_sha: str | None,
    store: JobStore,
    obj_store: ObjectStore | None = None,
    llm_client: LLMClient | None = None,
    settings: Settings | None = None,
    auto_debug: bool = False,
    auto_merge_deploy: bool = False,
    base_branch: str = "main",
    pr_number: int | None = None,
    max_polls: int = 120,
    interval_seconds: float = 5.0,
) -> None:
    import time

    current_sha = head_sha
    allowed_statuses = {"awaiting_ci", "ci_passed"} if auto_merge_deploy else {"awaiting_ci"}
    for _ in range(max_polls):
        time.sleep(interval_seconds)
        rec = store.get_job(job_id)
        if rec is None or rec.get("status") not in allowed_statuses:
            return
        try:
            res = get_branch_ci_status(token, repo, branch_name, head_sha=current_sha)
        except Exception:
            continue
        if res.ci_status == "pending":
            store.update_ci_state(
                job_id=job_id,
                status="awaiting_ci",
                current_stage="ci_cd",
                ci_status="pending",
                ci_summary=res.summary,
                ci_run_url=res.run_url,
            )
            _schedule_snapshot_sqlite(store, obj_store)
            continue
        if res.ci_status == "passed":
            diff: DiffReport | None = rec.get("diff_report")
            if diff is not None and diff.debug_history:
                updated_hist = list(diff.debug_history)
                updated_hist[-1] = {**updated_hist[-1], "resolved": True}
                store.update_diff_report(job_id, diff.model_copy(update={"debug_history": updated_hist}))
            effective_pr = pr_number or rec.get("pr_number")
            if auto_merge_deploy and effective_pr:
                try:
                    merge_data = merge_pull_request(
                        github_token=token,
                        github_repo=repo,
                        pr_number=int(effective_pr),
                        commit_title=f"chore(mlops): auto-merge verified service for job {job_id}",
                    )
                    merge_sha = str(merge_data.get("sha") or "") or None
                    store.update_ci_state(
                        job_id=job_id,
                        status="deploying",
                        current_stage="deploy",
                        ci_status="deploying",
                        head_sha=merge_sha,
                        ci_summary=res.summary,
                        ci_run_url=res.run_url,
                        append_log=(
                            f"deploy: auto-merged PR #{effective_pr} on {repo} after CI passed "
                            "— tracking live cloud deployment"
                        ),
                    )
                    _schedule_snapshot_sqlite(store, obj_store)
                    _poll_main_deploy_until_done(
                        job_id=job_id,
                        token=token,
                        repo=repo,
                        base_branch=base_branch,
                        merge_sha=merge_sha,
                        store=store,
                        obj_store=obj_store,
                    )
                    return
                except Exception as exc:
                    store.update_ci_state(
                        job_id=job_id,
                        status="ci_passed",
                        current_stage="ci_passed",
                        ci_status="passed",
                        ci_summary=res.summary,
                        ci_run_url=res.run_url,
                        append_log=(
                            f"ci_cd: PR checks passed; auto-merge could not complete "
                            f"({type(exc).__name__}) — click Merge PR & Deploy"
                        ),
                    )
                    _schedule_snapshot_sqlite(store, obj_store)
                    return
            store.update_ci_state(
                job_id=job_id,
                status="ci_passed",
                current_stage="ci_passed",
                ci_status="passed",
                ci_summary=res.summary,
                ci_run_url=res.run_url,
                append_log="ci_cd: all GitHub Actions checks passed — download and merge unlocked",
            )
            _schedule_snapshot_sqlite(store, obj_store)
            return
        if res.ci_status == "failed":
            store.update_ci_state(
                job_id=job_id,
                status="ci_failed",
                current_stage="ci_failed",
                ci_status="failed",
                ci_summary=res.summary,
                ci_run_url=res.run_url,
                append_log="ci_cd: GitHub Actions check failed — completion blocked until resolved",
            )
            _schedule_snapshot_sqlite(store, obj_store)
            can_debug = (
                auto_debug
                and llm_client is not None
                and settings is not None
                and not (isinstance(llm_client, OpenAICompatibleLLMClient) and not llm_client.is_configured)
            )
            if can_debug:
                assert llm_client is not None and settings is not None
                try:
                    dbg = _run_ci_auto_debug(
                        job_id=job_id,
                        token=token,
                        repo=repo,
                        branch_name=branch_name,
                        head_sha=current_sha,
                        llm_client=llm_client,
                        settings=settings,
                        store=store,
                        obj_store=obj_store,
                    )
                    if dbg.status == "awaiting_ci":
                        current_sha = dbg.head_sha
                        continue
                except Exception as exc:
                    log_json_event("ci_auto_debug_error", job_id=job_id, error=type(exc).__name__)
            return


def _poll_main_deploy_until_done(
    job_id: str,
    token: SecretStr,
    repo: str,
    base_branch: str,
    merge_sha: str | None,
    store: JobStore,
    obj_store: ObjectStore | None = None,
    max_polls: int = 180,
    interval_seconds: float = 5.0,
) -> None:
    import time

    for _ in range(max_polls):
        time.sleep(interval_seconds)
        rec = store.get_job(job_id)
        if rec is None or rec.get("status") != "deploying":
            return
        try:
            res = get_latest_main_deploy_status(
                token, repo, base_branch=base_branch, merge_sha=merge_sha
            )
        except Exception:
            continue
        if res.ci_status == "pending":
            store.update_ci_state(
                job_id=job_id,
                status="deploying",
                current_stage="deploy",
                ci_status="deploying",
                ci_summary=res.summary or None,
                ci_run_url=res.run_url,
            )
            _schedule_snapshot_sqlite(store, obj_store)
            continue
        if res.ci_status == "passed":
            diff_ok: DiffReport | None = rec.get("diff_report")
            if diff_ok is not None and diff_ok.debug_history:
                updated_hist = list(diff_ok.debug_history)
                updated_hist[-1] = {**updated_hist[-1], "resolved": True}
                store.update_diff_report(job_id, diff_ok.model_copy(update={"debug_history": updated_hist}))
            store.update_ci_state(
                job_id=job_id,
                status="deployed",
                current_stage="done",
                ci_status="passed",
                ci_summary=res.summary or None,
                ci_run_url=res.run_url,
                ci_gate_active=False,
                append_log="deploy: main workflow (test -> docker-sandbox -> publish -> deploy) succeeded",
            )
            _schedule_snapshot_sqlite(store, obj_store)
            _metrics.record_job_status("deployed")
            return
        if res.ci_status == "failed":
            store.update_ci_state(
                job_id=job_id,
                status="deploy_failed",
                current_stage="deploy_failed",
                ci_status="failed",
                ci_summary=res.summary,
                ci_run_url=res.run_url,
                append_log="deploy: main workflow failed during build-and-push or deploy",
            )
            _schedule_snapshot_sqlite(store, obj_store)
            _metrics.record_job_status("deploy_failed")
            return


@app.get("/", response_class=HTMLResponse)
def web_ui() -> HTMLResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Web UI assets not found.")
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/assets/{asset_path:path}")
def web_assets(asset_path: str) -> FileResponse:
    assets_root = (STATIC_DIR / "assets").resolve()
    target = (assets_root / asset_path).resolve()
    if not target.is_relative_to(assets_root) or not target.is_file():
        raise HTTPException(status_code=404, detail="Asset not found.")
    return FileResponse(
        target,
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )


@app.get("/health", response_model=HealthResponse)
def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    return HealthResponse(status="ok", version=settings.app_version)


@app.get("/ready")
def readiness(
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
    obj_store: ObjectStore = Depends(get_object_store),
) -> dict[str, Any]:
    db_ok = store.ping()
    if not db_ok:
        raise HTTPException(status_code=503, detail="Database is not ready.")
    return {
        "status": "ready",
        "database": "ok",
        "db_backend": store.backend_name,
        "storage_backend": obj_store.backend_name,
        "queue_backend": "redis" if settings.redis_url else "thread",
        "secrets_mode": "encrypted_db" if _has_secret(settings.secrets_encryption_key) else "memory",
    }


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> PlainTextResponse:
    return PlainTextResponse(
        _metrics.render_prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.get("/api/v1/monitoring/summary")
def monitoring_summary(
    principal: TenantPrincipal | None = Depends(get_optional_principal),
    store: JobStore = Depends(get_job_store),
) -> dict[str, Any]:
    """Return live MLOps & LLMOps monitoring summary (safe metadata only, never prompt text or secrets)."""
    data = _metrics.get_monitoring_summary()
    if principal is not None:
        owner_filter = None if principal.is_admin else principal.tenant_id
        jobs = store.list_jobs(limit=200, owner_id=owner_filter)
        mlops_jobs = [j for j in jobs if j.get("pipeline_mode", "mlops") == "mlops"]
        llmops_jobs = [j for j in jobs if j.get("pipeline_mode") == "llmops"]
        data["persisted_jobs"] = {
            "mlops_total": len(mlops_jobs),
            "llmops_total": len(llmops_jobs),
            "mlops_deployed": sum(1 for j in mlops_jobs if j.get("status") == "deployed"),
            "llmops_deployed": sum(1 for j in llmops_jobs if j.get("status") == "deployed"),
        }
    else:
        data["persisted_jobs"] = {"mlops_total": 0, "llmops_total": 0, "mlops_deployed": 0, "llmops_deployed": 0}
    return data


@app.post("/api/v1/auth/register", response_model=AuthSessionResponse)
def auth_register(
    payload: AuthRegisterRequest,
    request: Request,
    response: Response,
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
    obj_store: ObjectStore = Depends(get_object_store),
) -> AuthSessionResponse:
    if not settings.allow_self_signup:
        raise HTTPException(status_code=403, detail="Self-registration is disabled.")
    display_name = payload.display_name.strip()
    if not display_name or len(display_name) > 60:
        raise HTTPException(status_code=400, detail="display_name must be 1-60 characters.")
    client_ip = request.client.host if request.client else "unknown"
    _enforce_rate_limit(_upload_limiter, f"register:{client_ip}", settings.upload_rate_limit_per_min)

    tenant_id = f"u_{uuid.uuid4().hex[:12]}"
    raw_key = generate_api_key()
    store.create_api_key(
        key_hash=hash_api_key(raw_key),
        tenant_id=tenant_id,
        display_name=display_name,
        is_admin=False,
        role="owner",
        scopes=["*"],
    )
    principal_tmp = TenantPrincipal(tenant_id=tenant_id, display_name=display_name, role="owner", scopes=["*"])
    _audit(store, principal_tmp, "auth.register", tenant_id, request=request)
    _snapshot_sqlite_to_object_store(store, obj_store)
    _set_session_cookie(response, request, raw_key)
    return AuthSessionResponse(
        tenant_id=tenant_id,
        display_name=display_name,
        is_admin=False,
        role="owner",
        scopes=["*"],
        api_key=raw_key,
    )


@app.post("/api/v1/auth/login", response_model=AuthSessionResponse)
def auth_login(
    payload: AuthLoginRequest,
    request: Request,
    response: Response,
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
) -> AuthSessionResponse:
    principal = authenticate_api_key(payload.api_key, store, settings.admin_api_key)
    if principal is None:
        raise HTTPException(status_code=401, detail="Invalid API key.")
    _audit(store, principal, "auth.login", principal.tenant_id, request=request)
    _set_session_cookie(response, request, payload.api_key.strip())
    return AuthSessionResponse(
        tenant_id=principal.tenant_id,
        display_name=principal.display_name,
        is_admin=principal.is_admin,
        role=principal.role,
        scopes=principal.scopes or ["*"],
    )


@app.post("/api/v1/auth/logout")
def auth_logout(response: Response) -> dict[str, bool]:
    response.delete_cookie(SESSION_COOKIE_NAME)
    return {"logged_out": True}


@app.get("/api/v1/auth/me", response_model=AuthSessionResponse)
def auth_me(principal: TenantPrincipal = Depends(get_current_principal)) -> AuthSessionResponse:
    return AuthSessionResponse(
        tenant_id=principal.tenant_id,
        display_name=principal.display_name,
        is_admin=principal.is_admin,
        role=principal.role,
        scopes=principal.scopes or ["*"],
    )


@app.post("/api/v1/auth/keys")
def create_scoped_api_key(
    payload: CreateScopedKeyRequest,
    request: Request,
    principal: TenantPrincipal = Depends(get_current_principal),
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
    obj_store: ObjectStore = Depends(get_object_store),
) -> dict[str, Any]:
    """Issue a role-scoped API key (viewer, developer, or admin) within the current workspace."""
    _require_scope(principal, "keys:manage")
    role = payload.role.strip().lower()
    if role not in {"viewer", "developer", "admin"}:
        raise HTTPException(status_code=400, detail="Role must be 'viewer', 'developer', or 'admin'.")
    name = payload.display_name.strip()
    if not name or len(name) > 60:
        raise HTTPException(status_code=400, detail="display_name must be 1-60 characters.")
    raw_key = generate_api_key()
    scopes = sorted(ROLE_SCOPES[role])
    key_hash = hash_api_key(raw_key)
    store.create_api_key(
        key_hash=key_hash,
        tenant_id=principal.tenant_id,
        display_name=name,
        is_admin=False,
        role=role,
        scopes=scopes,
    )
    _audit(store, principal, "auth.key_created", key_hash[:16], request=request, metadata={"role": role, "name": name})
    _snapshot_sqlite_to_object_store(store, obj_store)
    return {
        "key_id": key_hash[:16],
        "display_name": name,
        "role": role,
        "scopes": scopes,
        "api_key": raw_key,
    }


@app.get("/api/v1/auth/keys")
def list_scoped_api_keys(
    principal: TenantPrincipal = Depends(get_current_principal),
    store: JobStore = Depends(get_job_store),
) -> dict[str, Any]:
    _require_scope(principal, "keys:manage")
    keys = store.list_api_keys(principal.tenant_id)
    for k in keys:
        k.pop("key_hash", None)
    return {"keys": keys}


@app.delete("/api/v1/auth/keys/{key_id}")
def revoke_scoped_api_key(
    key_id: str,
    request: Request,
    principal: TenantPrincipal = Depends(get_current_principal),
    store: JobStore = Depends(get_job_store),
    obj_store: ObjectStore = Depends(get_object_store),
) -> dict[str, Any]:
    _require_scope(principal, "keys:manage")
    if len(key_id) < 8:
        raise HTTPException(status_code=400, detail="Invalid key_id.")
    ok = store.revoke_api_key(principal.tenant_id, key_id)
    if not ok:
        raise HTTPException(status_code=404, detail="API key not found.")
    _audit(store, principal, "auth.key_revoked", key_id, request=request)
    _snapshot_sqlite_to_object_store(store, obj_store)
    return {"revoked": True, "key_id": key_id}


@app.get("/api/v1/auth/oauth/github/start")
def github_oauth_start(settings: Settings = Depends(get_settings)) -> RedirectResponse:
    if not settings.github_oauth_client_id or not _has_secret(settings.github_oauth_client_secret):
        raise HTTPException(status_code=503, detail="GitHub OAuth SSO is not configured on this server.")
    state = secrets.token_urlsafe(24)
    params = urlencode(
        {
            "client_id": settings.github_oauth_client_id,
            "scope": "read:user repo workflow",
            "state": state,
        }
    )
    resp = RedirectResponse(url=f"https://github.com/login/oauth/authorize?{params}", status_code=302)
    resp.set_cookie("gh_oauth_state", state, httponly=True, samesite="lax", max_age=600)
    return resp


@app.get("/api/v1/auth/oauth/github/callback")
def github_oauth_callback(
    code: str,
    state: str,
    request: Request,
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
    obj_store: ObjectStore = Depends(get_object_store),
) -> RedirectResponse:
    expected_state = request.cookies.get("gh_oauth_state")
    if not expected_state or not secrets.compare_digest(expected_state, state):
        raise HTTPException(status_code=400, detail="Invalid OAuth CSRF state.")
    if not settings.github_oauth_client_id or not _has_secret(settings.github_oauth_client_secret):
        raise HTTPException(status_code=503, detail="GitHub OAuth SSO is not configured.")
    assert settings.github_oauth_client_secret is not None

    with httpx.Client(timeout=20.0) as client:
        tok_resp = client.post(
            "https://github.com/login/oauth/access_token",
            headers={"Accept": "application/json"},
            data={
                "client_id": settings.github_oauth_client_id,
                "client_secret": settings.github_oauth_client_secret.get_secret_value(),
                "code": code,
            },
        )
        tok_resp.raise_for_status()
        gh_token = tok_resp.json().get("access_token")
        if not gh_token:
            raise HTTPException(status_code=401, detail="GitHub OAuth token exchange failed.")
        u_resp = client.get(
            "https://api.github.com/user",
            headers={"Authorization": f"Bearer {gh_token}", "Accept": "application/vnd.github+json"},
        )
        u_resp.raise_for_status()
        gh_login = str(u_resp.json().get("login") or "gh-user")

    tenant_id = f"gh_{gh_login.lower()[:24]}"
    raw_key = generate_api_key()
    store.create_api_key(
        key_hash=hash_api_key(raw_key),
        tenant_id=tenant_id,
        display_name=gh_login,
        is_admin=False,
        role="owner",
        scopes=["*"],
    )
    _audit(store, TenantPrincipal(tenant_id=tenant_id, display_name=gh_login, role="owner"), "auth.oauth_login", "github", request=request)
    _snapshot_sqlite_to_object_store(store, obj_store)
    resp = RedirectResponse(url="/", status_code=302)
    resp.delete_cookie("gh_oauth_state")
    _set_session_cookie(resp, request, raw_key)
    return resp


@app.get("/api/v1/audit/logs")
def get_audit_logs(
    limit: int = Query(default=100, ge=1, le=500),
    format: str = Query(default="json"),
    principal: TenantPrincipal = Depends(get_current_principal),
    store: JobStore = Depends(get_job_store),
) -> Any:
    """Return immutable tenant audit log entries as JSON or downloadable CSV."""
    _require_scope(principal, "audit:read")
    owner_filter = None if principal.is_admin else principal.tenant_id
    events = store.list_audit_events(tenant_id=owner_filter, limit=limit)
    if format.lower() == "csv":
        buf = io.StringIO()
        writer = csv.DictWriter(
            buf,
            fieldnames=["created_at", "event_id", "tenant_id", "actor", "action", "resource", "status", "request_id"],
        )
        writer.writeheader()
        for e in events:
            writer.writerow({k: e.get(k, "") for k in writer.fieldnames})
        return Response(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="audit_logs.csv"'},
        )
    return {"events": events}


@app.get("/api/v1/billing/usage")
def get_billing_usage(
    principal: TenantPrincipal = Depends(get_current_principal),
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
) -> dict[str, Any]:
    plan_info = store.get_tenant_plan(principal.tenant_id, default_plan=settings.default_plan)
    period = current_period_ym()
    used = store.get_usage_summary(principal.tenant_id, period)
    return {
        "tenant_id": principal.tenant_id,
        "plan": plan_info["plan"],
        "period": period,
        "limits": get_plan_limits(str(plan_info["plan"])),
        "usage": {
            "jobs_per_month": used.get("jobs_per_month", 0),
            "ci_debug_per_month": used.get("ci_debug_per_month", 0),
            "cloud_syncs_per_month": used.get("cloud_syncs_per_month", 0),
        },
    }


@app.post("/api/v1/billing/webhook")
async def stripe_billing_webhook(
    request: Request,
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
    obj_store: ObjectStore = Depends(get_object_store),
) -> dict[str, Any]:
    if not _has_secret(settings.stripe_webhook_secret):
        raise HTTPException(status_code=503, detail="STRIPE_WEBHOOK_SECRET is not configured.")
    assert settings.stripe_webhook_secret is not None
    raw = await request.body()
    sig = request.headers.get("Stripe-Signature")
    if not verify_stripe_signature(raw, sig, settings.stripe_webhook_secret.get_secret_value()):
        raise HTTPException(status_code=400, detail="Invalid Stripe-Signature.")
    event = json.loads(raw.decode("utf-8"))
    obj = (event.get("data") or {}).get("object") or {}
    meta = obj.get("metadata") or {}
    tenant_id = str(meta.get("tenant_id") or "")
    target_plan = str(meta.get("plan") or "pro").lower()
    if tenant_id and target_plan in {"free", "pro", "enterprise"}:
        store.set_tenant_plan(tenant_id, target_plan, stripe_customer_id=str(obj.get("customer") or "") or None)
        store.record_audit_event(
            event_id=uuid.uuid4().hex[:16],
            tenant_id=tenant_id,
            actor="stripe_webhook",
            action="billing.plan_updated",
            resource=target_plan,
            status="ok",
        )
        _snapshot_sqlite_to_object_store(store, obj_store)
    return {"received": True}


@app.delete("/api/v1/admin/retention/purge")
def purge_old_workspaces(
    request: Request,
    principal: TenantPrincipal = Depends(get_current_principal),
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
    obj_store: ObjectStore = Depends(get_object_store),
) -> dict[str, Any]:
    if not principal.is_admin:
        raise HTTPException(status_code=403, detail="Admin privilege required.")
    cutoff = (datetime.now(timezone.utc) - timedelta(days=max(1, settings.retention_days))).isoformat()
    purged_ids = store.purge_expired_jobs(cutoff)
    for jid in purged_ids:
        delete_workspace(settings.workspaces_dir, jid)
        if obj_store.backend_name != "local":
            obj_store.delete(f"jobs/{jid}/{jid}.zip")
    _audit(store, principal, "admin.retention_purge", f"{settings.retention_days}d", request=request, metadata={"purged": len(purged_ids)})
    _snapshot_sqlite_to_object_store(store, obj_store)
    return {"purged_count": len(purged_ids), "cutoff": cutoff}


@app.post("/api/v1/auth/llm/connect", response_model=LLMConnectResponse)
def connect_tenant_llm(
    payload: LLMConnectRequest,
    principal: TenantPrincipal = Depends(get_current_principal),
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
    obj_store: ObjectStore = Depends(get_object_store),
) -> LLMConnectResponse:
    api_key = payload.api_key.strip()
    if not api_key:
        raise HTTPException(status_code=400, detail="api_key cannot be empty.")
    base_url = payload.base_url.strip().rstrip("/")
    if not base_url.startswith(("https://", "http://")):
        raise HTTPException(status_code=400, detail="base_url must start with https:// or http://.")
    model = payload.model.strip() or "gpt-4o-mini"
    _vault.set_llm(
        tenant_id=principal.tenant_id,
        api_key=SecretStr(api_key),
        base_url=base_url,
        model=model,
        provider=payload.provider.strip() or "openai-compatible",
        store=store,
        enc_key=settings.secrets_encryption_key,
    )
    _snapshot_sqlite_to_object_store(store, obj_store)
    return LLMConnectResponse(
        configured=True,
        provider=payload.provider.strip() or "openai-compatible",
        model=model,
        base_url=base_url,
    )


@app.post("/api/v1/auth/llm/disconnect")
def disconnect_tenant_llm(
    principal: TenantPrincipal = Depends(get_current_principal),
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
    obj_store: ObjectStore = Depends(get_object_store),
) -> dict[str, bool]:
    _vault.clear_llm(principal.tenant_id, store=store, enc_key=settings.secrets_encryption_key)
    _snapshot_sqlite_to_object_store(store, obj_store)
    return {"configured": False}


@app.get("/api/v1/pipeline/config")
def pipeline_config(
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
    principal: TenantPrincipal | None = Depends(get_optional_principal),
) -> dict[str, Any]:
    """Expose non-secret UI capability flags scoped to the current tenant."""
    if principal is not None:
        byok_llm = _vault.get_llm(
            principal.tenant_id, store=store, enc_key=settings.secrets_encryption_key
        )
        if byok_llm is not None:
            llm_configured = True
            llm_model = byok_llm["model"]
            llm_provider = byok_llm["provider"]
            llm_source = "byok"
        elif principal.is_admin and _has_secret(settings.llm_api_key):
            llm_configured = True
            llm_model = settings.llm_model
            llm_provider = settings.llm_provider
            llm_source = "env"
        elif _has_secret(settings.llm_api_key):
            llm_configured = True
            llm_model = settings.llm_model
            llm_provider = settings.llm_provider
            llm_source = "env"
        else:
            llm_configured = False
            llm_model = settings.llm_model
            llm_provider = settings.llm_provider
            llm_source = None
        token, repo, base_branch, login, gh_source = _resolve_github_config(
            principal, settings, store=store
        )
    else:
        llm_configured = _has_secret(settings.llm_api_key)
        llm_model = settings.llm_model
        llm_provider = settings.llm_provider
        llm_source = "env" if llm_configured else None
        token, repo, base_branch, login, gh_source = None, None, "main", None, None

    return {
        "app_name": settings.app_name,
        "version": settings.app_version,
        "auth_mode": settings.auth_mode,
        "allow_self_signup": settings.allow_self_signup,
        "authenticated": principal is not None,
        "tenant_id": principal.tenant_id if principal else None,
        "display_name": principal.display_name if principal else None,
        "llm_provider": llm_provider,
        "llm_model": llm_model,
        "llm_configured": llm_configured,
        "llm_source": llm_source,
        "github_configured": bool(_has_secret(token) and repo),
        "github_repo": repo,
        "github_base_branch": base_branch,
        "github_login": login,
        "github_source": gh_source,
        "sandbox_default": settings.enable_sandbox_verify,
        "sandbox_image": settings.sandbox_image,
        "max_upload_mb": round(settings.max_upload_bytes / (1024 * 1024), 1),
        "max_debug_retries": settings.max_debug_retries,
        "db_backend": "postgres" if settings.database_url else "sqlite",
        "storage_backend": settings.storage_backend.lower(),
        "queue_backend": "redis" if settings.redis_url else "thread",
        "secrets_mode": "encrypted_db" if _has_secret(settings.secrets_encryption_key) else "memory",
        "role": principal.role if principal else None,
        "github_sso_enabled": bool(settings.github_oauth_client_id and _has_secret(settings.github_oauth_client_secret)),
        "retention_days": settings.retention_days,
    }


@app.post("/api/v1/pipeline/github/connect", response_model=GitHubConnectResponse)
def connect_github(
    payload: GitHubConnectRequest,
    principal: TenantPrincipal = Depends(get_current_principal),
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
    obj_store: ObjectStore = Depends(get_object_store),
) -> GitHubConnectResponse:
    token_str = payload.github_token.strip()
    if not token_str:
        raise HTTPException(status_code=400, detail="github_token cannot be empty.")
    secret = SecretStr(token_str)
    try:
        info = verify_github_connection(
            github_token=secret,
            github_repo=payload.github_repo.strip(),
            base_branch=payload.github_base_branch.strip() or "main",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        hint = " Check token scopes (Contents, Pull requests, Workflows, Actions)." if code in {401, 403, 404} else ""
        raise HTTPException(status_code=502, detail=f"GitHub verification returned HTTP {code}.{hint}") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"GitHub connection failed: {type(exc).__name__}") from exc

    if not info.can_push:
        raise HTTPException(
            status_code=403,
            detail=f"Token for @{info.login} lacks push permission on {info.repo}.",
        )

    _vault.set_github(
        tenant_id=principal.tenant_id,
        token=secret,
        repo=info.repo,
        base_branch=info.base_branch,
        login=info.login,
        store=store,
        enc_key=settings.secrets_encryption_key,
    )
    _snapshot_sqlite_to_object_store(store, obj_store)
    return GitHubConnectResponse(
        connected=True,
        repo=info.repo,
        base_branch=info.base_branch,
        login=info.login,
        can_push=info.can_push,
    )


@app.post("/api/v1/pipeline/github/disconnect")
def disconnect_github(
    principal: TenantPrincipal = Depends(get_current_principal),
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
    obj_store: ObjectStore = Depends(get_object_store),
) -> dict[str, bool]:
    _vault.clear_github(principal.tenant_id, store=store, enc_key=settings.secrets_encryption_key)
    _snapshot_sqlite_to_object_store(store, obj_store)
    return {"connected": False}


def _validate_cloud_provider(provider: str) -> str:
    p = (provider or "").strip().lower()
    if p not in CLOUD_PROVIDERS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported cloud provider '{provider}'. Allowed: azure, aws, gcp.",
        )
    return p


@app.get("/api/v1/cloud/accounts")
def list_cloud_accounts(
    principal: TenantPrincipal = Depends(get_current_principal),
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
) -> dict[str, Any]:
    """Return masked connection summaries for the tenant's linked Azure, AWS, and GCP OIDC accounts."""
    accounts = []
    for p in CLOUD_PROVIDERS:
        cfg = _vault.get_cloud(
            principal.tenant_id, p, store=store, enc_key=settings.secrets_encryption_key
        )
        accounts.append(summarize_cloud_config(p, cfg))
    return {"accounts": accounts}


@app.post("/api/v1/cloud/accounts/{provider}")
def link_cloud_account(
    provider: str,
    payload: dict[str, Any],
    principal: TenantPrincipal = Depends(get_current_principal),
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
    obj_store: ObjectStore = Depends(get_object_store),
) -> dict[str, Any]:
    """Validate and store a tenant's OIDC cloud account configuration (encrypted at rest when configured)."""
    _require_scope(principal, "cloud:manage")
    p = _validate_cloud_provider(provider)
    model_cls = {
        "azure": AzureCloudLinkRequest,
        "aws": AWSCloudLinkRequest,
        "gcp": GCPCloudLinkRequest,
    }[p]
    try:
        validated = model_cls.model_validate(payload)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    cfg = validated.model_dump()
    _vault.set_cloud(
        principal.tenant_id, p, cfg, store=store, enc_key=settings.secrets_encryption_key
    )
    _audit(store, principal, "cloud.link", p)
    _snapshot_sqlite_to_object_store(store, obj_store)
    return summarize_cloud_config(p, cfg)


@app.delete("/api/v1/cloud/accounts/{provider}")
def unlink_cloud_account(
    provider: str,
    principal: TenantPrincipal = Depends(get_current_principal),
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
    obj_store: ObjectStore = Depends(get_object_store),
) -> dict[str, Any]:
    _require_scope(principal, "cloud:manage")
    p = _validate_cloud_provider(provider)
    _vault.clear_cloud(
        principal.tenant_id, p, store=store, enc_key=settings.secrets_encryption_key
    )
    _audit(store, principal, "cloud.unlink", p)
    _snapshot_sqlite_to_object_store(store, obj_store)
    return {"provider": p, "connected": False}


@app.post("/api/v1/cloud/accounts/{provider}/sync-github")
def sync_cloud_account_to_github(
    provider: str,
    principal: TenantPrincipal = Depends(get_current_principal),
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
) -> dict[str, Any]:
    """Encrypt and sync a linked Azure/AWS/GCP OIDC configuration to the tenant's GitHub repository."""
    _require_scope(principal, "cloud:manage")
    p = _validate_cloud_provider(provider)
    cfg = _vault.get_cloud(
        principal.tenant_id, p, store=store, enc_key=settings.secrets_encryption_key
    )
    if not cfg:
        raise HTTPException(status_code=404, detail=f"No {p.upper()} account linked for this workspace.")
    token, repo, _, _, _ = _resolve_github_config(principal, settings, store=store)
    if not _has_secret(token) or not repo:
        raise HTTPException(status_code=400, detail="Connect GitHub first before syncing cloud config.")
    assert token is not None
    _enforce_quota(store, principal, "cloud_syncs_per_month", settings.default_plan)

    secrets_map, vars_map = build_github_actions_payload(p, cfg)
    try:
        result = sync_cloud_config_to_github(token, repo, secrets_map, vars_map)
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"GitHub Actions config sync returned HTTP {exc.response.status_code}. Check PAT Secrets & Variables permissions.",
        ) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"GitHub config sync failed: {type(exc).__name__}",
        ) from exc
    _audit(store, principal, "cloud.sync_github", f"{p}:{repo}")
    return {"provider": p, "repo": repo, **result}


@app.get("/api/v1/pipeline/graph")
def pipeline_graph(mode: str = Query(default="mlops")) -> dict[str, str]:
    """Return the compiled LangGraph Mermaid flowchart for mlops or llmops."""
    if mode.lower() == "llmops":
        return {"mermaid": get_llmops_mermaid(), "mode": "llmops"}
    return {"mermaid": get_pipeline_mermaid(), "mode": "mlops"}


@app.post("/api/v1/pipeline/upload", response_model=UploadResponse)
async def upload_notebook(
    response: Response,
    file: UploadFile = File(...),
    sync: bool = Query(default=False, description="Set true to block until completion (200 OK)."),
    app_name: str = Form(default="mlops-service"),
    pipeline_mode: str = Form(default="mlops"),
    deploy_targets: str = Form(default="azure,ghcr"),
    enable_sandbox: bool | None = Form(default=None),
    principal: TenantPrincipal = Depends(get_current_principal),
    settings: Settings = Depends(get_settings),
    fallback_llm: LLMClient = Depends(get_llm_dependency),
    store: JobStore = Depends(get_job_store),
    obj_store: ObjectStore = Depends(get_object_store),
) -> UploadResponse:
    _require_scope(principal, "jobs:run")
    _enforce_rate_limit(
        _upload_limiter, f"upload:{principal.tenant_id}", settings.upload_rate_limit_per_min
    )
    _enforce_quota(store, principal, "jobs_per_month", settings.default_plan)
    mode = (pipeline_mode or "mlops").strip().lower()
    if mode not in ALLOWED_PIPELINE_MODES:
        raise HTTPException(status_code=400, detail="pipeline_mode must be 'mlops' or 'llmops'.")
    allowed_exts = ALLOWED_LLMOPS_EXTENSIONS if mode == "llmops" else ALLOWED_EXTENSIONS
    if not file.filename or not file.filename.lower().endswith(allowed_exts):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type for {mode.upper()}. Allowed: {', '.join(allowed_exts)}.",
        )
    if not APP_NAME_RE.match(app_name):
        raise HTTPException(
            status_code=400,
            detail="Invalid app_name (use letters, digits, hyphens, or underscores; max 49 chars).",
        )
    try:
        parsed_targets = _parse_deploy_targets(deploy_targets)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    raw_bytes = await file.read(settings.max_upload_bytes + 1)
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file exceeds limit of {settings.max_upload_bytes} bytes.",
        )

    llm_client = _resolve_llm_client(principal, settings, fallback_llm, store=store)
    if isinstance(llm_client, OpenAICompatibleLLMClient) and not llm_client.is_configured:
        raise HTTPException(
            status_code=503,
            detail="LLM_API_KEY is not configured. Click 'Configure LLM' to add your own API key (BYOK).",
        )

    lower_name = file.filename.lower()
    try:
        if lower_name.endswith(".pkl"):
            parse_pickle_bytes(raw_bytes, filename=file.filename)
            input_type = "pkl"
        elif lower_name.endswith(".zip"):
            parse_project_zip_bytes(raw_bytes, filename=file.filename)
            input_type = "zip"
        elif lower_name.endswith(".py") and mode == "llmops":
            input_type = "py"
        else:
            parse_notebook_bytes(raw_bytes, filename=file.filename)
            input_type = "ipynb"
    except NotebookIngestionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    job_id = uuid.uuid4().hex[:12]
    use_sandbox = settings.enable_sandbox_verify if enable_sandbox is None else enable_sandbox
    store.create_job(
        job_id=job_id,
        notebook_name=file.filename,
        status="queued",
        owner_id=principal.tenant_id,
        pipeline_mode=mode,
    )
    _audit(store, principal, "job.upload", job_id, metadata={"mode": mode, "input_type": input_type})
    _schedule_snapshot_sqlite(store, obj_store)
    _metrics.record_upload(input_type)

    if sync:
        try:
            final_state = _run_pipeline_job(
                job_id=job_id,
                notebook_name=file.filename,
                raw_bytes=raw_bytes,
                app_name=app_name,
                deploy_targets=parsed_targets,
                enable_sandbox=use_sandbox,
                settings=settings,
                llm_client=llm_client,
                store=store,
                obj_store=obj_store,
                pipeline_mode=mode,
            )
        except NotebookIngestionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Pipeline execution failed: {type(exc).__name__}",
            ) from exc

        return UploadResponse(
            job_id=job_id,
            status=final_state["status"],
            pipeline_mode=mode,
            generated_files=sorted(
                set(final_state["files"].keys())
                | set(final_state.get("binary_files", {}).keys())
            ),
            diff_report=final_state["diff_report"],
        )

    if settings.redis_url and isinstance(fallback_llm, OpenAICompatibleLLMClient) and _vault.get_llm(principal.tenant_id, store=store, enc_key=settings.secrets_encryption_key) is None:
        input_key = f"inputs/{job_id}/{Path(file.filename).name}"
        obj_store.put_bytes(input_key, raw_bytes)
        RedisJobQueue(settings.redis_url, queue_name=settings.redis_queue_name).enqueue(
            {
                "job_id": job_id,
                "notebook_name": file.filename,
                "input_object_key": input_key,
                "app_name": app_name,
                "pipeline_mode": mode,
                "deploy_targets": parsed_targets,
                "max_repair_retries": settings.max_repair_retries,
                "enable_sandbox_verify": use_sandbox,
                "sandbox_image": settings.sandbox_image,
                "sandbox_timeout_seconds": settings.sandbox_timeout_seconds,
            }
        )
        _schedule_snapshot_sqlite(store, obj_store)
        response.status_code = 202
        return UploadResponse(
            job_id=job_id,
            status="queued",
            pipeline_mode=mode,
            message="Enqueued on durable Redis worker queue.",
        )

    executor = _get_executor(settings.max_worker_threads)

    def _safe_worker() -> None:
        try:
            _run_pipeline_job(
                job_id=job_id,
                notebook_name=file.filename or "notebook.ipynb",
                raw_bytes=raw_bytes,
                app_name=app_name,
                deploy_targets=parsed_targets,
                enable_sandbox=use_sandbox,
                settings=settings,
                llm_client=llm_client,
                store=store,
                obj_store=obj_store,
                pipeline_mode=mode,
            )
        except Exception:
            return

    executor.submit(_safe_worker)
    response.status_code = 202
    return UploadResponse(
        job_id=job_id,
        status="queued",
        pipeline_mode=mode,
        message=f"{mode.upper()} job accepted. Poll /jobs/{{job_id}} or stream /jobs/{{job_id}}/events.",
    )


@app.get("/api/v1/pipeline/jobs", response_model=list[JobSummary])
def list_jobs(
    principal: TenantPrincipal = Depends(get_current_principal),
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
) -> list[JobSummary]:
    _enforce_rate_limit(_api_limiter, f"api:{principal.tenant_id}", settings.rate_limit_per_min)
    seen: set[str] = set()
    summaries: list[JobSummary] = []

    owner_filter = None if principal.is_admin else principal.tenant_id
    for rec in store.list_jobs(limit=50, owner_id=owner_filter):
        seen.add(rec["job_id"])
        diff = rec.get("diff_report")
        summaries.append(
            JobSummary(
                job_id=rec["job_id"],
                notebook_name=rec["notebook_name"],
                pipeline_mode=rec.get("pipeline_mode", "mlops"),
                status=rec["status"],
                current_stage=rec["current_stage"],
                updated_at=rec["updated_at"],
                judge_score=diff.judge_score if diff else None,
                ci_status=rec.get("ci_status"),
                owner_id=rec.get("owner_id"),
            )
        )

    if principal.is_admin and settings.workspaces_dir.exists():
        for child in sorted(settings.workspaces_dir.iterdir(), reverse=True):
            if not child.is_dir() or child.name in seen:
                continue
            try:
                validate_job_id(child.name)
                state = load_job_state(settings.workspaces_dir, child.name)
            except (ValueError, FileNotFoundError):
                continue
            meta = state["meta"]
            diff = state["diff_report"]
            summaries.append(
                JobSummary(
                    job_id=child.name,
                    notebook_name=f"{child.name}.ipynb",
                    status=meta["status"],
                    current_stage="done",
                    updated_at=str(child.stat().st_mtime),
                    judge_score=diff.judge_score,
                    owner_id="local",
                )
            )
    return summaries


@app.get("/api/v1/pipeline/jobs/{job_id}", response_model=JobStatusResponse)
def get_job_status(
    job_id: str,
    principal: TenantPrincipal = Depends(get_current_principal),
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
) -> JobStatusResponse:
    try:
        validate_job_id(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    record = store.get_job(job_id)
    if record is not None:
        _assert_job_access(record, principal)
        previews: dict[str, str] = {}
        diff_report: DiffReport | None = record["diff_report"]
        if record["status"] in PREVIEWABLE_STATUSES:
            try:
                disk = load_job_state(settings.workspaces_dir, job_id)
                previews = disk["previews"]
                diff_report = disk["diff_report"]
            except FileNotFoundError:
                pass
        return JobStatusResponse(
            job_id=job_id,
            pipeline_mode=record.get("pipeline_mode", "mlops"),
            status=record["status"],
            current_stage=record["current_stage"],
            notebook_name=record["notebook_name"],
            error=record["error"],
            stage_logs=record["stage_logs"],
            warnings=diff_report.warnings if diff_report else record["warnings"],
            generated_files=record["generated_files"],
            file_previews=previews,
            diff_report=diff_report,
            pr_url=record.get("pr_url"),
            pr_number=record.get("pr_number"),
            branch_name=record.get("branch_name"),
            head_sha=record.get("head_sha"),
            ci_status=record.get("ci_status"),
            ci_summary=record.get("ci_summary", []),
            ci_run_url=record.get("ci_run_url"),
            ci_gate_active=record.get("ci_gate_active", False),
            target_repo=record.get("target_repo"),
        )

    if not principal.is_admin:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    try:
        state = load_job_state(settings.workspaces_dir, job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    meta = state["meta"]
    diff_report = state["diff_report"]
    return JobStatusResponse(
        job_id=job_id,
        status=meta["status"],
        current_stage="done",
        stage_logs=meta.get("stage_logs", []),
        warnings=diff_report.warnings,
        generated_files=meta.get("generated_files", []),
        file_previews=state["previews"],
        diff_report=diff_report,
    )


@app.get("/api/v1/pipeline/jobs/{job_id}/events")
async def stream_job_events(
    job_id: str,
    principal: TenantPrincipal = Depends(get_current_principal),
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
) -> StreamingResponse:
    try:
        validate_job_id(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    rec = store.get_job(job_id)
    if rec is not None:
        _assert_job_access(rec, principal)
    else:
        if not principal.is_admin:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
        try:
            load_job_state(settings.workspaces_dir, job_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    async def _event_gen() -> AsyncIterator[str]:
        last_payload = ""
        for _ in range(480):
            current = store.get_job(job_id)
            if current is None:
                disk = load_job_state(settings.workspaces_dir, job_id)
                payload = {
                    "job_id": job_id,
                    "status": disk["meta"]["status"],
                    "current_stage": "done",
                    "stage_logs": disk["meta"].get("stage_logs", []),
                    "error": None,
                }
                yield f"event: complete\ndata: {json.dumps(payload)}\n\n"
                return

            payload = {
                "job_id": job_id,
                "status": current["status"],
                "current_stage": current["current_stage"],
                "stage_logs": current["stage_logs"],
                "error": current["error"],
            }
            serialized = json.dumps(payload)
            if serialized != last_payload:
                last_payload = serialized
                event_name = "complete" if current["status"] in TERMINAL_STATUSES else "update"
                yield f"event: {event_name}\ndata: {serialized}\n\n"
                if current["status"] in TERMINAL_STATUSES:
                    return
            await asyncio.sleep(0.25)

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/v1/pipeline/jobs/{job_id}/files/{file_path:path}")
def get_job_file_content(
    job_id: str,
    file_path: str,
    principal: TenantPrincipal = Depends(get_current_principal),
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
    obj_store: ObjectStore = Depends(get_object_store),
) -> dict[str, Any]:
    try:
        validate_job_id(job_id)
        rec = store.get_job(job_id)
        if rec is not None:
            _assert_job_access(rec, principal)
        elif not principal.is_admin:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
        _ensure_workspace_restored(settings.workspaces_dir, job_id, obj_store, store)
        content, is_binary, size = read_workspace_file(settings.workspaces_dir, job_id, file_path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "job_id": job_id,
        "path": file_path,
        "content": content,
        "is_binary": is_binary,
        "lines": len(content.splitlines()),
        "bytes": size,
    }


@app.get("/api/v1/pipeline/jobs/{job_id}/download")
def download_job_archive(
    job_id: str,
    principal: TenantPrincipal = Depends(get_current_principal),
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
    obj_store: ObjectStore = Depends(get_object_store),
):
    try:
        validate_job_id(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    rec = store.get_job(job_id)
    if rec is not None:
        _assert_job_access(rec, principal)
    elif not principal.is_admin:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    if rec and rec.get("ci_gate_active") and rec.get("ci_status") != "passed":
        raise HTTPException(
            status_code=409,
            detail=f"Download locked until GitHub CI/CD checks pass (current status: {rec.get('ci_status')}).",
        )

    try:
        zip_path = create_workspace_zip(settings.workspaces_dir, job_id)
    except FileNotFoundError:
        blob_bytes = obj_store.get_bytes(f"jobs/{job_id}/{job_id}.zip")
        if blob_bytes is None:
            raise HTTPException(status_code=404, detail=f"Workspace for job {job_id} not found")
        return Response(
            content=blob_bytes,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{job_id}-mlops-repo.zip"'},
        )

    return FileResponse(
        path=zip_path,
        media_type="application/zip",
        filename=f"{job_id}-mlops-repo.zip",
    )


@app.delete("/api/v1/pipeline/jobs/{job_id}")
def delete_job_endpoint(
    job_id: str,
    principal: TenantPrincipal = Depends(get_current_principal),
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
    obj_store: ObjectStore = Depends(get_object_store),
) -> dict[str, Any]:
    try:
        validate_job_id(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    _require_scope(principal, "jobs:delete")
    rec = store.get_job(job_id)
    if rec is not None:
        _assert_job_access(rec, principal)
    elif not principal.is_admin:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    deleted_db = store.delete_job(job_id)
    deleted_ws = delete_workspace(settings.workspaces_dir, job_id)
    if obj_store.backend_name != "local":
        obj_store.delete(f"jobs/{job_id}/{job_id}.zip")
    if not deleted_db and not deleted_ws:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    _audit(store, principal, "job.delete", job_id)
    _schedule_snapshot_sqlite(store, obj_store)
    return {"deleted": True, "job_id": job_id}


@app.post("/api/v1/pipeline/jobs/{job_id}/deploy", response_model=DeployResponse)
def deploy_job_to_github(
    job_id: str,
    payload: DeployRequest,
    principal: TenantPrincipal = Depends(get_current_principal),
    settings: Settings = Depends(get_settings),
    fallback_llm: LLMClient = Depends(get_llm_dependency),
    store: JobStore = Depends(get_job_store),
    obj_store: ObjectStore = Depends(get_object_store),
) -> DeployResponse:
    _require_scope(principal, "jobs:run")
    if not payload.confirm:
        raise HTTPException(
            status_code=400,
            detail="Deployment requires explicit confirmation (confirm=true).",
        )
    token, repo, base_branch, _, _ = _resolve_github_config(principal, settings, store=store)
    if not _has_secret(token) or (not repo and not payload.create_new_repo):
        raise HTTPException(
            status_code=400,
            detail="Connect GitHub first (or set GITHUB_TOKEN and GITHUB_REPO in .env).",
        )
    assert token is not None

    try:
        validate_job_id(job_id)
        rec = store.get_job(job_id)
        if rec is not None:
            _assert_job_access(rec, principal)
        elif not principal.is_admin:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
        _ensure_workspace_restored(settings.workspaces_dir, job_id, obj_store, store)
        state = load_job_state(settings.workspaces_dir, job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    target_repo = repo or ""
    target_base_branch = base_branch
    if payload.create_new_repo:
        requested_name = (payload.new_repo_name or f"mlops-service-{job_id}").strip()
        try:
            created = create_github_repository(
                github_token=token,
                repo_name=requested_name,
                private=payload.new_repo_private,
                description=f"Autonomous {rec.get('pipeline_mode', 'mlops') if rec else 'mlops'} service for job {job_id}",
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except httpx.HTTPStatusError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"GitHub repo creation returned HTTP {exc.response.status_code}. Check token repo creation permission.",
            ) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"GitHub repo creation failed: {type(exc).__name__}",
            ) from exc
        target_repo = created.repo
        target_base_branch = created.base_branch

    branch_name = payload.branch_name or f"mlops/job-{job_id}"
    pr_title = payload.pr_title or f"chore(mlops): scaffold service for job {job_id}"

    if payload.sync_cloud_config:
        _sync_linked_clouds_to_repo(principal, settings, store, token, target_repo, job_id)

    try:
        result = publish_workspace_to_github(
            project_dir=state["project_dir"],
            github_token=token,
            github_repo=target_repo,
            base_branch=target_base_branch,
            branch_name=branch_name,
            pr_title=pr_title,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"GitHub API returned HTTP {exc.response.status_code}.",
        ) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"GitHub API request failed: {type(exc).__name__}",
        ) from exc

    store.ensure_job_from_disk(
        job_id=job_id,
        notebook_name=f"{job_id}.ipynb",
        status=state["meta"]["status"],
        stage_logs=state["meta"].get("stage_logs", []),
        generated_files=state["meta"].get("generated_files", []),
        diff_report=state["diff_report"],
    )

    if payload.gate_on_ci:
        store.update_ci_state(
            job_id=job_id,
            status="awaiting_ci",
            current_stage="ci_cd",
            ci_status="pending",
            pr_url=result.pr_url,
            pr_number=result.pr_number,
            branch_name=result.branch_name,
            head_sha=result.head_sha,
            ci_summary=[],
            ci_gate_active=True,
            target_repo=target_repo,
            append_log=f"ci_cd: opened PR #{result.pr_number} on {target_repo}; waiting for GitHub Actions to pass",
        )
        _schedule_snapshot_sqlite(store, obj_store)
        llm_client = _resolve_llm_client(principal, settings, fallback_llm, store=store)
        _get_executor(settings.max_worker_threads).submit(
            _poll_ci_until_done,
            job_id,
            token,
            target_repo,
            result.branch_name,
            result.head_sha,
            store,
            obj_store,
            llm_client,
            settings,
            payload.auto_debug,
            payload.auto_merge_deploy,
            target_base_branch,
            result.pr_number,
        )
        return DeployResponse(
            job_id=job_id,
            status="awaiting_ci",
            branch_name=result.branch_name,
            pr_url=result.pr_url,
            pr_number=result.pr_number,
            head_sha=result.head_sha,
            ci_status="pending",
            target_repo=target_repo,
            message=(
                f"Opened PR #{result.pr_number} on {target_repo}. "
                + (
                    "Watching CI and auto-merging to deploy once checks pass."
                    if payload.auto_merge_deploy
                    else "Download and completion locked until CI/CD passes."
                )
            ),
        )

    store.update_ci_state(
        job_id=job_id,
        status="completed",
        current_stage="done",
        ci_status="not_gated",
        pr_url=result.pr_url,
        pr_number=result.pr_number,
        branch_name=result.branch_name,
        head_sha=result.head_sha,
        ci_gate_active=False,
        target_repo=target_repo,
        append_log=f"deploy: opened PR #{result.pr_number} on {target_repo}",
    )
    _schedule_snapshot_sqlite(store, obj_store)
    return DeployResponse(
        job_id=job_id,
        status="pr_opened",
        branch_name=result.branch_name,
        pr_url=result.pr_url,
        pr_number=result.pr_number,
        head_sha=result.head_sha,
        ci_status="not_gated",
        target_repo=target_repo,
        message=f"Opened pull request on {target_repo}",
    )


@app.get("/api/v1/pipeline/jobs/{job_id}/ci-status", response_model=CIStatusResponse)
def refresh_ci_status(
    job_id: str,
    principal: TenantPrincipal = Depends(get_current_principal),
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
    obj_store: ObjectStore = Depends(get_object_store),
) -> CIStatusResponse:
    try:
        validate_job_id(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    rec = store.get_job(job_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    _assert_job_access(rec, principal)
    branch_name = rec.get("branch_name")
    if not branch_name:
        return CIStatusResponse(
            job_id=job_id,
            status=rec["status"],
            ci_status=rec.get("ci_status") or "not_started",
            summary=rec.get("ci_summary", []),
        )

    token, repo, base_branch, _, _ = _resolve_github_config(principal, settings, store=store)
    target_repo = rec.get("target_repo") or repo
    if _has_secret(token) and target_repo and rec.get("status") in {"deploying", "deploy_failed"}:
        assert token is not None
        try:
            merge_sha = rec.get("head_sha") if rec.get("status") == "deploying" else None
            res = get_latest_main_deploy_status(
                token, target_repo, base_branch=base_branch, merge_sha=merge_sha
            )
            new_status = rec["status"]
            new_stage = rec["current_stage"]
            new_ci_status = rec.get("ci_status") or "deploying"
            log_line = None
            gate_val: bool | None = None
            if res.ci_status == "passed":
                new_status, new_stage, new_ci_status, gate_val = "deployed", "done", "passed", False
                log_line = f"deploy: live GitHub run on {target_repo}/{base_branch} succeeded"
                diff_ok: DiffReport | None = rec.get("diff_report")
                if diff_ok is not None and diff_ok.debug_history:
                    updated_hist = list(diff_ok.debug_history)
                    updated_hist[-1] = {**updated_hist[-1], "resolved": True}
                    store.update_diff_report(job_id, diff_ok.model_copy(update={"debug_history": updated_hist}))
                _metrics.record_job_status("deployed")
            elif res.ci_status == "failed":
                new_status, new_stage, new_ci_status = "deploy_failed", "deploy_failed", "failed"
            elif res.ci_status == "pending":
                new_status, new_stage, new_ci_status = "deploying", "deploy", "deploying"

            store.update_ci_state(
                job_id=job_id,
                status=new_status,
                current_stage=new_stage,
                ci_status=new_ci_status,
                ci_summary=res.summary or None,
                ci_run_url=res.run_url,
                ci_gate_active=gate_val,
                append_log=log_line,
            )
            _schedule_snapshot_sqlite(store, obj_store)
            rec = store.get_job(job_id) or rec
        except httpx.HTTPStatusError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"GitHub Actions status check returned HTTP {exc.response.status_code}.",
            ) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"GitHub API request failed: {type(exc).__name__}",
            ) from exc
    elif (
        _has_secret(token)
        and target_repo
        and rec.get("status") != "deployed"
        and rec.get("ci_status") not in {"passed", "deploying"}
    ):
        assert token is not None
        try:
            res = get_branch_ci_status(token, target_repo, branch_name, head_sha=rec.get("head_sha"))
            new_status = rec["status"]
            new_stage = rec["current_stage"]
            log_line = None
            if res.ci_status == "passed":
                new_status, new_stage = "ci_passed", "ci_passed"
                log_line = "ci_cd: all GitHub Actions checks passed — download and merge unlocked"
            elif res.ci_status == "failed":
                new_status, new_stage = "ci_failed", "ci_failed"
                log_line = "ci_cd: GitHub Actions check failed — completion blocked until resolved"
            elif rec.get("ci_gate_active"):
                new_status, new_stage = "awaiting_ci", "ci_cd"

            store.update_ci_state(
                job_id=job_id,
                status=new_status,
                current_stage=new_stage,
                ci_status=res.ci_status,
                ci_summary=res.summary,
                ci_run_url=res.run_url,
                append_log=log_line,
            )
            _schedule_snapshot_sqlite(store, obj_store)
            rec = store.get_job(job_id) or rec
        except httpx.HTTPStatusError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"GitHub Actions status check returned HTTP {exc.response.status_code}.",
            ) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"GitHub API request failed: {type(exc).__name__}",
            ) from exc

    return CIStatusResponse(
        job_id=job_id,
        status=rec["status"],
        ci_status=rec.get("ci_status") or "pending",
        pr_url=rec.get("pr_url"),
        pr_number=rec.get("pr_number"),
        branch_name=rec.get("branch_name"),
        ci_run_url=rec.get("ci_run_url"),
        summary=rec.get("ci_summary", []),
    )


def _ensure_workspace_restored(
    workspaces_dir: Path,
    job_id: str,
    obj_store: ObjectStore | None,
    store: JobStore | None = None,
) -> bool:
    """Restore an ephemeral job workspace from object storage if missing on local disk."""
    validate_job_id(job_id)
    job_dir = (workspaces_dir.resolve() / job_id).resolve()
    if (job_dir / "job_meta.json").is_file() and (job_dir / "repo").is_dir():
        return True
    if obj_store is None or obj_store.backend_name == "local":
        return False
    raw_zip = obj_store.get_bytes(f"jobs/{job_id}/{job_id}.zip")
    if not raw_zip:
        return False
    rec = store.get_job(job_id) if store is not None else None
    restore_workspace_from_zip_bytes(
        workspaces_dir=workspaces_dir,
        job_id=job_id,
        zip_bytes=raw_zip,
        diff_report=rec.get("diff_report") if rec else None,
        stage_logs=rec.get("stage_logs") if rec else None,
        status=str(rec.get("status") or "completed") if rec else "completed",
    )
    return True


@app.post("/api/v1/pipeline/jobs/{job_id}/ci-debug", response_model=CIDebugResponse)
def trigger_ci_auto_debug(
    job_id: str,
    principal: TenantPrincipal = Depends(get_current_principal),
    settings: Settings = Depends(get_settings),
    fallback_llm: LLMClient = Depends(get_llm_dependency),
    store: JobStore = Depends(get_job_store),
    obj_store: ObjectStore = Depends(get_object_store),
) -> CIDebugResponse:
    _require_scope(principal, "jobs:run")
    _enforce_quota(store, principal, "ci_debug_per_month", settings.default_plan)
    try:
        validate_job_id(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    rec = store.get_job(job_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    _assert_job_access(rec, principal)
    branch_name = rec.get("branch_name")
    if not branch_name:
        raise HTTPException(status_code=400, detail="Job has no GitHub PR branch yet.")

    token, repo, _, _, _ = _resolve_github_config(principal, settings, store=store)
    if not _has_secret(token) or not repo:
        raise HTTPException(status_code=400, detail="Connect GitHub first to auto-debug CI failures.")
    llm_client = _resolve_llm_client(principal, settings, fallback_llm, store=store)
    if isinstance(llm_client, OpenAICompatibleLLMClient) and not llm_client.is_configured:
        raise HTTPException(status_code=503, detail="Configure an LLM key (BYOK) before auto-debugging CI.")
    assert token is not None

    try:
        dbg = _run_ci_auto_debug(
            job_id=job_id,
            token=token,
            repo=rec.get("target_repo") or repo,
            branch_name=branch_name,
            head_sha=rec.get("head_sha"),
            llm_client=llm_client,
            settings=settings,
            store=store,
            obj_store=obj_store,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"GitHub API returned HTTP {exc.response.status_code} during auto-debug.",
        ) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"GitHub API failed during auto-debug: {type(exc).__name__}",
        ) from exc

    if dbg.status == "awaiting_ci":
        _get_executor(settings.max_worker_threads).submit(
            _poll_ci_until_done,
            job_id,
            token,
            rec.get("target_repo") or repo,
            branch_name,
            dbg.head_sha,
            store,
            obj_store,
            llm_client,
            settings,
            False,
            True,
            "main",
            rec.get("pr_number"),
        )
    return dbg


def _record_deploy_debug_history(
    store: JobStore,
    obj_store: ObjectStore | None,
    job_id: str,
    diff: DiffReport,
    attempt_num: int,
    job_name: str,
    error_type: str,
    summary: str,
    patched_files: list[str],
    status: str,
    ci_status: str,
    current_stage: str,
    log_line: str,
    *,
    pr_url: str | None = None,
    pr_number: int | None = None,
    branch_name: str | None = None,
    head_sha: str | None = None,
    ci_run_url: str | None = None,
    ci_gate_active: bool | None = None,
    project_dir: Path | None = None,
) -> None:
    entry: dict[str, object] = {
        "attempt": attempt_num,
        "source": "github_deploy",
        "job_name": job_name,
        "error_type": error_type,
        "summary": summary,
        "failing_files": [],
        "patched_files": patched_files,
        "validation_ok": True,
        "judge_ok": True,
        "resolved": False,
    }
    updated_diff = diff.model_copy(
        update={
            "debug_attempts": attempt_num,
            "debug_history": [*diff.debug_history, entry],
        }
    )
    store.update_diff_report(job_id, updated_diff)
    if project_dir is not None and project_dir.exists():
        (project_dir.parent / "diff_report.json").write_text(updated_diff.model_dump_json(indent=2), encoding="utf-8")
    store.update_ci_state(
        job_id=job_id,
        status=status,
        current_stage=current_stage,
        ci_status=ci_status,
        pr_url=pr_url,
        pr_number=pr_number,
        branch_name=branch_name,
        head_sha=head_sha,
        ci_run_url=ci_run_url,
        ci_gate_active=ci_gate_active,
        append_log=log_line,
    )
    _schedule_snapshot_sqlite(store, obj_store)


@app.post("/api/v1/pipeline/jobs/{job_id}/deploy-debug", response_model=CIDebugResponse)
def trigger_deploy_auto_debug(
    job_id: str,
    principal: TenantPrincipal = Depends(get_current_principal),
    settings: Settings = Depends(get_settings),
    fallback_llm: LLMClient = Depends(get_llm_dependency),
    store: JobStore = Depends(get_job_store),
    obj_store: ObjectStore = Depends(get_object_store),
) -> CIDebugResponse:
    """Diagnose a failed post-merge deploy workflow, auto-fix perms/config/code, and retry."""
    _require_scope(principal, "jobs:run")
    _enforce_quota(store, principal, "ci_debug_per_month", settings.default_plan)
    try:
        validate_job_id(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    rec = store.get_job(job_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    _assert_job_access(rec, principal)
    diff: DiffReport | None = rec.get("diff_report")
    if diff is None:
        raise HTTPException(status_code=400, detail=f"Job {job_id} has no diff_report to debug.")
    if diff.debug_attempts >= settings.max_debug_retries:
        raise HTTPException(
            status_code=409,
            detail=f"Auto-debug retry budget exhausted ({diff.debug_attempts}/{settings.max_debug_retries}).",
        )

    token, repo, base_branch, _, _ = _resolve_github_config(principal, settings, store=store)
    target_repo = rec.get("target_repo") or repo
    if not _has_secret(token) or not target_repo:
        raise HTTPException(status_code=400, detail="Connect GitHub first to retry and auto-fix deployment.")
    assert token is not None

    attempt_num = diff.debug_attempts + 1
    try:
        job_name, fail_log = fetch_failed_ci_logs(token, target_repo, base_branch, event="push")
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"GitHub API returned HTTP {exc.response.status_code} while reading deploy logs.",
        ) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"GitHub API failed while reading deploy logs: {type(exc).__name__}",
        ) from exc

    low = fail_log.lower()

    # 1) Unfixable Entra ID OIDC subject trust mismatch — explain clearly without wasting reruns.
    if "aadsts700213" in low or "no matching federated identity record" in low:
        msg = (
            f"Azure OIDC trust missing for {target_repo} (AADSTS700213). "
            "Add Entra ID federated credentials for this repository on your Azure app registration, then retry."
        )
        _record_deploy_debug_history(
            store, obj_store, job_id, diff, attempt_num, job_name,
            "AzureOIDCTrust", msg, [],
            status="deploy_failed", ci_status="failed", current_stage="deploy_failed",
            log_line=f"deploy_debug: attempt {attempt_num}/{settings.max_debug_retries} — {msg}",
        )
        return CIDebugResponse(
            job_id=job_id,
            status="deploy_failed",
            debug_attempt=attempt_num,
            max_debug_retries=settings.max_debug_retries,
            error_type="AzureOIDCTrust",
            message=msg,
        )

    # 2) GHCR permission denied — enable Actions write permission & re-run failed jobs.
    if (
        "error from registry: denied" in low
        or "installation not allowed to write" in low
        or ("publish-ghcr" in job_name.lower() and "denied" in low)
    ):
        try:
            enable_actions_workflow_write(token, target_repo)
            run_id, run_url, run_sha = rerun_failed_workflow_jobs(token, target_repo, branch_name=base_branch, event="push")
        except httpx.HTTPStatusError as exc:
            raise HTTPException(status_code=502, detail=f"GitHub rerun returned HTTP {exc.response.status_code}.") from exc
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"GitHub rerun failed: {type(exc).__name__}") from exc
        msg = (
            f"Enabled Actions write permissions on {target_repo} and re-ran failed workflow jobs"
            + (f" (run #{run_id})." if run_id else ".")
        )
        _record_deploy_debug_history(
            store, obj_store, job_id, diff, attempt_num, job_name,
            "GHCRPermissions", msg, [],
            status="deploying", ci_status="deploying", current_stage="deploy",
            head_sha=run_sha, ci_run_url=run_url,
            log_line=f"deploy_debug: attempt {attempt_num}/{settings.max_debug_retries} — {msg}",
        )
        _get_executor(settings.max_worker_threads).submit(
            _poll_main_deploy_until_done, job_id, token, target_repo, base_branch, run_sha, store, obj_store,
        )
        return CIDebugResponse(
            job_id=job_id, status="deploying", debug_attempt=attempt_num,
            max_debug_retries=settings.max_debug_retries, error_type="GHCRPermissions", message=msg,
        )

    # 3) Missing cloud secret/var or transient infra/network error — sync clouds & re-run failed jobs.
    infra_markers = (
        "repository variable is required",
        "not all values are present",
        "502 bad gateway",
        "503 service unavailable",
        "504 gateway timeout",
        "connection reset",
        "temporary failure",
        "timed out",
        "rate limit",
        "too many requests",
        "unexpected eof",
    )
    if any(m in low for m in infra_markers):
        synced = _sync_linked_clouds_to_repo(principal, settings, store, token, target_repo, job_id)
        try:
            run_id, run_url, run_sha = rerun_failed_workflow_jobs(token, target_repo, branch_name=base_branch, event="push")
        except httpx.HTTPStatusError as exc:
            raise HTTPException(status_code=502, detail=f"GitHub rerun returned HTTP {exc.response.status_code}.") from exc
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"GitHub rerun failed: {type(exc).__name__}") from exc
        sync_note = f"Synced {', '.join(synced)} config and " if synced else ""
        msg = f"{sync_note}re-ran failed deploy jobs on {target_repo}" + (f" (run #{run_id})." if run_id else ".")
        _record_deploy_debug_history(
            store, obj_store, job_id, diff, attempt_num, job_name,
            "CloudConfigOrTransient", msg, [],
            status="deploying", ci_status="deploying", current_stage="deploy",
            head_sha=run_sha, ci_run_url=run_url,
            log_line=f"deploy_debug: attempt {attempt_num}/{settings.max_debug_retries} — {msg}",
        )
        _get_executor(settings.max_worker_threads).submit(
            _poll_main_deploy_until_done, job_id, token, target_repo, base_branch, run_sha, store, obj_store,
        )
        return CIDebugResponse(
            job_id=job_id, status="deploying", debug_attempt=attempt_num,
            max_debug_retries=settings.max_debug_retries, error_type="CloudConfigOrTransient", message=msg,
        )

    # 4) Try LLM code/test auto-debug via a safe fix branch + PR (never push directly to main).
    llm_client = _resolve_llm_client(principal, settings, fallback_llm, store=store)
    llm_ready = not (isinstance(llm_client, OpenAICompatibleLLMClient) and not llm_client.is_configured)
    if llm_ready and fail_log.strip():
        try:
            _ensure_workspace_restored(settings.workspaces_dir, job_id, obj_store, store)
            state = load_job_state(settings.workspaces_dir, job_id)
            project_dir: Path = state["project_dir"]
            files = _load_project_text_files(project_dir)
            is_llmops = rec.get("pipeline_mode") == "llmops"
            req_files: tuple[str, ...] | None = None
            if is_llmops:
                from src.agent.llmops_graph import LLMOPS_REQUIRED_PY
                req_files = LLMOPS_REQUIRED_PY
            result = debug_project_files(
                failure_output=fail_log,
                files=files,
                llm_client=llm_client,
                required_files=req_files,
            )
            if is_llmops:
                from src.agent.debugger import infer_fallback_ir
                v = judge_generated_llmops_project(infer_fallback_ir(result.updated_files), result.updated_files)
                result.judge_approved = v.approved
                result.judge_score = v.score
                result.judge_feedback = v.feedback
                result.judge_checks = v.checks
            if result.patched_paths and not result.validation_errors:
                patch_map = {p: result.updated_files[p] for p in result.patched_paths}
                fix_branch = f"mlops/deploy-fix-{job_id}-a{attempt_num}"
                head_sha, pr_number, pr_url = open_fix_branch_pr(
                    github_token=token,
                    github_repo=target_repo,
                    base_branch=base_branch,
                    branch_name=fix_branch,
                    files=patch_map,
                    commit_message=f"fix(deploy): auto-debug {result.diagnosis.error_type} (attempt {attempt_num})",
                    pr_title=f"fix(deploy): auto-fix {result.diagnosis.error_type} for job {job_id}",
                )
                for rel_path, content in patch_map.items():
                    target = project_dir / rel_path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(content, encoding="utf-8")
                updated_diff = diff.model_copy(
                    update={
                        "validation_passed": True,
                        "judge_approved": result.judge_approved,
                        "judge_score": result.judge_score,
                        "judge_feedback": result.judge_feedback,
                        "judge_checks": result.judge_checks,
                        "warnings": list(diff.warnings) + result.rejected_warnings,
                    }
                )
                msg = (
                    f"Opened fix PR #{pr_number} ({', '.join(result.patched_paths)}) on {target_repo}; "
                    "auto-merging and re-deploying once CI passes."
                )
                _record_deploy_debug_history(
                    store, obj_store, job_id, updated_diff, attempt_num, job_name,
                    result.diagnosis.error_type, result.diagnosis.summary, result.patched_paths,
                    status="awaiting_ci", ci_status="pending", current_stage="ci_cd",
                    pr_url=pr_url, pr_number=pr_number, branch_name=fix_branch,
                    head_sha=head_sha, ci_gate_active=True, project_dir=project_dir,
                    log_line=f"deploy_debug: attempt {attempt_num}/{settings.max_debug_retries} — {msg}",
                )
                _get_executor(settings.max_worker_threads).submit(
                    _poll_ci_until_done,
                    job_id, token, target_repo, fix_branch, head_sha,
                    store, obj_store, llm_client, settings,
                    False, True, base_branch, pr_number,
                )
                return CIDebugResponse(
                    job_id=job_id, status="awaiting_ci", debug_attempt=attempt_num,
                    max_debug_retries=settings.max_debug_retries, error_type=result.diagnosis.error_type,
                    patched_files=result.patched_paths, head_sha=head_sha, message=msg,
                )
        except Exception as exc:
            log_json_event("deploy_debug_llm_fallback", job_id=job_id, error=type(exc).__name__)

    # 5) Fallback: re-run failed deploy workflow jobs directly on base_branch.
    try:
        run_id, run_url, run_sha = rerun_failed_workflow_jobs(token, target_repo, branch_name=base_branch, event="push")
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=502, detail=f"GitHub rerun returned HTTP {exc.response.status_code}.") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"GitHub rerun failed: {type(exc).__name__}") from exc
    msg = (
        f"Re-ran failed deploy workflow jobs on {target_repo}" + (f" (run #{run_id})." if run_id else ".")
        if run_id
        else f"No failed workflow run found to retry on {target_repo}/{base_branch}."
    )
    new_status = "deploying" if run_id else "deploy_failed"
    _record_deploy_debug_history(
        store, obj_store, job_id, diff, attempt_num, job_name,
        "DeployRerun", msg, [],
        status=new_status, ci_status="deploying" if run_id else "failed",
        current_stage="deploy" if run_id else "deploy_failed",
        head_sha=run_sha, ci_run_url=run_url,
        log_line=f"deploy_debug: attempt {attempt_num}/{settings.max_debug_retries} — {msg}",
    )
    if run_id:
        _get_executor(settings.max_worker_threads).submit(
            _poll_main_deploy_until_done, job_id, token, target_repo, base_branch, run_sha, store, obj_store,
        )
    return CIDebugResponse(
        job_id=job_id, status=new_status, debug_attempt=attempt_num,
        max_debug_retries=settings.max_debug_retries, error_type="DeployRerun", message=msg,
    )


@app.post("/api/v1/pipeline/jobs/{job_id}/complete", response_model=DeployResponse)
def complete_ci_gated_job(
    job_id: str,
    payload: CompleteJobRequest,
    principal: TenantPrincipal = Depends(get_current_principal),
    settings: Settings = Depends(get_settings),
    store: JobStore = Depends(get_job_store),
    obj_store: ObjectStore = Depends(get_object_store),
) -> DeployResponse:
    _require_scope(principal, "jobs:run")
    if not payload.confirm:
        raise HTTPException(status_code=400, detail="Completion requires confirm=true.")
    try:
        validate_job_id(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    rec = store.get_job(job_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    _assert_job_access(rec, principal)
    if rec.get("ci_gate_active") and rec.get("ci_status") != "passed":
        raise HTTPException(
            status_code=409,
            detail=f"Cannot complete job until GitHub CI/CD passes (current status: {rec.get('ci_status')}).",
        )

    msg = "Job finalized after CI/CD verification."
    final_status = "completed"
    final_stage = "done"
    merge_sha: str | None = None
    if payload.merge_pr:
        token, repo, base_branch, _, _ = _resolve_github_config(principal, settings, store=store)
        target_repo = rec.get("target_repo") or repo
        pr_number = rec.get("pr_number")
        if not _has_secret(token) or not target_repo or not pr_number:
            raise HTTPException(
                status_code=400,
                detail="Active GitHub connection and open PR number are required to merge.",
            )
        assert token is not None
        try:
            merge_data = merge_pull_request(
                github_token=token,
                github_repo=target_repo,
                pr_number=int(pr_number),
                commit_title=f"chore(mlops): merge verified service for job {job_id}",
            )
            merge_sha = str(merge_data.get("sha") or "") or None
            msg = f"Squash-merged PR #{pr_number} on {target_repo} after CI/CD passed."
            final_status = "deploying"
            final_stage = "deploy"
            _get_executor(settings.max_worker_threads).submit(
                _poll_main_deploy_until_done,
                job_id,
                token,
                target_repo,
                base_branch,
                merge_sha,
                store,
                obj_store,
            )
        except httpx.HTTPStatusError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"GitHub PR merge returned HTTP {exc.response.status_code}.",
            ) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"GitHub PR merge failed: {type(exc).__name__}",
            ) from exc

    store.update_ci_state(
        job_id=job_id,
        status=final_status,
        current_stage=final_stage,
        ci_status="deploying" if final_status == "deploying" else (rec.get("ci_status") or "passed"),
        head_sha=merge_sha,
        ci_gate_active=False,
        append_log=f"complete: {msg}",
    )
    _schedule_snapshot_sqlite(store, obj_store)
    return DeployResponse(
        job_id=job_id,
        status=final_status,
        branch_name=rec.get("branch_name"),
        pr_url=rec.get("pr_url"),
        pr_number=rec.get("pr_number"),
        head_sha=rec.get("head_sha"),
        ci_status="deploying" if final_status == "deploying" else (rec.get("ci_status") or "passed"),
        message=msg,
    )


@app.post("/api/v1/pipeline/verify")
async def verify_refactor_endpoint(
    notebook: UploadFile = File(...),
    refactored: UploadFile = File(...),
    dataset: UploadFile = File(...),
    config: UploadFile | None = File(default=None),
    principal: TenantPrincipal = Depends(get_current_principal),
    settings: Settings = Depends(get_settings),
) -> dict[str, object]:
    """Compare an original .ipynb against a refactored .zip strictly inside the isolated verifier container."""
    _require_scope(principal, "jobs:run")
    from src.verifier.config_suggester import suggest_verifier_config
    from src.verifier.runner import load_verifier_config, verify_refactor

    verify_id = uuid.uuid4().hex[:12]
    v_dir = settings.workspaces_dir / "verifier" / verify_id
    v_dir.mkdir(parents=True, exist_ok=True)

    nb_name = notebook.filename or "original.ipynb"
    ref_name = refactored.filename or "refactored.zip"
    ds_name = Path(dataset.filename or "dataset.csv").name
    if not nb_name.lower().endswith(".ipynb"):
        raise HTTPException(status_code=400, detail="notebook must be an .ipynb file.")
    if not ref_name.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="refactored must be a .zip archive.")

    max_bytes = 25 * 1024 * 1024
    nb_bytes = await notebook.read()
    ref_bytes = await refactored.read()
    ds_bytes = await dataset.read()
    if len(nb_bytes) > max_bytes or len(ref_bytes) > max_bytes or len(ds_bytes) > max_bytes:
        raise HTTPException(status_code=413, detail="Uploaded verifier artifacts must each be <= 25 MB.")

    nb_path = v_dir / "original.ipynb"
    ref_path = v_dir / "refactored.zip"
    ds_path = v_dir / ds_name
    nb_path.write_bytes(nb_bytes)
    ref_path.write_bytes(ref_bytes)
    ds_path.write_bytes(ds_bytes)

    if config is not None and (config.filename or ""):
        cfg_ext = ".yaml" if (config.filename or "").lower().endswith((".yaml", ".yml")) else ".json"
        cfg_path = v_dir / f"config{cfg_ext}"
        cfg_path.write_bytes(await config.read())
        try:
            cfg = load_verifier_config(cfg_path)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid verifier config: {exc}") from exc
    else:
        cfg = suggest_verifier_config(nb_path)
    cfg = cfg.model_copy(update={"dataset_filename": ds_name})

    report = verify_refactor(
        notebook_path=nb_path,
        refactored_path=ref_path,
        dataset_path=ds_path,
        config=cfg,
        out_dir=v_dir,
    )
    return {
        "verify_id": verify_id,
        "report": report.model_dump(),
        "json_url": f"/api/v1/pipeline/verify/{verify_id}/report?format=json",
        "html_url": f"/api/v1/pipeline/verify/{verify_id}/report?format=html",
    }


@app.get("/api/v1/pipeline/verify/{verify_id}/report")
def get_verifier_report(
    verify_id: str,
    format: str = "html",
    settings: Settings = Depends(get_settings),
):
    """Serve stored JSON or HTML Refactor Verifier report (path-traversal safe)."""
    try:
        validate_job_id(verify_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    base = (settings.workspaces_dir / "verifier" / verify_id).resolve()
    if format == "json":
        target = base / "verifier_report.json"
        media = "application/json"
    else:
        target = base / "verifier_report.html"
        media = "text/html"
    if not target.exists():
        # Also support job-embedded verifier reports created by the LangGraph verify hook
        alt_base = (settings.workspaces_dir / verify_id / "verifier").resolve()
        target = alt_base / ("verifier_report.json" if format == "json" else "verifier_report.html")
        if not target.exists():
            raise HTTPException(status_code=404, detail="Verifier report not found.")
    text = target.read_text(encoding="utf-8")
    if format == "json":
        return Response(content=text, media_type=media)
    return HTMLResponse(content=text)
