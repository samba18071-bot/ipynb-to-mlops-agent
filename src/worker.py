import signal
import sys
from pathlib import Path
from typing import Any

from src.agent.graph import build_pipeline_graph
from src.agent.llm_client import LLMClient, get_llm_client
from src.agent.llmops_graph import build_llmops_graph
from src.config import get_settings
from src.observability import log_json_event
from src.packaging.job_store import JobStore
from src.packaging.object_store import ObjectStore, build_object_store
from src.packaging.workspace import create_workspace_zip
from src.queue import RedisJobQueue

_running = True


def _handle_stop(signum: int, _frame: Any) -> None:
    global _running
    _running = False
    log_json_event("worker_stopping", signal=signum)


def process_queued_job(
    payload: dict[str, Any],
    store: JobStore,
    obj_store: ObjectStore,
    llm_client: LLMClient,
    workspaces_dir: Path,
) -> dict[str, Any]:
    """Execute one queued refactoring job fetched from Redis and persist artifacts durably."""
    job_id = str(payload["job_id"])
    notebook_name = str(payload["notebook_name"])
    input_key = str(payload["input_object_key"])
    raw_bytes = obj_store.get_bytes(input_key)
    if raw_bytes is None:
        msg = f"Queued input artifact missing: {input_key}"
        store.fail_job(job_id, msg)
        raise FileNotFoundError(msg)

    mode = str(payload.get("pipeline_mode", "mlops")).lower()
    initial_state = {
        "job_id": job_id,
        "notebook_name": notebook_name,
        "raw_bytes": raw_bytes,
        "app_name": str(payload.get("app_name", "llmops-service" if mode == "llmops" else "mlops-service")),
        "deploy_targets": list(payload.get("deploy_targets", ["azure", "ghcr"])),
        "max_repair_retries": int(payload.get("max_repair_retries", 3)),
        "max_debug_retries": int(payload.get("max_debug_retries", 2)),
        "workspaces_dir": str(workspaces_dir),
        "enable_sandbox_verify": bool(payload.get("enable_sandbox_verify", False)),
        "sandbox_image": str(payload.get("sandbox_image", "stock-price-mlops-service:verify")),
        "sandbox_timeout_seconds": int(payload.get("sandbox_timeout_seconds", 60)),
    }

    graph = (
        build_llmops_graph(llm_client=llm_client)
        if mode == "llmops"
        else build_pipeline_graph(llm_client=llm_client)
    )
    merged: dict[str, Any] = dict(initial_state)
    store.update_stage(job_id, "ingest", [f"worker: dequeued {mode.upper()} job from Redis"], status="running")

    try:
        for update in graph.stream(initial_state, stream_mode="updates"):
            for node_name, delta in update.items():
                if isinstance(delta, dict):
                    merged.update(delta)
                    store.update_stage(
                        job_id,
                        node_name,
                        list(merged.get("stage_logs", [])),
                        status="running",
                        warnings=list(merged.get("warnings", [])),
                    )
        zip_path = create_workspace_zip(workspaces_dir, job_id)
        obj_store.put_bytes(
            f"jobs/{job_id}/{job_id}.zip",
            zip_path.read_bytes(),
            content_type="application/zip",
        )
        generated_files = sorted(
            set(merged.get("files", {}).keys()) | set(merged.get("binary_files", {}).keys())
        )
        store.complete_job(
            job_id=job_id,
            status=merged["status"],
            stage_logs=list(merged.get("stage_logs", [])),
            generated_files=generated_files,
            diff_report=merged["diff_report"],
        )
        obj_store.delete(input_key)
        log_json_event("worker_job_completed", job_id=job_id, status=merged["status"])
        return merged
    except Exception as exc:
        safe_msg = f"Worker execution failed: {type(exc).__name__}"
        logs = list(merged.get("stage_logs", []))
        logs.append(f"error: {safe_msg}")
        store.fail_job(job_id, safe_msg, stage_logs=logs)
        log_json_event("worker_job_failed", job_id=job_id, error=safe_msg)
        raise


def main() -> int:
    settings = get_settings()
    if not settings.redis_url:
        print("REDIS_URL is required to run src.worker", file=sys.stderr)
        return 1

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    store = JobStore(settings.jobs_db_path, database_url=settings.database_url)
    obj_store = build_object_store(
        backend=settings.storage_backend,
        workspaces_dir=settings.workspaces_dir,
        azure_connection_string=settings.azure_storage_connection_string,
        azure_container=settings.azure_storage_container,
        s3_bucket=settings.s3_bucket,
        s3_region=settings.s3_region,
        s3_endpoint_url=settings.s3_endpoint_url,
    )
    queue = RedisJobQueue(settings.redis_url, queue_name=settings.redis_queue_name)
    llm_client = get_llm_client(settings)

    log_json_event(
        "worker_started",
        queue=settings.redis_queue_name,
        db_backend=store.backend_name,
        storage_backend=obj_store.backend_name,
    )
    while _running:
        payload = queue.dequeue(timeout_seconds=3)
        if payload is None:
            continue
        try:
            process_queued_job(payload, store, obj_store, llm_client, settings.workspaces_dir)
        except Exception:
            continue
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
