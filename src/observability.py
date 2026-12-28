import json
import logging
import sys
import threading
import time
import uuid
from collections import Counter
from typing import Callable

from fastapi import Request, Response

logger = logging.getLogger("mlops_control_plane")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


class MetricsRegistry:
    """Lightweight, dependency-free Prometheus metrics registry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: Counter[tuple[str, str, int]] = Counter()
        self._uploads: Counter[str] = Counter()
        self._jobs: Counter[str] = Counter()
        self._latency_sum: float = 0.0
        self._latency_count: int = 0

    def record_request(self, method: str, path: str, status: int, duration_s: float) -> None:
        # Collapse dynamic IDs to keep metric cardinality bounded
        normalized = path
        if "/jobs/" in normalized:
            prefix, rest = normalized.split("/jobs/", 1)
            parts = rest.split("/", 1)
            suffix = f"/{parts[1]}" if len(parts) > 1 else ""
            if suffix.startswith("/files/"):
                suffix = "/files/{path}"
            normalized = f"{prefix}/jobs/{{job_id}}{suffix}"
        with self._lock:
            self._requests[(method, normalized, status)] += 1
            self._latency_sum += duration_s
            self._latency_count += 1

    def record_upload(self, input_type: str) -> None:
        with self._lock:
            self._uploads[input_type] += 1

    def record_job_status(self, status: str) -> None:
        with self._lock:
            self._jobs[status] += 1

    def render_prometheus(self) -> str:
        lines = [
            "# HELP mlops_http_requests_total Total HTTP requests handled.",
            "# TYPE mlops_http_requests_total counter",
        ]
        with self._lock:
            for (method, path, status), count in sorted(self._requests.items()):
                lines.append(
                    f'mlops_http_requests_total{{method="{method}",path="{path}",status="{status}"}} {count}'
                )
            lines.extend(
                [
                    "# HELP mlops_http_request_duration_seconds_sum Sum of request durations.",
                    "# TYPE mlops_http_request_duration_seconds_sum counter",
                    f"mlops_http_request_duration_seconds_sum {self._latency_sum:.6f}",
                    "# HELP mlops_http_request_duration_seconds_count Count of timed requests.",
                    "# TYPE mlops_http_request_duration_seconds_count counter",
                    f"mlops_http_request_duration_seconds_count {self._latency_count}",
                    "# HELP mlops_uploads_total Total uploads by input artifact type.",
                    "# TYPE mlops_uploads_total counter",
                ]
            )
            for input_type, count in sorted(self._uploads.items()):
                lines.append(f'mlops_uploads_total{{input_type="{input_type}"}} {count}')
            lines.extend(
                [
                    "# HELP mlops_job_transitions_total Total job status transitions.",
                    "# TYPE mlops_job_transitions_total counter",
                ]
            )
            for status, count in sorted(self._jobs.items()):
                lines.append(f'mlops_job_transitions_total{{status="{status}"}} {count}')
        return "\n".join(lines) + "\n"


def log_json_event(event: str, **fields: object) -> None:
    payload = {"event": event, **fields}
    logger.info(json.dumps(payload, default=str))


async def request_observability_middleware(
    request: Request,
    call_next: Callable,
    metrics: MetricsRegistry,
) -> Response:
    req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
    start = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = req_id
        return response
    finally:
        duration_s = time.perf_counter() - start
        metrics.record_request(request.method, request.url.path, status_code, duration_s)
        if request.url.path not in {"/health", "/ready", "/metrics"}:
            log_json_event(
                "http_request",
                request_id=req_id,
                method=request.method,
                path=request.url.path,
                status=status_code,
                duration_ms=round(duration_s * 1000, 2),
            )
