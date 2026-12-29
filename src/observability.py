import json
import logging
import sys
import threading
import time
import uuid
from collections import Counter, deque
from typing import Callable

from fastapi import Request, Response

logger = logging.getLogger("mlops_control_plane")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

MODEL_RATES_PER_1K = {
    "gpt-4o-mini": (0.00015, 0.0006),
    "gpt-4o": (0.0025, 0.01),
    "openai/gpt-oss-120b": (0.00015, 0.0006),
    "default": (0.0002, 0.0008),
}


def estimate_llm_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_rate, out_rate = MODEL_RATES_PER_1K.get(model, MODEL_RATES_PER_1K["default"])
    return round((prompt_tokens / 1000.0) * in_rate + (completion_tokens / 1000.0) * out_rate, 6)


class MetricsRegistry:
    """Lightweight Prometheus & JSON monitoring registry for both MLOps and LLMOps."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: Counter[tuple[str, str, int]] = Counter()
        self._uploads: Counter[str] = Counter()
        self._jobs: Counter[str] = Counter()
        self._latency_sum: float = 0.0
        self._latency_count: int = 0

        # Per-mode pipeline tracking ("mlops" | "llmops")
        self._mode_runs: Counter[tuple[str, str]] = Counter()
        self._mode_judge_sum: dict[str, float] = {"mlops": 0.0, "llmops": 0.0}
        self._mode_judge_count: dict[str, int] = {"mlops": 0, "llmops": 0}
        self._mode_duration_sum: dict[str, float] = {"mlops": 0.0, "llmops": 0.0}

        # LLMOps token/latency/cost tracking
        self._llm_calls: int = 0
        self._llm_errors: int = 0
        self._llm_prompt_tokens: int = 0
        self._llm_completion_tokens: int = 0
        self._llm_latency_ms_sum: float = 0.0
        self._llm_cost_usd: float = 0.0
        self._llm_traces: deque[dict[str, object]] = deque(maxlen=40)

    def record_request(self, method: str, path: str, status: int, duration_s: float) -> None:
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

    def record_pipeline_run(
        self,
        mode: str,
        status: str,
        judge_score: float | None = None,
        duration_s: float = 0.0,
    ) -> None:
        m = mode if mode in {"mlops", "llmops"} else "mlops"
        with self._lock:
            self._mode_runs[(m, status)] += 1
            self._mode_duration_sum[m] += max(0.0, duration_s)
            if judge_score is not None:
                self._mode_judge_sum[m] += float(judge_score)
                self._mode_judge_count[m] += 1

    def record_llm_call(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
        ok: bool = True,
        provider: str = "openai-compatible",
    ) -> None:
        cost = estimate_llm_cost_usd(model, prompt_tokens, completion_tokens)
        trace: dict[str, object] = {
            "timestamp": round(time.time(), 2),
            "provider": provider,
            "model": model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "latency_ms": round(latency_ms, 2),
            "cost_usd": cost,
            "status": "ok" if ok else "error",
        }
        with self._lock:
            self._llm_calls += 1
            if not ok:
                self._llm_errors += 1
            self._llm_prompt_tokens += prompt_tokens
            self._llm_completion_tokens += completion_tokens
            self._llm_latency_ms_sum += latency_ms
            self._llm_cost_usd += cost
            self._llm_traces.appendleft(trace)

    def get_monitoring_summary(self) -> dict[str, object]:
        with self._lock:
            def _mode_stats(mode: str) -> dict[str, object]:
                total = sum(v for (m, _), v in self._mode_runs.items() if m == mode)
                failed = sum(v for (m, st), v in self._mode_runs.items() if m == mode and "failed" in st)
                ok_count = total - failed
                j_cnt = self._mode_judge_count[mode]
                return {
                    "runs_total": total,
                    "runs_succeeded": ok_count,
                    "runs_failed": failed,
                    "error_rate": round(failed / total, 4) if total else 0.0,
                    "avg_judge_score": round(self._mode_judge_sum[mode] / j_cnt, 3) if j_cnt else None,
                    "avg_duration_s": round(self._mode_duration_sum[mode] / total, 2) if total else 0.0,
                }

            avg_llm_ms = round(self._llm_latency_ms_sum / self._llm_calls, 2) if self._llm_calls else 0.0
            llm_err_rate = round(self._llm_errors / self._llm_calls, 4) if self._llm_calls else 0.0
            return {
                "mlops": _mode_stats("mlops"),
                "llmops": _mode_stats("llmops"),
                "http": {
                    "requests_total": sum(self._requests.values()),
                    "avg_latency_ms": round((self._latency_sum / self._latency_count) * 1000, 2) if self._latency_count else 0.0,
                },
                "uploads": dict(self._uploads),
                "llm_telemetry": {
                    "calls_total": self._llm_calls,
                    "errors_total": self._llm_errors,
                    "error_rate": llm_err_rate,
                    "prompt_tokens": self._llm_prompt_tokens,
                    "completion_tokens": self._llm_completion_tokens,
                    "total_tokens": self._llm_prompt_tokens + self._llm_completion_tokens,
                    "avg_latency_ms": avg_llm_ms,
                    "estimated_cost_usd": round(self._llm_cost_usd, 6),
                },
                "recent_llm_traces": list(self._llm_traces)[:20],
            }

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
            for job_status, count in sorted(self._jobs.items()):
                lines.append(f'mlops_job_transitions_total{{status="{job_status}"}} {count}')
            lines.extend(
                [
                    "# HELP mlops_pipeline_runs_total Total pipeline runs partitioned by mode and status.",
                    "# TYPE mlops_pipeline_runs_total counter",
                ]
            )
            for (mode, run_status), count in sorted(self._mode_runs.items()):
                lines.append(f'mlops_pipeline_runs_total{{mode="{mode}",status="{run_status}"}} {count}')
            lines.extend(
                [
                    "# HELP mlops_llm_requests_total Total LLM API calls from control plane.",
                    "# TYPE mlops_llm_requests_total counter",
                    f"mlops_llm_requests_total {self._llm_calls}",
                    "# HELP mlops_llm_errors_total Total failed LLM API calls.",
                    "# TYPE mlops_llm_errors_total counter",
                    f"mlops_llm_errors_total {self._llm_errors}",
                    "# HELP mlops_llm_tokens_total Total LLM tokens processed.",
                    "# TYPE mlops_llm_tokens_total counter",
                    f'mlops_llm_tokens_total{{type="prompt"}} {self._llm_prompt_tokens}',
                    f'mlops_llm_tokens_total{{type="completion"}} {self._llm_completion_tokens}',
                    "# HELP mlops_llm_estimated_cost_usd_total Estimated USD LLM spend.",
                    "# TYPE mlops_llm_estimated_cost_usd_total counter",
                    f"mlops_llm_estimated_cost_usd_total {self._llm_cost_usd:.6f}",
                    "# HELP mlops_llm_latency_ms_sum Sum of LLM call latencies in ms.",
                    "# TYPE mlops_llm_latency_ms_sum counter",
                    f"mlops_llm_latency_ms_sum {self._llm_latency_ms_sum:.2f}",
                ]
            )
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
        if request.url.path not in {"/health", "/ready", "/metrics", "/api/v1/monitoring/summary"}:
            log_json_event(
                "http_request",
                request_id=req_id,
                method=request.method,
                path=request.url.path,
                status=status_code,
                duration_ms=round(duration_s * 1000, 2),
            )
