import json
import re
import time
from typing import Callable, Protocol

import httpx
from pydantic import SecretStr

from src.config import Settings

CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


def _parse_duration_seconds(raw: str) -> float | None:
    """Parse provider reset/retry durations such as '25.5s', '1m2.5s', or '2h3m'."""
    text = (raw or "").strip().lower()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    matches = re.findall(r"(\d+(?:\.\d+)?)(h|m|s)", text)
    if not matches:
        return None
    total = 0.0
    for value, unit in matches:
        total += float(value) * {"h": 3600.0, "m": 60.0, "s": 1.0}[unit]
    return total


_SECRET_MASK_RE = re.compile(r"(?:gsk_|sk-|ghp_|github_pat_)[A-Za-z0-9_-]{8,}")
_LIMIT_REQ_RE = re.compile(r"limit\s+(\d+)\s*,\s*requested\s+(\d+)", re.IGNORECASE)


def _extract_rate_limit_info(response: httpx.Response) -> tuple[str, bool]:
    """Return (sanitized_short_reason, is_terminal_quota_or_size_limit) from an HTTP 429/4xx response."""
    raw = ""
    try:
        body = response.json()
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict):
                raw = str(err.get("message") or "")
            elif err:
                raw = str(err)
    except ValueError:
        raw = response.text or ""
    msg = " ".join(raw.split())
    msg = _SECRET_MASK_RE.sub("[redacted]", msg)
    if len(msg) > 220:
        msg = msg[:217] + "..."

    lower = msg.lower()
    is_terminal = any(
        token in lower
        for token in (
            "tokens per day",
            "(tpd)",
            "requests per day",
            "(rpd)",
            "insufficient_quota",
            "billing",
            "request too large",
            "exceeds the model",
            "context length",
        )
    )
    m = _LIMIT_REQ_RE.search(msg)
    if m and int(m.group(2)) > int(m.group(1)):
        is_terminal = True
    reset_hdr = _parse_duration_seconds(
        response.headers.get("retry-after", "")
        or response.headers.get("x-ratelimit-reset-tokens", "")
    )
    if reset_hdr is not None and reset_hdr > 180.0:
        is_terminal = True
    return msg, is_terminal


def _retry_wait_seconds(headers: dict[str, str], attempt: int, status_code: int) -> float:
    """Compute a rate-limit backoff from provider headers, capped to keep requests bounded."""
    if status_code == 429:
        parsed = _parse_duration_seconds(headers.get("retry-after", ""))
        if parsed is None:
            parsed = _parse_duration_seconds(headers.get("x-ratelimit-reset-tokens", ""))
        default_wait = 15.0 * (attempt + 1)
        wait_s = default_wait if parsed is None else parsed + 1.0
        return min(max(wait_s, 2.0), 65.0)
    retry_after = _parse_duration_seconds(headers.get("retry-after", ""))
    if retry_after is not None:
        return min(max(retry_after + 1.0, 2.0), 65.0)
    return min(10.0 * (attempt + 1), 65.0)


class LLMClient(Protocol):
    """Protocol for structured JSON generation from an LLM."""

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, str]:
        """Return a mapping of relative file paths to generated file contents."""
        ...


CODE_FENCE_LINE_RE = re.compile(r"^\s*```(?:[a-zA-Z0-9_+-]*)?\s*$", re.MULTILINE)


def _strip_code_fences(value: str) -> str:
    """Remove markdown code fences that some LLMs wrap individual file contents in."""
    if "```" not in value:
        return value
    text = value.strip()
    m = re.match(r"^\s*```(?:[a-zA-Z0-9_+-]*)?\s*\n(.*?)\n\s*```\s*$", text, re.DOTALL)
    if m:
        return m.group(1)
    lines = text.splitlines()
    if lines and CODE_FENCE_LINE_RE.match(lines[0]):
        lines = lines[1:]
    if lines and CODE_FENCE_LINE_RE.match(lines[-1]):
        lines = lines[:-1]
    return "\n".join(lines)


def _parse_json_object(raw_content: str) -> dict[str, str]:
    text = raw_content.strip()
    fence_match = CODE_FENCE_RE.match(text)
    if fence_match:
        text = fence_match.group(1).strip()

    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("LLM response JSON must be an object mapping paths to code.")
    result: dict[str, str] = {}
    for k, v in parsed.items():
        val = str(v)
        # Strip markdown fences from string values (file contents).
        if isinstance(v, str):
            val = _strip_code_fences(val)
        result[str(k)] = val
    return result


class OpenAICompatibleLLMClient:
    """OpenAI-compatible chat completions client returning structured JSON."""

    def __init__(
        self,
        api_key: SecretStr | str | None,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        max_tokens: int = 8192,
        timeout: float = 120.0,
        metrics_callback: Callable[..., None] | None = None,
        status_callback: Callable[[str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        ollama_fallback_enabled: bool = False,
        ollama_base_url: str = "http://localhost:11434/v1",
        ollama_model: str = "qwen2.5:3b",
        ollama_timeout: float = 180.0,
    ) -> None:
        raw_key = (
            api_key.get_secret_value()
            if isinstance(api_key, SecretStr)
            else api_key
        )
        self._api_key = raw_key.strip() if raw_key and raw_key.strip() else None
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._max_tokens = max_tokens
        self._timeout = timeout
        self._metrics_callback = metrics_callback
        self._status_callback = status_callback
        self._cancel_check = cancel_check
        self._ollama_fallback_enabled = ollama_fallback_enabled
        self._ollama_base_url = ollama_base_url.rstrip("/")
        self._ollama_model = ollama_model
        self._ollama_timeout = ollama_timeout

    def with_status_callback(
        self,
        callback: Callable[[str], None],
        cancel_check: Callable[[], bool] | None = None,
    ) -> "OpenAICompatibleLLMClient":
        """Return a per-job clone carrying progress/retry and cancellation callbacks."""
        return OpenAICompatibleLLMClient(
            api_key=self._api_key,
            model=self._model,
            base_url=self._base_url,
            max_tokens=self._max_tokens,
            timeout=self._timeout,
            metrics_callback=self._metrics_callback,
            status_callback=callback,
            cancel_check=cancel_check,
            ollama_fallback_enabled=self._ollama_fallback_enabled,
            ollama_base_url=self._ollama_base_url,
            ollama_model=self._ollama_model,
            ollama_timeout=self._ollama_timeout,
        )

    def _is_cancelled(self) -> bool:
        if self._cancel_check is None:
            return False
        try:
            return bool(self._cancel_check())
        except Exception:
            return False

    def _sleep_cancelable(self, wait_s: float) -> bool:
        """Sleep up to wait_s seconds; return True if cancelled early."""
        if self._cancel_check is None:
            time.sleep(wait_s)
            return False
        remaining = wait_s
        while remaining > 0:
            if self._is_cancelled():
                return True
            step = min(1.0, remaining)
            time.sleep(step)
            remaining -= step
        return self._is_cancelled()

    def _emit_status(self, message: str) -> None:
        if self._status_callback is None:
            return
        try:
            self._status_callback(message)
        except Exception:
            return

    @property
    def _is_local_ollama(self) -> bool:
        return "localhost:11434" in self._base_url or "127.0.0.1:11434" in self._base_url

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key) or self._is_local_ollama or self._ollama_fallback_enabled

    def _ollama_reachable(self) -> bool:
        tags_url = re.sub(r"/v1/?$", "", self._ollama_base_url) + "/api/tags"
        try:
            with httpx.Client(timeout=2.5) as client:
                r = client.get(tags_url)
                return r.status_code == 200
        except httpx.HTTPError:
            return False

    def _call_chat_completions(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float,
        system_prompt: str,
        user_prompt: str,
        allow_retries: bool = True,
    ) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "response_format": {"type": "json_object"},
            "temperature": 0.1,
            "max_tokens": self._max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        max_attempts = 4 if allow_retries else 2
        with httpx.Client(timeout=timeout) as client:
            response: httpx.Response | None = None
            for attempt in range(max_attempts):
                if self._is_cancelled():
                    raise RuntimeError("Job was cancelled or deleted.")
                try:
                    response = client.post(
                        f"{base_url}/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                except (httpx.ReadTimeout, httpx.ConnectTimeout) as exc:
                    if attempt < 1:
                        self._emit_status(
                            f"llm: {model} timed out ({type(exc).__name__}), retrying in 3s "
                            f"(attempt {attempt + 2}/{max_attempts})"
                        )
                        if self._sleep_cancelable(3.0):
                            raise RuntimeError("Job was cancelled or deleted.") from exc
                        continue
                    raise
                if response.status_code in {429, 500, 502, 503, 504} and attempt < max_attempts - 1:
                    detail = ""
                    is_terminal = False
                    if response.status_code == 429:
                        detail, is_terminal = _extract_rate_limit_info(response)
                    if is_terminal:
                        response.raise_for_status()
                    wait_s = _retry_wait_seconds(dict(response.headers), attempt, response.status_code)
                    suffix = f" ({detail})" if detail else ""
                    self._emit_status(
                        f"llm: {model} returned HTTP {response.status_code}{suffix}, retrying in {wait_s:.0f}s "
                        f"(attempt {attempt + 2}/{max_attempts})"
                    )
                    if self._sleep_cancelable(wait_s):
                        raise RuntimeError("Job was cancelled or deleted.")
                    continue
                response.raise_for_status()
                break
            assert response is not None
            data = response.json()

        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("LLM response did not contain choices[0].message.content.") from exc
        parsed = _parse_json_object(content)
        if self._metrics_callback is not None:
            usage = data.get("usage") or {}
            p_tok = int(usage.get("prompt_tokens") or max(1, (len(system_prompt) + len(user_prompt)) // 4))
            c_tok = int(usage.get("completion_tokens") or max(1, len(content) // 4))
            self._metrics_callback(
                model=model,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                latency_ms=0.0,
                ok=True,
            )
        return parsed

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, str]:
        if not self._api_key and not self._is_local_ollama:
            if self._ollama_fallback_enabled and self._ollama_reachable():
                return self._call_chat_completions(
                    base_url=self._ollama_base_url,
                    api_key="ollama-local",
                    model=self._ollama_model,
                    timeout=self._ollama_timeout,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    allow_retries=False,
                )
            raise RuntimeError(
                "LLM_API_KEY is not configured and local Ollama fallback is unavailable. "
                "Set LLM_API_KEY or start Ollama on localhost:11434."
            )

        start_t = time.perf_counter()
        try:
            return self._call_chat_completions(
                base_url=self._base_url,
                api_key=self._api_key or "ollama-local",
                model=self._model,
                timeout=self._timeout,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                allow_retries=not self._is_local_ollama,
            )
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code
            can_fallback = (
                self._ollama_fallback_enabled
                and not self._is_local_ollama
                and status_code in {429, 500, 502, 503, 504}
                and self._ollama_reachable()
            )
            if can_fallback:
                return self._call_chat_completions(
                    base_url=self._ollama_base_url,
                    api_key="ollama-local",
                    model=self._ollama_model,
                    timeout=self._ollama_timeout,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    allow_retries=False,
                )
            if self._metrics_callback is not None:
                self._metrics_callback(
                    model=self._model,
                    prompt_tokens=max(1, (len(system_prompt) + len(user_prompt)) // 4),
                    completion_tokens=0,
                    latency_ms=(time.perf_counter() - start_t) * 1000,
                    ok=False,
                )
            hint = ""
            if status_code == 401:
                hint = " Check LLM_API_KEY."
            elif status_code == 413:
                hint = " Prompt exceeded model payload limit."
            elif status_code == 429:
                reason, is_terminal = _extract_rate_limit_info(exc.response)
                if reason:
                    advice = (
                        " Switch to a higher-tier key/model or smaller notebook."
                        if is_terminal
                        else " Retry shortly or switch model/key."
                    )
                    hint = f" Rate limit: {reason}.{advice}"
                else:
                    hint = " Rate limit exceeded; retry shortly or start local Ollama."
            raise RuntimeError(f"LLM provider returned HTTP {status_code}.{hint}") from exc
        except httpx.HTTPError as exc:
            can_fallback = (
                self._ollama_fallback_enabled
                and not self._is_local_ollama
                and self._ollama_reachable()
            )
            if can_fallback:
                return self._call_chat_completions(
                    base_url=self._ollama_base_url,
                    api_key="ollama-local",
                    model=self._ollama_model,
                    timeout=self._ollama_timeout,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    allow_retries=False,
                )
            if self._metrics_callback is not None:
                self._metrics_callback(
                    model=self._model,
                    prompt_tokens=max(1, (len(system_prompt) + len(user_prompt)) // 4),
                    completion_tokens=0,
                    latency_ms=(time.perf_counter() - start_t) * 1000,
                    ok=False,
                )
            raise RuntimeError(f"LLM provider request failed: {type(exc).__name__}") from exc


def get_llm_client(settings: Settings) -> LLMClient:
    """Instantiate the configured LLM client with optional local Ollama fallback."""
    provider = settings.llm_provider.lower()
    if provider in {"openai", "openai-compatible", "azure-openai", "ollama"}:
        return OpenAICompatibleLLMClient(
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            base_url=settings.llm_base_url,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout_seconds,
            ollama_fallback_enabled=settings.ollama_fallback_enabled,
            ollama_base_url=settings.ollama_base_url,
            ollama_model=settings.ollama_model,
            ollama_timeout=settings.ollama_timeout_seconds,
        )
    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.llm_provider}")
