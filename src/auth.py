import hashlib
import secrets
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

from pydantic import SecretStr

from src.packaging.job_store import JobStore

SESSION_COOKIE_NAME = "mlops_session"


@dataclass
class TenantPrincipal:
    tenant_id: str
    display_name: str
    is_admin: bool = False


def hash_api_key(raw_key: str) -> str:
    """Hash API keys with SHA-256 before storing or comparing."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_api_key() -> str:
    """Generate a high-entropy scoped tenant API key."""
    return f"mlops_{secrets.token_urlsafe(30)}"


def verify_constant_time(raw_key: str, stored_hash: str) -> bool:
    return secrets.compare_digest(hash_api_key(raw_key), stored_hash)


def authenticate_api_key(
    raw_key: str | None,
    store: JobStore,
    admin_api_key: SecretStr | None = None,
) -> TenantPrincipal | None:
    """Resolve a raw API key into a TenantPrincipal, or None if invalid."""
    if not raw_key or not raw_key.strip():
        return None
    candidate = raw_key.strip()

    if admin_api_key is not None:
        admin_val = admin_api_key.get_secret_value().strip()
        if admin_val and secrets.compare_digest(
            hash_api_key(candidate), hash_api_key(admin_val)
        ):
            return TenantPrincipal(tenant_id="admin", display_name="Admin", is_admin=True)

    rec = store.lookup_api_key(hash_api_key(candidate))
    if rec is None:
        return None
    return TenantPrincipal(
        tenant_id=str(rec["tenant_id"]),
        display_name=str(rec["display_name"]),
        is_admin=bool(rec.get("is_admin", False)),
    )


class TenantSecretsVault:
    """Thread-safe, memory-only per-tenant vault for BYOK LLM and GitHub credentials."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._llm: dict[str, dict[str, Any]] = {}
        self._github: dict[str, dict[str, Any]] = {}

    def set_llm(
        self,
        tenant_id: str,
        api_key: SecretStr,
        base_url: str,
        model: str,
        provider: str = "openai-compatible",
    ) -> None:
        with self._lock:
            self._llm[tenant_id] = {
                "api_key": api_key,
                "base_url": base_url.rstrip("/"),
                "model": model,
                "provider": provider,
            }

    def get_llm(self, tenant_id: str) -> dict[str, Any] | None:
        with self._lock:
            entry = self._llm.get(tenant_id)
            return dict(entry) if entry else None

    def clear_llm(self, tenant_id: str) -> None:
        with self._lock:
            self._llm.pop(tenant_id, None)

    def set_github(
        self,
        tenant_id: str,
        token: SecretStr,
        repo: str,
        base_branch: str,
        login: str,
    ) -> None:
        with self._lock:
            self._github[tenant_id] = {
                "token": token,
                "repo": repo,
                "base_branch": base_branch,
                "login": login,
            }

    def get_github(self, tenant_id: str) -> dict[str, Any] | None:
        with self._lock:
            entry = self._github.get(tenant_id)
            return dict(entry) if entry else None

    def clear_github(self, tenant_id: str) -> None:
        with self._lock:
            self._github.pop(tenant_id, None)

    def reset(self) -> None:
        with self._lock:
            self._llm.clear()
            self._github.clear()


class SlidingWindowRateLimiter:
    """In-memory per-tenant sliding-window rate limiter returning Retry-After seconds."""

    def __init__(self, window_seconds: float = 60.0) -> None:
        self._window = window_seconds
        self._lock = threading.Lock()
        self._events: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str, limit: int) -> tuple[bool, int]:
        if limit <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - self._window
        with self._lock:
            bucket = self._events[key]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= limit:
                retry_after = max(1, int(self._window - (now - bucket[0])) + 1)
                return False, retry_after
            bucket.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._events.clear()
