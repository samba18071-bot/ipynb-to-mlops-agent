import base64
import hashlib
import json
import secrets
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

from cryptography.fernet import Fernet, InvalidToken
from pydantic import SecretStr

from src.packaging.job_store import JobStore

SESSION_COOKIE_NAME = "mlops_session"


ROLE_SCOPES: dict[str, set[str]] = {
    "owner": {"*"},
    "admin": {"*"},
    "developer": {"jobs:read", "jobs:run", "monitoring:read"},
    "viewer": {"jobs:read", "monitoring:read"},
}


@dataclass
class TenantPrincipal:
    tenant_id: str
    display_name: str
    is_admin: bool = False
    role: str = "owner"
    scopes: list[str] | None = None

    def has_scope(self, required: str) -> bool:
        if self.is_admin or self.role in {"owner", "admin"}:
            return True
        active = set(self.scopes) if self.scopes is not None else ROLE_SCOPES.get(self.role, set())
        return "*" in active or required in active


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
            return TenantPrincipal(tenant_id="admin", display_name="Admin", is_admin=True, role="owner", scopes=["*"])

    rec = store.lookup_api_key(hash_api_key(candidate))
    if rec is None:
        return None
    role = str(rec.get("role") or "owner")
    raw_scopes = rec.get("scopes_json")
    scopes = json.loads(raw_scopes) if isinstance(raw_scopes, str) and raw_scopes else list(ROLE_SCOPES.get(role, {"*"}))
    return TenantPrincipal(
        tenant_id=str(rec["tenant_id"]),
        display_name=str(rec["display_name"]),
        is_admin=bool(rec.get("is_admin", False)),
        role=role,
        scopes=scopes,
    )


def _build_fernet(enc_key: SecretStr | None) -> Fernet | None:
    if enc_key is None:
        return None
    raw = enc_key.get_secret_value().strip()
    if not raw:
        return None
    try:
        decoded = base64.urlsafe_b64decode(raw.encode("utf-8"))
        if len(decoded) == 32:
            return Fernet(raw.encode("utf-8"))
    except Exception:
        pass
    derived = base64.urlsafe_b64encode(hashlib.sha256(raw.encode("utf-8")).digest())
    return Fernet(derived)


class TenantSecretsVault:
    """Thread-safe per-tenant vault for BYOK credentials.

    Uses memory-only storage by default, or Fernet-encrypted DB persistence when
    SECRETS_ENCRYPTION_KEY is configured so secrets survive restarts and share across replicas.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._llm: dict[str, dict[str, Any]] = {}
        self._github: dict[str, dict[str, Any]] = {}
        self._clouds: dict[tuple[str, str], dict[str, Any]] = {}

    def _persist_set(
        self,
        tenant_id: str,
        kind: str,
        payload: dict[str, str],
        store: JobStore | None,
        enc_key: SecretStr | None,
    ) -> None:
        fernet = _build_fernet(enc_key)
        if store is None or fernet is None:
            return
        token = fernet.encrypt(json.dumps(payload).encode("utf-8")).decode("utf-8")
        store.set_tenant_secret(tenant_id, kind, token)

    def _persist_get(
        self,
        tenant_id: str,
        kind: str,
        store: JobStore | None,
        enc_key: SecretStr | None,
    ) -> dict[str, str] | None:
        fernet = _build_fernet(enc_key)
        if store is None or fernet is None:
            return None
        ciphertext = store.get_tenant_secret(tenant_id, kind)
        if not ciphertext:
            return None
        try:
            plaintext = fernet.decrypt(ciphertext.encode("utf-8")).decode("utf-8")
            parsed = json.loads(plaintext)
            return parsed if isinstance(parsed, dict) else None
        except (InvalidToken, ValueError, json.JSONDecodeError):
            return None

    def _persist_delete(
        self,
        tenant_id: str,
        kind: str,
        store: JobStore | None,
        enc_key: SecretStr | None,
    ) -> None:
        if store is None or _build_fernet(enc_key) is None:
            return
        store.delete_tenant_secret(tenant_id, kind)

    def set_llm(
        self,
        tenant_id: str,
        api_key: SecretStr,
        base_url: str,
        model: str,
        provider: str = "openai-compatible",
        store: JobStore | None = None,
        enc_key: SecretStr | None = None,
    ) -> None:
        clean_url = base_url.rstrip("/")
        with self._lock:
            self._llm[tenant_id] = {
                "api_key": api_key,
                "base_url": clean_url,
                "model": model,
                "provider": provider,
            }
        self._persist_set(
            tenant_id,
            "llm",
            {
                "api_key": api_key.get_secret_value(),
                "base_url": clean_url,
                "model": model,
                "provider": provider,
            },
            store,
            enc_key,
        )

    def get_llm(
        self,
        tenant_id: str,
        store: JobStore | None = None,
        enc_key: SecretStr | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            entry = self._llm.get(tenant_id)
            if entry:
                return dict(entry)
        persisted = self._persist_get(tenant_id, "llm", store, enc_key)
        if persisted and persisted.get("api_key"):
            restored = {
                "api_key": SecretStr(str(persisted["api_key"])),
                "base_url": str(persisted.get("base_url", "")),
                "model": str(persisted.get("model", "")),
                "provider": str(persisted.get("provider", "openai-compatible")),
            }
            with self._lock:
                self._llm[tenant_id] = restored
            return dict(restored)
        return None

    def clear_llm(
        self,
        tenant_id: str,
        store: JobStore | None = None,
        enc_key: SecretStr | None = None,
    ) -> None:
        with self._lock:
            self._llm.pop(tenant_id, None)
        self._persist_delete(tenant_id, "llm", store, enc_key)

    def set_github(
        self,
        tenant_id: str,
        token: SecretStr,
        repo: str,
        base_branch: str,
        login: str,
        store: JobStore | None = None,
        enc_key: SecretStr | None = None,
    ) -> None:
        with self._lock:
            self._github[tenant_id] = {
                "token": token,
                "repo": repo,
                "base_branch": base_branch,
                "login": login,
            }
        self._persist_set(
            tenant_id,
            "github",
            {
                "token": token.get_secret_value(),
                "repo": repo,
                "base_branch": base_branch,
                "login": login,
            },
            store,
            enc_key,
        )

    def get_github(
        self,
        tenant_id: str,
        store: JobStore | None = None,
        enc_key: SecretStr | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            entry = self._github.get(tenant_id)
            if entry:
                return dict(entry)
        persisted = self._persist_get(tenant_id, "github", store, enc_key)
        if persisted and persisted.get("token"):
            restored = {
                "token": SecretStr(str(persisted["token"])),
                "repo": str(persisted.get("repo", "")),
                "base_branch": str(persisted.get("base_branch", "main")),
                "login": str(persisted.get("login", "")),
            }
            with self._lock:
                self._github[tenant_id] = restored
            return dict(restored)
        return None

    def clear_github(
        self,
        tenant_id: str,
        store: JobStore | None = None,
        enc_key: SecretStr | None = None,
    ) -> None:
        with self._lock:
            self._github.pop(tenant_id, None)
        self._persist_delete(tenant_id, "github", store, enc_key)

    def set_cloud(
        self,
        tenant_id: str,
        provider: str,
        config: dict[str, Any],
        store: JobStore | None = None,
        enc_key: SecretStr | None = None,
    ) -> None:
        p = provider.lower().strip()
        with self._lock:
            self._clouds[(tenant_id, p)] = dict(config)
        self._persist_set(tenant_id, f"cloud_{p}", {k: str(v) for k, v in config.items()}, store, enc_key)

    def get_cloud(
        self,
        tenant_id: str,
        provider: str,
        store: JobStore | None = None,
        enc_key: SecretStr | None = None,
    ) -> dict[str, Any] | None:
        p = provider.lower().strip()
        with self._lock:
            entry = self._clouds.get((tenant_id, p))
            if entry:
                return dict(entry)
        persisted = self._persist_get(tenant_id, f"cloud_{p}", store, enc_key)
        if persisted:
            with self._lock:
                self._clouds[(tenant_id, p)] = dict(persisted)
            return dict(persisted)
        return None

    def clear_cloud(
        self,
        tenant_id: str,
        provider: str,
        store: JobStore | None = None,
        enc_key: SecretStr | None = None,
    ) -> None:
        p = provider.lower().strip()
        with self._lock:
            self._clouds.pop((tenant_id, p), None)
        self._persist_delete(tenant_id, f"cloud_{p}", store, enc_key)

    def reset(self) -> None:
        with self._lock:
            self._llm.clear()
            self._github.clear()
            self._clouds.clear()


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
