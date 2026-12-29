import hashlib
import hmac
import time
from datetime import datetime, timezone

PLAN_LIMITS: dict[str, dict[str, int]] = {
    "free": {
        "jobs_per_month": 30,
        "ci_debug_per_month": 10,
        "cloud_syncs_per_month": 5,
    },
    "pro": {
        "jobs_per_month": 500,
        "ci_debug_per_month": 200,
        "cloud_syncs_per_month": 100,
    },
    "enterprise": {
        "jobs_per_month": -1,
        "ci_debug_per_month": -1,
        "cloud_syncs_per_month": -1,
    },
}


def current_period_ym() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


def get_plan_limits(plan: str) -> dict[str, int]:
    return dict(PLAN_LIMITS.get((plan or "free").lower(), PLAN_LIMITS["free"]))


def verify_stripe_signature(
    payload: bytes,
    sig_header: str | None,
    webhook_secret: str,
    tolerance_seconds: int = 300,
) -> bool:
    """Verify Stripe-Signature HMAC-SHA256 header without requiring the Stripe SDK."""
    if not sig_header or not webhook_secret:
        return False
    parts: dict[str, str] = {}
    for item in sig_header.split(","):
        if "=" in item:
            k, v = item.split("=", 1)
            parts[k.strip()] = v.strip()
    ts_str = parts.get("t", "")
    v1_sig = parts.get("v1", "")
    if not ts_str.isdigit() or not v1_sig:
        return False
    ts = int(ts_str)
    if abs(int(time.time()) - ts) > tolerance_seconds:
        return False
    signed_payload = f"{ts}.".encode("utf-8") + payload
    expected = hmac.new(
        webhook_secret.encode("utf-8"),
        signed_payload,
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(expected, v1_sig)
