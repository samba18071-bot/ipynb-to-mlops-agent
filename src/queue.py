import importlib
import json
from typing import Any


class RedisJobQueue:
    """Lightweight durable Redis FIFO queue for decoupling uploads from worker replicas."""

    def __init__(self, redis_url: str, queue_name: str = "mlops:jobs", client: Any = None) -> None:
        self._queue_name = queue_name
        if client is not None:
            self._client = client
        else:
            redis_mod = importlib.import_module("redis")
            self._client = redis_mod.Redis.from_url(redis_url, decode_responses=True)

    @property
    def backend_name(self) -> str:
        return "redis"

    def enqueue(self, payload: dict[str, Any]) -> None:
        self._client.rpush(self._queue_name, json.dumps(payload))

    def dequeue(self, timeout_seconds: int = 5) -> dict[str, Any] | None:
        item = self._client.blpop(self._queue_name, timeout=timeout_seconds)
        if not item:
            return None
        raw = item[1] if isinstance(item, (list, tuple)) else item
        return json.loads(raw)

    def ping(self) -> bool:
        try:
            return bool(self._client.ping())
        except Exception:
            return False
