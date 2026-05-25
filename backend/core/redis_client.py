from __future__ import annotations

import json
import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

try:
    import redis  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    redis = None


class _MemoryCache:
    def __init__(self):
        self._store: dict[str, tuple[float | None, str]] = {}

    def ping(self):
        return True

    def get(self, key: str):
        item = self._store.get(key)
        if not item:
            return None

        expires_at, value = item
        if expires_at is not None and expires_at <= time.time():
            self._store.pop(key, None)
            return None
        return value

    def setex(self, key: str, ttl: int, value: str):
        expires_at = time.time() + ttl if ttl else None
        self._store[key] = (expires_at, value)


class RedisClient:
    def __init__(self, host="localhost", port=6379):
        self._memory_fallback = _MemoryCache()
        self.r = None

        if redis is None:
            logger.warning("Redis package not available; using in-memory cache fallback")
            self.r = self._memory_fallback
            return

        try:
            self.r = redis.Redis(
                host=host,
                port=port,
                decode_responses=True
            )
            self.r.ping()
            logger.info("Redis connected successfully")
        except Exception as e:
            logger.warning(f"Redis connection failed: {e}")
            self.r = self._memory_fallback

    def get(self, key: str):
        if not self.r:
            return None

        try:
            value = self.r.get(key)
            return json.loads(value) if value else None
        except Exception as e:
            logger.error(f"Redis GET error: {e}")
            return None

    def set(self, key: str, value: Any, ttl=300):
        if not self.r:
            return

        try:
            self.r.setex(key, ttl, json.dumps(value))
        except Exception as e:
            logger.error(f"Redis SET error: {e}")


redis_client = RedisClient()


def get_cache(key: str):
    return redis_client.get(key)


def set_cache(key: str, value, ttl=300):
    redis_client.set(key, value, ttl)

