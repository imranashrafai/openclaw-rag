from __future__ import annotations

import logging
import os
import time
from types import SimpleNamespace

try:
    from dotenv import load_dotenv  # type: ignore
    load_dotenv()
except Exception:
    pass

try:
    from qdrant_client import QdrantClient  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    QdrantClient = None

logger = logging.getLogger(__name__)
_QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
_QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
_QDRANT_RETRY_SECONDS = int(os.getenv("QDRANT_RETRY_SECONDS", "30"))
_QDRANT_RETRY_REQUESTS = int(os.getenv("QDRANT_RETRY_REQUESTS", "25"))
_LAST_PROBE_AT = 0.0
_REQUESTS_SINCE_PROBE = 0
_CLIENT_INSTANCE = None
_CLIENT_AVAILABLE = False


class _FallbackQdrantClient:
    def query_points(self, *args, **kwargs):
        return SimpleNamespace(points=[])

    def scroll(self, *args, **kwargs):
        return [], None

    def collection_exists(self, *args, **kwargs):
        return False

    def create_collection(self, *args, **kwargs):
        return None

    def upsert(self, *args, **kwargs):
        return None


def _create_client():
    if QdrantClient is None:
        return _FallbackQdrantClient(), False

    try:
        qdrant = QdrantClient(host=_QDRANT_HOST, port=_QDRANT_PORT)
        qdrant.get_collections()
        return qdrant, True
    except Exception as exc:
        logger.warning("Qdrant connection failed for %s:%s, using fallback client: %s", _QDRANT_HOST, _QDRANT_PORT, exc)
        return _FallbackQdrantClient(), False


def _refresh_client(force: bool = False):
    global client, QDRANT_AVAILABLE, _LAST_PROBE_AT, _CLIENT_INSTANCE, _CLIENT_AVAILABLE, _REQUESTS_SINCE_PROBE

    now = time.time()
    _REQUESTS_SINCE_PROBE += 1
    should_probe = force or _REQUESTS_SINCE_PROBE >= _QDRANT_RETRY_REQUESTS or (now - _LAST_PROBE_AT) >= _QDRANT_RETRY_SECONDS
    if not should_probe:
        return client, QDRANT_AVAILABLE

    _LAST_PROBE_AT = now
    _REQUESTS_SINCE_PROBE = 0
    _CLIENT_INSTANCE, _CLIENT_AVAILABLE = _create_client()
    client = _CLIENT_INSTANCE
    QDRANT_AVAILABLE = _CLIENT_AVAILABLE
    return client, QDRANT_AVAILABLE


client, QDRANT_AVAILABLE = _create_client()
_CLIENT_INSTANCE = client
_CLIENT_AVAILABLE = QDRANT_AVAILABLE


def get_qdrant_client(recheck: bool = False):
    refreshed, _ = _refresh_client(force=recheck)
    return refreshed


def qdrant_available(recheck: bool = False) -> bool:
    _, available = _refresh_client(force=recheck)
    return available


def is_qdrant_alive(recheck: bool = False) -> bool:
    return qdrant_available(recheck=recheck)


COLLECTION_NAME = os.getenv("COLLECTION_NAME", "openclaw_docs")
