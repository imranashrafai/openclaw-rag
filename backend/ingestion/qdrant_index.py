from __future__ import annotations

import logging
from typing import Any

from backend.config.qdrant_client import COLLECTION_NAME, get_qdrant_client, qdrant_available
from backend.embeddings.embedder import embed, model
from backend.retrieval.local_store import searchable_text

logger = logging.getLogger(__name__)

try:
    from qdrant_client.models import Distance, PointStruct, VectorParams  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    Distance = PointStruct = VectorParams = None


def _embedding_dimension() -> int:
    if hasattr(model, "get_embedding_dimension"):
        try:
            return int(model.get_embedding_dimension())
        except Exception:
            pass
    return len(embed("dimension probe")) or 384


def ensure_collection() -> bool:
    if not qdrant_available():
        logger.warning("Qdrant unavailable; skipping collection creation for %s", COLLECTION_NAME)
        return False

    client = get_qdrant_client()
    if not hasattr(client, "collection_exists"):
        return False

    try:
        if client.collection_exists(COLLECTION_NAME):
            return True
    except Exception as exc:
        logger.warning("Could not check collection %s: %s", COLLECTION_NAME, exc)
        return False

    if VectorParams is None or Distance is None:
        logger.warning("Qdrant models unavailable; skipping collection creation for %s", COLLECTION_NAME)
        return False

    try:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=_embedding_dimension(),
                distance=Distance.COSINE,
            ),
        )
        logger.info("Created Qdrant collection %s", COLLECTION_NAME)
        return True
    except Exception as exc:
        logger.warning("Failed to create Qdrant collection %s: %s", COLLECTION_NAME, exc)
        return False


def collection_point_count() -> int | None:
    if not qdrant_available():
        return None

    try:
        client = get_qdrant_client()
        result = client.count(collection_name=COLLECTION_NAME, exact=True)
        return int(getattr(result, "count", 0))
    except Exception:
        return None


def upsert_documents(documents: list[dict[str, Any]]) -> int:
    if not documents:
        return 0

    if not ensure_collection():
        return 0

    points = []
    for doc in documents:
        text = searchable_text(doc)
        points.append(
            PointStruct(
                id=doc.get("id"),
                vector=embed(text),
                payload=doc,
            )
            if PointStruct is not None
            else {
                "id": doc.get("id"),
                "vector": embed(text),
                "payload": doc,
            }
        )

    try:
        client = get_qdrant_client()
        client.upsert(collection_name=COLLECTION_NAME, points=points)
        logger.info("Upserted %s documents into %s", len(points), COLLECTION_NAME)
        count = collection_point_count()
        if count is not None:
            logger.info("Qdrant collection %s now contains %s points", COLLECTION_NAME, count)
        return len(points)
    except Exception as exc:
        logger.warning("Failed to upsert documents into %s: %s", COLLECTION_NAME, exc)
        return 0
