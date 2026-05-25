from __future__ import annotations

import logging
import hashlib
import os

logger = logging.getLogger(__name__)

EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "fallback").lower()
model_name = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
DEFAULT_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "384"))

try:
    if EMBEDDING_BACKEND == "sentence_transformers":
        from sentence_transformers import SentenceTransformer  # type: ignore
    else:
        SentenceTransformer = None
except Exception:  # pragma: no cover - optional dependency
    SentenceTransformer = None


class _FallbackEmbeddingModel:
    def __init__(self, dimension: int = DEFAULT_DIMENSION):
        self._dimension = dimension

    def get_embedding_dimension(self):
        return self._dimension

    def encode(self, text: str):
        tokens = text.lower().split()
        vector = [0.0] * self._dimension
        if not tokens:
            return vector

        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self._dimension
            vector[idx] += 1.0

        norm = sum(value * value for value in vector) ** 0.5 or 1.0
        return [value / norm for value in vector]


EMBEDDINGS_REAL = False
EMBEDDING_DEGRADED = False
if SentenceTransformer is not None:
    try:
        model = SentenceTransformer(model_name, device="cpu")
        EMBEDDINGS_REAL = True
    except Exception:
        model = _FallbackEmbeddingModel()
        EMBEDDING_DEGRADED = True
        logger.warning("NON-SEMANIC EMBEDDINGS ACTIVE - PRODUCTION DEGRADED")
else:
    model = _FallbackEmbeddingModel()
    EMBEDDING_DEGRADED = True
    logger.warning("NON-SEMANIC EMBEDDINGS ACTIVE - PRODUCTION DEGRADED")


def embed(text: str):
    vector = model.encode(text)
    return vector.tolist() if hasattr(vector, "tolist") else vector


def embeddings_are_real() -> bool:
    return EMBEDDINGS_REAL
