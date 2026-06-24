"""app.client_qdrant — Qdrant client (read-only API key)."""
from __future__ import annotations

import time
from typing import Any, List, Optional

try:
    from qdrant_client import QdrantClient
    from qdrant_client.http import models
except ImportError:  # local unit tests may run without runtime Qdrant deps installed
    QdrantClient = None
    models = None

from . import config


_client: Optional[Any] = None


def get_client() -> Any:
    global _client
    if QdrantClient is None:
        raise RuntimeError("qdrant-client is not installed")
    if _client is None:
        _client = QdrantClient(
            url=config.QDRANT_URL,
            api_key=config.QDRANT_API_KEY or None,
            timeout=10.0,
        )
    return _client


def ping() -> bool:
    try:
        get_client().get_collections()
        return True
    except Exception:
        return False


def vector_count(collection: str) -> Optional[int]:
    try:
        info = get_client().get_collection(collection_name=collection)
        return info.vectors_count or info.points_count
    except Exception:
        return None


def search(
    collection: str,
    vector: List[float],
    top_k: int,
    lang: Optional[str] = None,
    primary: Optional[str] = None,
    exclude_neutral: bool = True,
) -> List[Any]:
    if models is None:
        raise RuntimeError("qdrant-client is not installed")

    must: List[Any] = []
    must_not: List[Any] = []

    if lang:
        must.append(models.FieldCondition(key="lang", match=models.MatchValue(value=lang)))
    if primary:
        must.append(models.FieldCondition(key="primary_label", match=models.MatchValue(value=primary)))
    if exclude_neutral:
        must_not.append(models.FieldCondition(key="primary_label", match=models.MatchValue(value="neutral")))

    query_filter = None
    if must or must_not:
        query_filter = models.Filter(must=must or None, must_not=must_not or None)

    try:
        return get_client().search(
            collection_name=collection,
            query_vector=vector,
            limit=top_k,
            query_filter=query_filter,
            with_payload=True,
            with_vectors=False,
        )
    except AttributeError:
        return get_client().query_points(
            collection_name=collection,
            query=vector,
            limit=top_k,
            query_filter=query_filter,
            with_payload=True,
            with_vectors=False,
        ).points
