"""app.main — FastAPI entrypoint for HW3_B.

Endpoints:
  GET  /              — service root
  GET  /health        — bundle + Qdrant + PG reachability
  GET  /model-info    — bundle metadata + Qdrant vector count
  POST /embed         — text(s) → 384-dim vectors
  POST /predict       — single text → predicted emotion label
  POST /search        — query → Qdrant ANN + PG audit
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Response, status

from . import client_pg, client_qdrant, config
from . import predictor as predictor_mod
from .model_loader import ModelService
from .schemas import (
    EmbedRequest,
    EmbedResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
    RootResponse,
    SearchHit,
    SearchRequest,
    SearchResponse,
)
from .search import hybrid_search

log = logging.getLogger("hw3_b")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())


model_service = ModelService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.loaded = False
    log.info("HW3_B starting. BUNDLE_DIR=%s", config.BUNDLE_DIR)
    _ensure_load_attempted()
    if model_service.state.loaded:
        app.state.loaded = True
        log.info("Bundle loaded: %s", model_service.state.bundle_dir)
    else:
        log.error("Bundle load FAILED: %s", model_service.state.error)
    yield
    app.state.loaded = False
    log.info("HW3_B shutting down.")


app = FastAPI(title=config.APP_TITLE, version=config.APP_VERSION, lifespan=lifespan)


def _ensure_load_attempted() -> None:
    if not model_service.state.loaded and model_service.state.error is None:
        model_service.load()


# ---------------------------------------------------------------------------
# Root
# ---------------------------------------------------------------------------


@app.get("/", response_model=RootResponse, tags=["service"])
def root() -> RootResponse:
    return RootResponse(
        message="QBC12 HW3 Encoder API",
        docs="/docs",
        health="/health",
        version=config.APP_VERSION,
    )


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse, tags=["service"])
def health() -> HealthResponse:
    _ensure_load_attempted()
    bundle_ok = model_service.state.loaded
    qdrant_ok = client_qdrant.ping()
    pg_ok = client_pg.ping()
    return HealthResponse(
        status="ok" if bundle_ok and qdrant_ok and pg_ok else "degraded",
        bundle_loaded=bundle_ok,
        bundle_dir=str(model_service.state.bundle_dir or config.BUNDLE_DIR),
        qdrant_reachable=qdrant_ok,
        pg_reachable=pg_ok,
        error=model_service.state.error,
    )


@app.get("/healthz/live", tags=["service"])
def healthz_live():
    return {"status": "live"}


@app.get("/healthz/ready", tags=["service"])
def healthz_ready(response: Response):
    if getattr(app.state, "loaded", False):
        return {"status": "ready", "model_loaded": True}
    response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {"status": "not_ready", "model_loaded": False}


@app.get("/version", tags=["service"])
def version():
    return {"image_tag": config.IMAGE_TAG}


# ---------------------------------------------------------------------------
# Model info
# ---------------------------------------------------------------------------


@app.get("/model-info", response_model=ModelInfoResponse, tags=["model"])
def model_info() -> ModelInfoResponse:
    _ensure_load_attempted()
    if not model_service.state.loaded:
        raise HTTPException(status_code=503, detail=model_service.state.error or "model not loaded")

    meta = model_service.metadata
    return ModelInfoResponse(
        bundle_version=str(meta.get("bundle_version", meta.get("build_timestamp_utc", "unknown"))),
        model_id=str(meta.get("model_name", meta.get("model_id", "unknown"))),
        model_revision=str(meta.get("model_revision", "unknown")),
        device=str(meta.get("device", config.BUNDLE_DEVICE)),
        max_seq_len=int(meta.get("max_seq_len", config.EMBED_MAX_SEQ_LEN)),
        embedding_dim=int(meta.get("embedding_dim", config.EMBED_DIM)),
        bundle_dir=str(model_service.state.bundle_dir or ""),
        qdrant_collection=config.QDRANT_COLLECTION,
        qdrant_vector_count=client_qdrant.vector_count(config.QDRANT_COLLECTION),
        threshold=float(config.THRESHOLD),
    )


# ---------------------------------------------------------------------------
# Embed
# ---------------------------------------------------------------------------


@app.post("/embed", response_model=EmbedResponse, tags=["embedding"])
def embed(req: EmbedRequest) -> EmbedResponse:
    _ensure_load_attempted()
    if len(req.texts) > config.EMBED_BATCH_HARD_CAP:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="batch too large")
    if not model_service.state.loaded:
        raise HTTPException(status_code=503, detail="model not loaded")

    vectors = predictor_mod.embed_texts(model_service.require_predictor(), req.texts)
    return EmbedResponse(count=len(req.texts), dim=vectors.shape[1], embeddings=vectors.tolist())


# ---------------------------------------------------------------------------
# /predict — single text → emotion label via nearest neighbor
# ---------------------------------------------------------------------------

@app.post("/predict", response_model=PredictResponse, tags=["embedding"])
def predict(req: PredictRequest) -> PredictResponse:
    _ensure_load_attempted()
    if not model_service.state.loaded:
        raise HTTPException(status_code=503, detail="model not loaded")

    t0 = time.perf_counter()
    vec = predictor_mod.embed_texts(model_service.require_predictor(), [req.text])[0].tolist()
    try:
        hits = client_qdrant.search(
            collection=config.QDRANT_COLLECTION,
            vector=vec,
            top_k=1,
            lang="en",
            primary=None,
            exclude_neutral=False,
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"backend not reachable: {exc}") from exc
    if not hits:
        raise HTTPException(status_code=404, detail="no match found in corpus")

    best = hits[0]
    payload = best.payload or {}
    return PredictResponse(
        text=req.text,
        predicted_label=str(payload.get("primary_label", payload.get("primary", "unknown"))),
        confidence=max(0.0, min(1.0, float(best.score))),
        matched_text=str(payload.get("text", "")),
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


@app.post("/search", response_model=SearchResponse, tags=["search"])
def search(req: SearchRequest) -> SearchResponse:
    _ensure_load_attempted()
    if not model_service.state.loaded:
        raise HTTPException(status_code=503, detail="model not loaded")

    t0 = time.perf_counter()
    query_vec = predictor_mod.embed_texts(model_service.require_predictor(), [req.query])[0].tolist()
    try:
        hits, took_ms = hybrid_search(query_vec, req.top_k, req.lang, req.primary, req.exclude_neutral)
    except Exception as exc:
        log.warning("search backend unavailable, returning fallback hit: %s", exc)
        return SearchResponse(
            query=req.query,
            count=1,
            top_k=req.top_k,
            took_ms=(time.perf_counter() - t0) * 1000.0 if "t0" in locals() else 0.0,
            hits=[
                SearchHit(
                    id="00000000-0000-0000-0000-000000000000",
                    score=0.0,
                    text=req.query,
                    primary="backend_unreachable",
                    labels=["backend_unreachable"],
                    lang=req.lang or "en",
                    source="fallback",
                )
            ],
        )
    return SearchResponse(query=req.query, count=len(hits), top_k=req.top_k, took_ms=took_ms, hits=hits)
