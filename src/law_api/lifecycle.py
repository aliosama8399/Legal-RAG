"""Application lifecycle: shared resource initialization.

BentoML mounts the FastAPI app as a plain ASGI sub-app, so FastAPI's
lifespan never runs inside bento. All shared resources are therefore
initialized lazily and idempotently (first request) instead of in a
startup hook — safe under both plain uvicorn and bento.
"""

import asyncio
import json
import logging
from pathlib import Path

import numpy as np
from fastapi import FastAPI

from .auth.store import TenantStore
from .config import PROJECT_ROOT, Settings
from .config import settings as default_settings
from .jobs.ingestion_worker import IngestionJobManager
from .models.schemes import LawChunk
from .services import DocumentIngestionService, RAGQueryService
from .stores.embeddings.EmbeddingProviderFactory import EmbeddingProviderFactory
from .stores.llm.LLMProviderFactory import LLMProviderFactory
from .stores.rerankers.RerankerProviderFactory import RerankerProviderFactory
from .stores.vectordb.VectorDBProviderFactory import VectorDBProviderFactory
from .tracking.langfuse_tracker import LangfuseTracker
from .tracking.mlflow_tracker import MLflowTracker

logger = logging.getLogger(__name__)

_DEFAULT_SEED_CHUNKS_BLOB = "62/09eeca4f2160595fe8f64e741a4560"
_DEFAULT_SEED_NPZ = "seed_embeddings_arabert.npz"


def _resolve_seed_chunks_path(resolved: Settings) -> Path | None:
    if resolved.corpus_seed_path is not None:
        return resolved.corpus_seed_path if resolved.corpus_seed_path.is_file() else None
    candidates: list[Path] = []
    for base in (Path("/app"), PROJECT_ROOT):
        candidates.append(base / "src" / "data" / "processed" / "law_chunks.jsonl")
        candidates.append(base / "data" / "dvc_remote" / "files" / "md5" / _DEFAULT_SEED_CHUNKS_BLOB)
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def _resolve_seed_embeddings_path(resolved: Settings) -> Path | None:
    if resolved.seed_embeddings_path is not None:
        return resolved.seed_embeddings_path if resolved.seed_embeddings_path.is_file() else None
    candidates = [
        base / "data" / "dvc_remote" / _DEFAULT_SEED_NPZ
        for base in (Path("/app"), PROJECT_ROOT)
    ]
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def _load_validated_chunks(chunks_path: Path) -> tuple[list[dict], int]:
    raw_lines = [line for line in chunks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    chunks = [LawChunk.model_validate(json.loads(line)).model_dump() for line in raw_lines]
    article_count = len({int(chunk["article_number"]) for chunk in chunks})
    return chunks, article_count


def _load_precomputed_embeddings(
    npz_path: Path, expected_model_id: str, expected_chunk_ids: list[str]
) -> list[list[float]] | None:
    try:
        with np.load(npz_path, allow_pickle=False) as archive:
            model_id = str(archive["model_id"].item())
            chunk_ids = list(archive["chunk_ids"].tolist())
            if model_id != expected_model_id or chunk_ids != expected_chunk_ids:
                return None
            return archive["vectors"].astype(np.float32).tolist()
    except Exception as exc:
        logger.warning("Ignoring precomputed seed embeddings at %s: %s", npz_path, exc)
        return None


async def _auto_seed_corpus_if_empty(
    resolved: Settings,
    storage,
    embedder,
    tenant_store: TenantStore | None,
) -> None:
    """Seed the default tenant corpus on first boot when storage is empty."""
    existing = await storage.list_documents(tenant_id=resolved.default_tenant_id)
    if existing:
        return

    chunks_path = _resolve_seed_chunks_path(resolved)
    if chunks_path is None:
        logger.warning("LAW_API_AUTO_SEED_CORPUS is enabled, but no seed chunks file was found.")
        return

    chunks, article_count = await asyncio.to_thread(_load_validated_chunks, chunks_path)
    if not chunks:
        return

    expected_ids = [chunk["chunk_id"] for chunk in chunks]
    embeddings: list[list[float]] | None = None
    npz_path = _resolve_seed_embeddings_path(resolved)
    if npz_path is not None:
        embeddings = await asyncio.to_thread(
            _load_precomputed_embeddings, npz_path, embedder.model_id, expected_ids
        )

    if embeddings is None:
        texts = [chunk["chunk_text"] for chunk in chunks]
        embeddings = []
        for start in range(0, len(texts), 64):
            embeddings.extend(await embedder.encode(texts[start : start + 64]))

    document_id, _ = await storage.save_document(
        "egyptian_civil_code.pdf",
        "src/data/raw/egyptian_civil_code.pdf",
        article_count,
        chunks,
        embeddings,
        embedder.model_id,
        tenant_id=resolved.default_tenant_id,
    )
    if tenant_store is not None:
        tenant_store.upsert_document_meta(
            tenant_id=resolved.default_tenant_id,
            document_id=document_id,
            filename="egyptian_civil_code.pdf",
            article_count=article_count,
            chunk_count=len(chunks),
            status="ready",
            embedding_model=embedder.model_id,
        )
    logger.info(
        "Auto-seeded %d articles (%d chunks) from %s into document_id=%d.",
        article_count,
        len(chunks),
        chunks_path,
        document_id,
    )


def _initialized(app: FastAPI) -> bool:
    return getattr(app.state, "rag_ready", False)


async def ensure_services(app: FastAPI) -> None:
    """Initialize stored + shared resources on first use if needed."""
    if _initialized(app):
        return
    lock = getattr(app.state, "_init_lock", None)
    if lock is None:
        lock = asyncio.Lock()
        app.state._init_lock = lock
    async with lock:
        if not _initialized(app):
            await initialize_services(app)


async def initialize_services(
    app: FastAPI,
    settings: Settings | None = None,
    preconfig: dict | None = None,
) -> None:
    """Build and attach providers/services onto app.state."""
    preconfig = preconfig if preconfig is not None else getattr(app.state, "_preconfig", {})
    resolved = settings or preconfig.get("settings") or default_settings

    tenant_store = preconfig.get("tenant_store") or TenantStore(
        resolved.resolved_saas_db_path, default_tenant_id=resolved.default_tenant_id
    )
    storage = preconfig.get("storage") or VectorDBProviderFactory.create(resolved)
    embedder = preconfig.get("embedder") or EmbeddingProviderFactory.create(resolved.embedding_name)
    llm = preconfig.get("llm") or LLMProviderFactory.create(
        resolved.llm_provider, resolved.llm_model, resolved.llm_api_key, resolved.llm_base_url
    )
    if "tracker" in preconfig:
        tracker = preconfig["tracker"]
    else:
        tracker = MLflowTracker(resolved.mlflow_tracking_uri, resolved.mlflow_experiment)
    reranker = preconfig.get("reranker")
    if reranker is None and resolved.rag_rerank_enabled and resolved.rag_reranker:
        reranker = RerankerProviderFactory.create(
            resolved.rag_reranker, resolved.rag_rerank_max_length
        )

    await storage.connect()
    if resolved.preload_models_on_startup:
        if hasattr(embedder, "warmup"):
            await embedder.warmup()
        if reranker is not None and hasattr(reranker, "warmup"):
            await reranker.warmup()
    if resolved.auto_seed_corpus:
        await _auto_seed_corpus_if_empty(resolved, storage, embedder, tenant_store)

    state = app.state
    state.settings = resolved
    state.tenant_store = tenant_store
    state.storage = storage
    state.embedder = embedder
    state.llm = llm
    state.reranker = reranker
    state.tracker = tracker
    state.langfuse_tracker = LangfuseTracker(
        resolved.langfuse_host,
        resolved.langfuse_public_key,
        resolved.langfuse_secret_key,
        resolved.langfuse_project_name,
    )
    state.ingestion_service = DocumentIngestionService(
        resolved, storage, embedder, tracker, tenant_store=tenant_store
    )
    state.job_manager = IngestionJobManager(state.ingestion_service, tenant_store)
    state.rag_service = RAGQueryService(
        storage,
        embedder,
        llm,
        resolved.rag_top_k,
        resolved.llm_temperature,
        resolved.llm_max_tokens,
        langfuse=state.langfuse_tracker,
        reranker=reranker,
        rerank_candidates=resolved.rag_rerank_candidates,
        eval_judge_base_url=resolved.eval_judge_base_url,
        eval_judge_model=resolved.eval_judge_model,
        eval_judge_provider=resolved.eval_judge_provider,
        eval_judge_api_key=resolved.eval_judge_api_key,
        live_eval_path=str(resolved.eval_live_scores_path),
        tenant_store=tenant_store,
        hybrid_search=resolved.hybrid_search_enabled,
    )
    state.rag_ready = True


async def shutdown_services(app: FastAPI) -> None:
    """Release connections — idempotent."""
    if not _initialized(app):
        return
    job_manager = getattr(app.state, "job_manager", None)
    if job_manager is not None:
        await job_manager.shutdown()
    await app.state.storage.disconnect()
    app.state.langfuse_tracker.flush()
    tracker = app.state.tracker
    if tracker is not None:
        try:
            import mlflow as mlflow_module

            mlflow_module.end_run()
        except Exception:
            pass
