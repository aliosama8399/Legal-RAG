"""Retrieval evaluation harness: HitRate@k / MRR@k / Recall@k against gold articles.

Sweeps embedding models x top_k values, builds a temporary in-memory Qdrant
index per configuration (chunks embedded with the candidate model), evaluates,
and logs every run to MLflow.

Run:
    python -m eval.retrieval_eval --dataset data/eval/qa_dataset.jsonl
    python -m eval.retrieval_eval --models bge-m3 gate-arabert-v1 --top-k 1 3 5 10
"""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

from qdrant_client import AsyncQdrantClient, models

from law_api.config import settings
from law_api.services import _bilingual_chunk_text, _fuse_rerank_rrf, _fuse_rrf
from law_api.stores.embeddings.EmbeddingProviderFactory import EmbeddingProviderFactory
from law_api.stores.rerankers.RerankerProviderFactory import RerankerProviderFactory
from law_api.stores.vectordb.providers.QdrantProvider import (
    _ARTICLE_QUERY_RE,
    _bilingual_searchable_text,
    tokenize_content,
)

from .dataset import DATASET_PATH, _load_jsonl

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHUNKS = PROJECT_ROOT / "src" / "data" / "processed" / "law_chunks.jsonl"


class _LexicalBM25Index:
    """In-memory bilingual BM25 index matching QdrantProvider.lexical_search scoring."""

    def __init__(self, chunks: list[dict]) -> None:
        self.docs_tokens: list[tuple[dict, list[str], set[str], set[str]]] = []
        self.df: dict[str, int] = {}
        for chunk in chunks:
            toks = tokenize_content(_bilingual_searchable_text(chunk))
            opening_en = set(tokenize_content((chunk.get("text_en") or "")[:140]))
            opening_ar = set(
                tokenize_content((chunk.get("text_ar") or chunk.get("chunk_text") or "")[:140])
            )
            self.docs_tokens.append((chunk, toks, opening_en, opening_ar))
            for tok in set(toks):
                self.df[tok] = self.df.get(tok, 0) + 1
        self.n_docs = len(self.docs_tokens)
        self.avg_dl = sum(len(t) for _, t, _, _ in self.docs_tokens) / max(1, self.n_docs)

    def search(self, query: str, top_k: int = 20) -> list[dict]:
        query_tokens = tokenize_content(query)
        explicit_articles = {int(m) for m in _ARTICLE_QUERY_RE.findall(query or "")}
        if not query_tokens and not explicit_articles:
            return []
        unique_query_terms = set(query_tokens)
        k1, b = 1.2, 0.75
        scored: list[tuple[float, dict]] = []
        for chunk, toks, opening_en, opening_ar in self.docs_tokens:
            dl = len(toks)
            tf_map: dict[str, int] = {}
            for tok in toks:
                tf_map[tok] = tf_map.get(tok, 0) + 1
            bm25 = 0.0
            for q in query_tokens:
                freq = tf_map.get(q, 0)
                if freq == 0:
                    continue
                idf = math.log(1.0 + (self.n_docs - self.df.get(q, 0) + 0.5) / (self.df.get(q, 0) + 0.5))
                bm25 += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / max(1.0, self.avg_dl)))
            if (
                bm25 > 0.0
                and len(unique_query_terms) >= 2
                and (unique_query_terms <= opening_en or unique_query_terms <= opening_ar)
            ):
                bm25 += 4.0
            if explicit_articles and int(chunk.get("article_number", -1)) in explicit_articles:
                bm25 += 25.0
            if bm25 > 0.0:
                scored.append(
                    (
                        bm25,
                        {
                            **chunk,
                            "document_id": int(chunk.get("document_id") or 1),
                            "score": round(bm25, 6),
                        },
                    )
                )
        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[:top_k]]


_RERANKER_CACHE: dict[str, object] = {}


def _get_reranker(name: str):
    if name not in _RERANKER_CACHE:
        _RERANKER_CACHE[name] = RerankerProviderFactory.create(name)
    return _RERANKER_CACHE[name]


async def hybrid_retrieve(
    client: AsyncQdrantClient,
    collection_name: str,
    query_vector: list[float],
    question: str,
    top_k: int,
    *,
    bm25_index: _LexicalBM25Index | None = None,
    reranker=None,
    rerank_candidates: int = 10,
) -> list[dict]:
    """Retrieve deduplicated dense hits, fuse with BM25 lexical hits via RRF, and optionally rerank."""
    fetch_limit = max(top_k * 3, rerank_candidates * 2, 20)
    response = await client.query_points(
        collection_name=collection_name, query=query_vector, limit=fetch_limit
    )
    dense_hits: list[dict] = []
    seen_chunks: set[str] = set()
    for point in response.points:
        payload = dict(point.payload or {})
        cid = str(payload.get("chunk_id") or f"{payload.get('article_number', '')}:{payload.get('chunk_number', '')}")
        if cid in seen_chunks:
            continue
        seen_chunks.add(cid)
        dense_hits.append(
            {
                **payload,
                "chunk_id": cid,
                "document_id": int(payload.get("document_id") or 1),
                "score": float(getattr(point, "score", 0.0) or 0.0),
            }
        )

    candidates = dense_hits
    if bm25_index is not None:
        lexical_hits = bm25_index.search(question, top_k=max(top_k * 4, rerank_candidates * 2, 20))
        if lexical_hits:
            candidates = _fuse_rrf(dense_hits, lexical_hits, question=question)

    if reranker is not None and len(candidates) > 1:
        pool = candidates[: max(top_k, rerank_candidates)]
        docs = [_bilingual_chunk_text(chunk) for chunk in pool]
        scores = await reranker.rerank(question, docs)
        candidates = _fuse_rerank_rrf(pool, scores)

    return candidates[:top_k]


# Embeddings are reused across top_k sweeps for the same model/corpus.
_VECTOR_CACHE: dict[tuple[str, int], list[list[float]]] = {}


async def _build_index(chunks: list[dict], model_name: str, collection: str) -> tuple[AsyncQdrantClient, int]:
    """Embed all chunks with the candidate model into a temp in-memory collection."""
    from uuid import NAMESPACE_URL, uuid5

    cache_key = (model_name, len(chunks))
    vectors: list[list[float]] = _VECTOR_CACHE.get(cache_key, [])
    if not vectors:
        provider = EmbeddingProviderFactory.create(model_name)
        texts = [_bilingual_chunk_text(chunk) for chunk in chunks]
        batch = 64
        for start in range(0, len(texts), batch):
            vectors.extend(await provider.encode(texts[start : start + batch]))
        _VECTOR_CACHE[cache_key] = vectors
    dimension = len(vectors[0]) if vectors else 0
    if not dimension:
        raise ValueError("Embedding produced an empty vector set")

    client = AsyncQdrantClient(":memory:")
    await client.create_collection(
        collection_name=collection,
        vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
    )
    points = [
        models.PointStruct(
            id=str(uuid5(NAMESPACE_URL, chunk["chunk_id"])),
            vector=vector,
            payload={**chunk},
        )
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    await client.upsert(collection_name=collection, points=points)
    return client, dimension


def _retrieval_metrics(ranks: list[int], top_k: int, total_queries: int) -> dict:
    """ranks: 1-based rank of the first gold-article hit per query (0 = miss)."""
    hits = [rank for rank in ranks if rank > 0]
    hit_rate = len(hits) / total_queries if total_queries else 0.0
    mrr = sum(1.0 / rank for rank in hits) / total_queries if total_queries else 0.0
    recall = len(hits) / total_queries if total_queries else 0.0  # single gold article per query
    return {
        f"hit_rate@{top_k}": round(hit_rate, 4),
        f"mrr@{top_k}": round(mrr, 4),
        f"recall@{top_k}": round(recall, 4),
        "total_queries": total_queries,
    }


async def evaluate_config(
    dataset: list[dict],
    chunks: list[dict],
    model_name: str,
    top_k: int,
    collection: str = "retrieval_eval",
    *,
    hybrid: bool = True,
    reranker_name: str | None = None,
    rerank_candidates: int = 10,
) -> dict:
    """Evaluate one (embedding model, top_k, optional reranker) configuration."""
    target_collection = collection
    if settings.qdrant_url and (model_name == settings.embedding_name or collection in (settings.qdrant_collection, "law_chunks")):
        try:
            live_client = AsyncQdrantClient(url=settings.qdrant_url, check_compatibility=False)
            coll = await live_client.get_collection(collection_name=settings.qdrant_collection)
            if coll.points_count > 0:
                client = live_client
                target_collection = settings.qdrant_collection
                dimension = coll.config.params.vectors.size
            else:
                client, dimension = await _build_index(chunks, model_name, collection)
        except Exception:
            client, dimension = await _build_index(chunks, model_name, collection)
    else:
        client, dimension = await _build_index(chunks, model_name, collection)
    try:
        provider = EmbeddingProviderFactory.create(model_name)
        await provider.warmup()
        reranker = _get_reranker(reranker_name) if reranker_name else None
        if reranker is not None:
            await reranker.warmup()

        questions = [item["question"] for item in dataset]
        query_vectors = []
        batch = 32
        for start in range(0, len(questions), batch):
            query_vectors.extend(await provider.encode(questions[start : start + batch]))

        bm25_index = _LexicalBM25Index(chunks) if hybrid and chunks else None
        ranks: list[int] = []
        query_latencies_ms: list[float] = []
        for item, query_vector in zip(dataset, query_vectors, strict=True):
            gold = int(item["ground_truth_article"])
            t0 = perf_counter()
            hits = await hybrid_retrieve(
                client,
                target_collection,
                query_vector,
                item["question"],
                top_k,
                bm25_index=bm25_index,
                reranker=reranker,
                rerank_candidates=rerank_candidates,
            )
            query_latencies_ms.append((perf_counter() - t0) * 1000.0)
            rank = 0
            for position, payload in enumerate(hits, start=1):
                if int(payload.get("article_number", -1)) == gold:
                    rank = position
                    break
            ranks.append(rank)
        metrics = _retrieval_metrics(ranks, top_k, len(dataset))
        sorted_lat = sorted(query_latencies_ms)
        p95_idx = min(len(sorted_lat) - 1, max(0, math.ceil(0.95 * len(sorted_lat)) - 1))
        metrics["top_k"] = top_k
        metrics["embedding_model"] = model_name
        metrics["embedding_dimension"] = dimension
        metrics["hybrid"] = hybrid
        metrics["rerank"] = bool(reranker_name)
        metrics["reranker"] = reranker_name or "none"
        metrics["avg_query_ms"] = round(sum(query_latencies_ms) / max(1, len(query_latencies_ms)), 2)
        metrics["p95_query_ms"] = round(sorted_lat[p95_idx], 2) if sorted_lat else 0.0
        if hybrid and top_k == 5:
            metrics["hybrid_hit_at_5"] = metrics["hit_rate@5"]
            metrics["hybrid_mrr_at_5"] = metrics["mrr@5"]
        return metrics
    finally:
        await client.close()


def _log_mlflow(metrics: dict, extra_params: dict | None = None) -> None:
    try:
        import mlflow

        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment(settings.mlflow_experiment)
        reranker_tag = metrics.get("reranker", "none")
        run_name = f"retrieval-{metrics['embedding_model']}-{reranker_tag}-k{metrics.get('top_k', '')}"
        with mlflow.start_run(run_name=run_name):
            mlflow.set_tag("eval_phase", "retrieval")
            params = {
                "embedding_model": metrics["embedding_model"],
                "top_k": metrics.get("top_k", ""),
                "rerank": str(metrics.get("rerank", False)).lower(),
                "reranker": reranker_tag,
            }
            if extra_params:
                params.update(extra_params)
            mlflow.log_params(params)
            mlflow.log_metrics(
                {
                    key.replace("@", "_at_"): float(value)
                    for key, value in metrics.items()
                    if isinstance(value, int | float) and not isinstance(value, bool)
                }
            )
    except Exception as error:
        print(f"mlflow logging failed (best-effort): {error}")


def _log_langfuse(metrics: dict) -> None:
    """Publish one retrieval result to Langfuse as a trace carrying its scores.

    Retrieval makes no LLM call, so there is no generation to trace — but the
    sweep is still an evaluation, and writing it as scores means the embedding
    comparison is visible in Langfuse next to the Ragas traces, not only in
    MLflow.
    """
    from .ragas_eval import _langfuse_client

    client = _langfuse_client()
    if client is None:
        return
    model_name = metrics.get("embedding_model", "unknown")
    top_k = metrics.get("top_k", "")
    scored = {
        key: float(value)
        for key, value in metrics.items()
        if isinstance(value, int | float) and key not in ("total_queries",)
    }
    try:
        with client.start_as_current_observation(
            as_type="span",
            name="retrieval-eval",
            input={"embedding_model": model_name, "top_k": top_k},
            metadata={"total_queries": str(metrics.get("total_queries", ""))},
        ) as span:
            for name, value in scored.items():
                if span is not None:
                    span.score(name=name, value=value)
            if span is not None:
                span.update(output=scored)
        client.flush()
    except Exception as error:  # noqa: BLE001 - tracing is best-effort
        print(f"langfuse logging failed (best-effort): {error}")


async def run_sweep(
    dataset: list[dict],
    chunks: list[dict],
    model_names: list[str],
    top_k_values: list[int],
) -> list[dict]:
    """Evaluate all (model, top_k) combinations; log each to MLflow + Langfuse."""
    results = []
    for model_name in model_names:
        for top_k in top_k_values:
            print(f"evaluating {model_name} top_k={top_k} ...")
            try:
                metrics = await evaluate_config(dataset, chunks, model_name, top_k)
            except Exception as error:
                print(f"  FAILED: {error}")
                continue
            _log_mlflow(metrics)
            _log_langfuse(metrics)
            print(f"  {json.dumps(metrics)}")
            results.append(metrics)
    return results


def main() -> int:
    import asyncio

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["gate-arabert-v1", "arabert-all-nli-triplet-matryoshka", "bge-m3"],
        default=["gate-arabert-v1", "arabert-all-nli-triplet-matryoshka", "bge-m3"],
    )
    parser.add_argument("--top-k", nargs="+", type=int, default=[1, 3, 5, 10])
    args = parser.parse_args()

    dataset = _load_jsonl(args.dataset)
    if not dataset:
        parser.error(f"Dataset is empty or missing: {args.dataset} — run `python -m eval.dataset` first")
    chunks = _load_jsonl(args.chunks)
    if not chunks:
        parser.error(f"Chunks file is empty or missing: {args.chunks}")

    results = asyncio.run(run_sweep(dataset, chunks, args.models, args.top_k))
    if not results:
        print("No configurations evaluated successfully")
        return 1

    best = max(results, key=lambda item: item["mrr@5" if "mrr@5" in item else next(iter(item))])
    print("\nBest configuration by MRR:")
    print(json.dumps(best, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
