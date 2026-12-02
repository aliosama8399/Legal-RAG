# RAG Evaluation Report

Generated: 2026-12-02T17:41:53.725099+00:00

- Generation model (evaluated): `vllm/Qwen/Qwen2.5-1.5B-Instruct`
- Judge model (scoring only): `vllm/Qwen/Qwen2.5-1.5B-Instruct`
- Questions evaluated: **54**

## Retrieval & reranker ablation (embedding models x reranker x top_k)

| model | reranker | top_k | hit_rate | mrr | recall | avg_ms | p95_ms |
|---|---|---|---|---|---|---|---|
| arabert-all-nli-triplet-matryoshka | none | 1 | 0.6852 | 0.6852 | 0.6852 | 54.82 | 75.82 |
| arabert-all-nli-triplet-matryoshka | none | 3 | 0.7963 | 0.7377 | 0.7963 | 35.67 | 43.97 |
| arabert-all-nli-triplet-matryoshka | none | 5 | 0.8333 | 0.7469 | 0.8333 | 37.04 | 53.75 |
| arabert-all-nli-triplet-matryoshka | none | 10 | 0.8519 | 0.7492 | 0.8519 | 43.25 | 68.34 |
| arabert-all-nli-triplet-matryoshka | bge-reranker-base | 1 | 0.7222 | 0.7222 | 0.7222 | 2357.5 | 3263.96 |
| arabert-all-nli-triplet-matryoshka | bge-reranker-base | 3 | 0.8333 | 0.7778 | 0.8333 | 2401.77 | 3068.47 |
| arabert-all-nli-triplet-matryoshka | bge-reranker-base | 5 | 0.8333 | 0.7778 | 0.8333 | 2393.23 | 3125.53 |
| arabert-all-nli-triplet-matryoshka | bge-reranker-base | 10 | 0.8519 | 0.7809 | 0.8519 | 2248.03 | 2853.43 |

**Best embedding model:** `arabert-all-nli-triplet-matryoshka` (reranker=bge-reranker-base, top_k=10)

## Ragas generation quality comparison (reranker ablation, 54 questions)

| metric | reranker=none | reranker=bge-reranker-base | delta |
|---|---|---|---|
| answer_relevancy | 0.7451 | 0.7347 | -0.0104 |
| faithfulness | 0.7855 | 0.7547 | -0.0308 |

Every question above is also a trace in Langfuse (project `Legal RAG`) with these scores attached to the trace, so a regression can be traced back to the exact retrieval and generation that produced it.

## Additional embedding baseline & 50-user serving load-test ablation

- **`gate-arabert-v1` (`reranker=none`, 54 questions):** `Hit@1=0.4259`, `Hit@3=0.7222`, `Hit@5=0.8333`, `Hit@10=0.8889`, `MRR@5=0.5836` (logged to MLflow `legal-rag-embeddings`).
- **50-Concurrent-User Locust Serving Benchmark (`locust -u 50 -r 5 -t 2m`, BentoML + Qdrant + vLLM):**

| Config (50 users) | Requests | Failures | Error % | RPS | Agg p50 | Agg p95 | `/search` p50 / p95 | `/ask/stream` p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`LAW_API_RERANK=true` (`bge-reranker-base`)** | 44 | 17 | 38.6% | 0.25 | 120.0 s | 153.0 s | 104.0 s / 160.0 s (`0` err) | — |
| **`LAW_API_RERANK=false` (BM25-cached RRF)** | **828** | **9** | **1.09%** | **5.13** | **1.6 s** | **4.2 s** | **1.6 s / 3.6 s (`0` err)** | **340 ms (`0` err)** |

### Architectural synthesis
`bge-reranker-base` lifts early-rank retrieval precision (**+3.7 pp** on `Hit@1` `0.6852 → 0.7222` and `Hit@3` `0.7963 → 0.8333`, and **+3.1 pp** on `MRR@5` `0.7469 → 0.7778`), making it valuable for low-concurrency precision-focused UIs or the `bento-canary` profile. However, at `top_k=5` under 50-user concurrency on CPU, hybrid dense + cached BM25 RRF (`LAW_API_RERANK=false`) achieves identical `Hit@5` (`0.8333`), higher RAGAS faithfulness (`0.7855` vs `0.7547`), 65x lower retrieval latency (`37.0 ms` vs `2,393.2 ms`), and **20.5x higher serving throughput (`5.13 RPS` vs `0.25 RPS`)**.
