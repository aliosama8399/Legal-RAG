# Legal-RAG — Enterprise Multi-Tenant Legal AI Platform

Multi-tenant, retrieval-augmented QA SaaS platform over the **Egyptian Civil Code**
(and tenant-uploaded bilingual PDFs). Supports commercial LLM APIs (`openai` / ChatGPT,
`gemini`, `claude` / `anthropic`, `openrouter`, `groq`, `deepseek`), self-hosted engines
(`vllm`, `ollama`, `local`), and a zero-dependency CPU `mock` mode for CI/local runs.

The RAG path is: tenant auth & rate limit → query contextualization → hybrid retrieval
(Qdrant cosine search + lexical BM25/article lookup fused via RRF) → cross-encoder
rerank → citation-grounded prompt → configurable LLM provider → PII guardrail → answer
(plus usage metering, audit logs, Langfuse traces, and provider-level Ragas/live eval).

---

## Quickstart & Running Modes

### 3-command quickstart (Docker, CPU only — no GPU or keys required)

```bash
cp .env.example .env                                         # 1. config (defaults to CPU mock mode — zero edits needed)
COMPOSE_PROFILES=cpu docker compose up -d --build --wait     # 2. qdrant + bento-api-cpu (+ ollama) on :8000, auto-seeds corpus
curl -X POST http://localhost:8000/api/v1/ask -H 'Content-Type: application/json' \
  -d '{"question":"What are the grounds for contract nullity?","top_k":5}'   # 3. ask
```

On first boot over an empty Qdrant volume, `bento-api-cpu` (`LAW_API_AUTO_SEED_CORPUS=true`)
automatically seeds all 1,149 articles / 1,366 Egyptian Civil Code chunks (`data/dvc_remote`).
`CPU_LLM_PROVIDER=mock` needs no keys; `gemini` / `openai` use `LAW_API_LLM_API_KEY` (or
`GEMINI_API_KEY` / `OPENAI_API_KEY`); `ollama` pulls `CPU_LLM_MODEL` into the bundled `ollama`
container. The GPU path (`COMPOSE_PROFILES=gpu`) swaps in vLLM (`Qwen/Qwen2.5-1.5B-Instruct`, NF4).

### Option A: Clean Machine / CPU-Only Mock Mode (No GPU or External Keys Needed)

```bash
# 1. install Python dependencies
uv sync

# 2. run locally without a GPU or external API keys (auto-seeds corpus if Qdrant is empty)
LAW_API_LLM_PROVIDER=mock LAW_API_RERANK=false LAW_API_AUTO_SEED_CORPUS=true uv run uvicorn law_api.main:app --host 127.0.0.1 --port 8000

# 3. optional: start the SaaS React workspace UI (in a second terminal)
cd frontend && npm ci && npm run dev   # http://localhost:5173
```

### Option B: Cloud LLM Providers (OpenAI / ChatGPT, Gemini, Claude, OpenRouter, Groq, DeepSeek)

Configure your provider and key in `.env` (copied from `.env.example`) for **serving** and/or **evaluation judging**:

```env
# Serving generation (/api/v1/ask, /api/v1/conversations/.../messages)
LAW_API_LLM_PROVIDER=openai          # openai, gemini, anthropic, claude, openrouter, groq, deepseek, vllm, ollama, local, mock
LAW_API_LLM_MODEL=gpt-4o-mini        # e.g. gemini-2.0-flash, claude-3-5-sonnet-latest, Qwen/Qwen2.5-1.5B-Instruct
LAW_API_LLM_API_KEY=sk-...           # or set OPENAI_API_KEY / GEMINI_API_KEY / ANTHROPIC_API_KEY

# Evaluation & LLM-as-Judge (eval.ragas_eval, eval.dataset, and /ask?evaluate=true)
LAW_API_EVAL_GENERATION_PROVIDER=openai
LAW_API_EVAL_GENERATION_MODEL=gpt-4o-mini
LAW_API_EVAL_JUDGE_PROVIDER=gemini
LAW_API_EVAL_JUDGE_MODEL=gemini-2.5-flash
LAW_API_EVAL_JUDGE_API_KEY=...
```

### Option C: Full Docker Compose Stack (vLLM + Qdrant + BentoML + UI)

```bash
# 1. configure — copy .env.example to .env and set secrets/keys
cp .env.example .env

# 2. build the lockfile if pyproject changed, then start the core stack
uv lock
docker compose up -d --build

# 3. ingest a document (async SaaS job -> 202 Accepted)
curl -X POST http://localhost:8000/api/v1/documents/ingest \
  -H 'Idempotency-Key: init-civil-code-v1' \
  -F "file=@src/data/raw/egyptian_civil_code.pdf"
# poll job progress:
curl http://localhost:8000/api/v1/documents/jobs/<job_id>

# (or legacy two-step synchronous upload + embed):
# curl -X POST http://localhost:8000/api/v1/documents/upload -F "file=@src/data/raw/egyptian_civil_code.pdf"
# curl -X POST http://localhost:8000/api/v1/documents/1/embed

# 4. ask (non-streaming)
curl -X POST http://localhost:8000/api/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What are the grounds for contract nullity?","top_k":5}'

# 4b. ask (streaming — tokens arrive progressively)
curl -N -X POST http://localhost:8000/api/v1/ask/stream \
  -H 'Content-Type: application/json' \
  -d '{"question":"Who is liable for damages caused by a thing?","top_k":5}'
```

### Quality Gates & Tests

```bash
uv run ruff check src tests
uv run pytest -q
cd frontend && npm run build
```

---

## Enterprise SaaS Capabilities

- **Multi-Tenancy, Auth & RBAC (`org_...`):** Set `LAW_API_AUTH_REQUIRED=true` in production to enforce strict authentication (`false` by default for backwards compatibility when unauthenticated; supplied tokens/keys are always validated and tenant-isolated).
  - JWT Bearer authentication: `POST /api/v1/auth/register`, `POST /api/v1/auth/login`, `GET /api/v1/auth/me`.
  - Scoped API keys (`lrag_live_...`, SHA-256 hashed at rest): `POST/GET/DELETE /api/v1/tenants/api-keys`.
  - Roles: `owner`, `admin`, `attorney`, `viewer`.
- **Metering, Rate Limiting & Audit Trail:**
  - Sliding-window rate limiter (`LAW_API_RATE_LIMIT_RPM`) emitting `X-RateLimit-*` and `X-Request-ID` headers (`429` on exhaustion) plus RFC 9457 Problem Details JSON errors.
  - Token + USD cost ledger (`GET /api/v1/tenants/usage`) and immutable SOC2 audit log (`GET /api/v1/tenants/audit-logs`).
- **Async Document Ingestion & Lifecycle:**
  - `POST /api/v1/documents/ingest` (`202 Accepted`) with `Idempotency-Key` deduplication and per-job status polling (`GET /api/v1/documents/jobs/{job_id}`).
  - Tenant-scoped `GET /api/v1/documents` and `DELETE /api/v1/documents/{document_id}`.
- **Hybrid Legal RAG, Conversations & Feedback:**
  - `LAW_API_HYBRID_SEARCH=true` combines dense vector cosine similarity with lexical BM25 + exact Egyptian Civil Code article matching (`Article N` / `المادة N`) via Reciprocal Rank Fusion (RRF), plus repealed-article de-prioritization.
  - Multi-turn threads via `/api/v1/conversations` and user satisfaction scoring via `POST /api/v1/feedback`.

---

## Live evaluation (per request)

The batch pipeline scores the model offline. This scores **one served request**,
so a regression is visible on the request that caused it.

Two halves, split by cost:

- **Retrieval scoring is arithmetic** — `hit@k` and reciprocal rank against a gold
  article. No LLM, no GPU, effectively free. This is how you evaluate the
  *retrieval* model in production.
- **Answer scoring is LLM-as-judge** — opt-in per request, defaults to
  `faithfulness` + `answer_relevancy`. Costs a real generation call.

```bash
# retrieval only — free, instant
curl -X POST http://localhost:8000/api/v1/ask -H 'Content-Type: application/json' \
  -d '{"question":"What are the grounds for contract nullity?","top_k":5,"expected_article":450}'
```

```json
"live_eval": {
  "hit_at_k": 1.0, "reciprocal_rank": 0.5, "retrieved_ranks": [2],
  "faithfulness": null, "answer_relevancy": null, "duration_seconds": 0.0
}
```

```bash
# add the judge (~9s on a 1.5B)
-d '{"question":"...","evaluate":true,"eval_metrics":["faithfulness"]}'
```

`/ask/stream` supports both and emits a trailing `{"type":"eval", ...}` event, so
the answer still streams at full speed while the judge runs afterwards. The UI has
a **live judge eval** checkbox and a **gold article** field for exactly this.

Scores land in three places: the response, the `rag_live_eval_score` gauge (shown
on the Grafana dashboard), and as Langfuse scores on the trace of that request.

These run inline rather than in a background task, because BentoML drives the
ASGI app on a per-request event loop — a task started during a request never runs
again. The cost is reported in `duration_seconds` rather than hidden.

---

## Web UI

The UI is **not** a FastAPI route. It is a separate React + Vite build served by
nginx, which reverse-proxies `/api` to `bento-api`. That keeps the bento image
free of a JS toolchain, and puts the canary traffic split in the same place.

```bash
docker compose up -d bento-api        # the API must be up first
docker compose --profile ui up -d --build frontend
```

Then open **http://localhost:8080**.

What it does:

- **Ask** — streams tokens progressively over SSE, exactly like `curl -N`.
- **Sources** — citation and rerank score per retrieved chunk.
- **Ingest** — upload a PDF and embed it without leaving the page.
- **History** — recent questions, click to re-run.
- **Live metrics** — the Ragas faithfulness gauge with the 0.80 gate shown as
  pass/fail, plus drift, token and PII counts read from `/api/v1/metrics`.

During development, run Vite directly with hot reload instead:

```bash
cd frontend && npm install && npm run dev   # http://localhost:5173
```

---

## The five components

```mermaid
flowchart LR
    subgraph client["Client"]
        UI["React UI<br/>nginx :8080"]
        CLI["curl / Locust"]
    end

    subgraph serving["Serving"]
        API["BentoML + FastAPI<br/>async /ask, /ask/stream<br/>bento-api :8000"]
    end

    subgraph generation["Generation"]
        VLLM["vLLM<br/>Qwen2.5-1.5B-Instruct<br/>FP16 or NF4 4-bit"]
        GUARD["PII guardrail<br/>presidio"]
    end

    subgraph retrieval["Retrieval + storage"]
        EMB["Embedding<br/>sentence-transformers"]
        XD["Cross-encoder rerank<br/>bge-reranker-base"]
        QD[("Qdrant<br/>cosine, law_chunks")]
    end

    subgraph evaluation["Evaluation"]
        DS["QA dataset<br/>54 questions"]
        RET["retrieval_eval<br/>hit_rate / MRR / recall"]
        RAG["ragas_eval<br/>4 metrics"]
        MLF[("MLflow<br/>:5000")]
    end

    subgraph observability["Observability"]
        LF["Langfuse v4<br/>self-hosted :3000"]
        PROM["Prometheus<br/>:9090"]
        GRAF["Grafana<br/>:9091"]
        AM["Alertmanager<br/>:9094"]
    end

    CLI --> API
    UI --> API
    API --> EMB --> QD
    QD --> XD --> API
    API --> VLLM --> GUARD --> API
    API -. "traces" .-> LF
    API -. "/metrics" .-> PROM --> GRAF
    PROM --> AM
    DS --> RET --> MLF
    DS --> RAG --> MLF
    RAG -. "traces + scores" .-> LF
    RAG -. "gauges" .-> PROM
```

---

## Models & Providers

| Role | Default Local Model | Supported Providers (`*_PROVIDER`) |
|---|---|---|
| Generation (`/ask`, `/conversations`) | `Qwen/Qwen2.5-1.5B-Instruct` (`vllm`, port `8001` host / `8000` docker) | `openai` (ChatGPT), `gemini`/`google`, `anthropic`/`claude`, `openrouter`, `groq`, `deepseek`, `vllm`, `ollama`, `local`, `mock` |
| Embedding | `arabert-all-nli-triplet-matryoshka` (768d) | `gate-arabert-v1`, `arabert-all-nli-triplet-matryoshka`, `bge-m3` (`sentence-transformers`, in-process) |
| Reranking | `BAAI/bge-reranker-base` | `bge-reranker-base`, `bge-reranker-v2-m3` (cross-encoder, CPU/GPU) |
| Live & Ragas Judge | configurable via `LAW_API_EVAL_JUDGE_PROVIDER` | `openai`, `gemini`/`google`, `anthropic`/`claude`, `openrouter`, `groq`, `deepseek`, `vllm`, `ollama`, `local`, `mock` |

### Quantization: 4-bit, and why not AWQ

The checklist asks for AWQ-4bit. **AWQ cannot run on this machine.** Its `marlin`
kernels require `sm_80+` (Ampere or newer); this is a GTX 1660 Ti, `sm_75`
(Turing). Attempting it crashes vLLM at startup.

What does work on Turing is **bitsandbytes NF4**, applied in flight:

```bash
# .env
VLLM_QUANTIZATION=bitsandbytes
VLLM_LOAD_FORMAT=bitsandbytes
```

That is genuine 4-bit inference and it is what the A/B and latency numbers below
were measured with. It reduces VRAM, which on this card buys a larger KV cache
and therefore more concurrency — but expect latency to be **equal or slightly
worse** than FP16 for a model this small, because the dequantisation cost is not
free. The honest framing is memory footprint, not speed.

Measure it yourself rather than trusting that paragraph:

```bash
python -m scripts.latency_bench --label fp16
# switch to the 4-bit settings, `docker compose up -d vllm`, then:
python -m scripts.latency_bench --label nf4-4bit
# writes data/eval/latency_report.md
```

Quality gate for the switch — a >0.03 faithfulness drop fails the build:

```bash
python -m eval.ragas_eval --metrics faithfulness   # FP16  -> latest_scores.json
# switch to 4-bit, restart, rerun
python -m scripts.quantization_ab --baseline data/eval/scores_fp16.json \
    --candidate data/eval/scores_nf4.json
```

---

## Compose profiles

The default `up` is three containers. Everything else is opt-in, because the full
stack on a 12-core / 16 GB machine will saturate the CPU.

| Profile | Adds | Command |
|---|---|---|
| `cpu` *(default in `.env.example`)* | `qdrant`, `ollama`, `bento-api-cpu` | `COMPOSE_PROFILES=cpu docker compose up -d` |
| `gpu` | `qdrant`, `vllm`, `bento-api` | `COMPOSE_PROFILES=gpu docker compose up -d` |
| `ui` | `frontend` — React + nginx on :8080 | `docker compose --profile ui up -d` |
| `canary` | `bento-canary` on :8002 | `docker compose --profile canary up -d` |
| `tracking` | `mlflow` on :5000 | `docker compose --profile tracking up -d` |
| `metrics` | `prometheus`, `grafana`, `alertmanager` | `docker compose --profile metrics up -d` |
| `langfuse` | 6 tracing services on :3000 | `docker compose --profile langfuse up -d` |
| `eval` | one-shot `eval-job` + `airflow` | `docker compose --profile eval run --rm eval-job` |
| `airflow` | Apache Airflow monthly scheduler & UI on :8085 | `docker compose --profile airflow up -d` |
| `loadtest` | one-shot 50-user Locust run | `docker compose --profile loadtest run --rm loadtest` |
| `datastores` | `postgres` (only for the PostgreSQL storage provider) | `docker compose --profile datastores up -d` |

---

## Evaluation

Ragas runs against the QA dataset (`data/eval/qa_dataset.jsonl`, 54 questions).
Four canonical metrics by default: `faithfulness`, `answer_relevancy`,
`context_precision`, `context_recall`.

### Latest measured results (54 questions, vLLM Qwen2.5-1.5B generator + judge, top_k=5)

| Metric | Winner (`reranker=none`) | `bge-reranker-base` | Delta | Gate |
|---|---|---|---|---|
| Ragas faithfulness | **0.7855** | 0.7547 | -0.0308 | ≥ 0.75 (CI + Airflow) |
| Ragas answer_relevancy | **0.7451** | 0.7347 | -0.0104 | — |
| Hit@5 (`arabert-all-nli-triplet-matryoshka`) | **0.8333** | **0.8333** | 0.0000 | ≥ 0.70 |
| MRR@5 (`arabert-all-nli-triplet-matryoshka`) | 0.7469 | **0.7778** | **+0.0309** | — |
| Retrieval latency (`k=5`, avg / p95) | **37.0 ms / 53.8 ms** | 2,393.2 ms / 3,125.5 ms | **64.6x faster** | — |

| Embedding model | Reranker | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@5 | Avg Query |
|---|---|---|---|---|---|---|---|
| `arabert-all-nli-triplet-matryoshka` | `none` | 0.6852 | 0.7963 | 0.8333 | 0.8519 | 0.7469 | **37.0 ms** (`k=5`) |
| `arabert-all-nli-triplet-matryoshka` | `bge-reranker-base` | **0.7222** | **0.8333** | 0.8333 | 0.8519 | **0.7778** | 2,393.2 ms (`k=5`) |
| `gate-arabert-v1` | `none` | 0.4259 | 0.7222 | 0.8333 | **0.8889** | 0.5836 | — |

Full report (including per-`top_k` latency and ablation): [`data/eval/evaluation_report.md`](data/eval/evaluation_report.md),
scores: [`data/eval/latest_scores.json`](data/eval/latest_scores.json).
The 7-config chunking sweep (`python -m eval.chunk_sweep`) logs every run to MLflow and
registers the winner as **`legal-rag-retriever-config@champion`** in the MLflow Model Registry.

```bash
docker compose --profile tracking up -d mlflow
docker compose --profile langfuse up -d

# CPU-only retrieval sweep (embedding models x top_k) — no GPU needed
docker compose --profile eval run --rm eval-job python -m eval.retrieval_eval

# GPU stage: generate answers, then score them
docker compose --profile eval run --rm eval-job python -m eval.ragas_eval --top-k 5

# fast smoke test while iterating
docker compose --profile eval run --rm eval-job python -m eval.ragas_eval --limit 2
```

### Automated Monthly & Manual Airflow Orchestration

The evaluation pipeline is scheduled in Apache Airflow via [`dags/legal_rag_monthly_evaluation_dag.py`](dags/legal_rag_monthly_evaluation_dag.py) (`dag_id="legal_rag_monthly_eval"`, schedule `0 0 1 * *` — automatic on the 1st of each month, with manual trigger support):

1. `verify_corpus_and_dataset` → validates `law_chunks.jsonl` and `qa_dataset.jsonl`
2. `compute_embedding_drift` → computes query cosine drift (`latest_drift.json`)
3. `run_monthly_rag_evaluation` → runs retrieval + chunk sweep + Ragas evaluation (`evaluation_report.md`, `latest_scores.json`, MLflow, Langfuse)
4. `verify_quality_gate` → checks faithfulness (`>= 0.75`), Hit@5 (`>= 0.70`), and drift thresholds

```bash
# Start Airflow UI & monthly scheduler (http://localhost:8085)
docker compose --profile airflow up -d

# Trigger manually from Airflow CLI (optional JSON overrides: limit, skip_ragas, skip_chunks)
docker compose --profile airflow exec airflow airflow dags trigger legal_rag_monthly_eval --conf '{"limit": 5}'

# Inspect or run the exact DAG manually without Docker / Airflow server:
python dags/legal_rag_monthly_evaluation_dag.py --dry-run
python dags/legal_rag_monthly_evaluation_dag.py --manual --skip-chunks --skip-ragas
```

**Runtime warning:** the judge is the same 1.5B engine as generation, and
`context_precision` / `context_recall` each cost several long structured
generations per question. The full four-metric run over 54 questions takes
hours. Use `--limit` while iterating and run the full set unattended.

Output: `data/eval/evaluation_report.md`, MLflow experiment
`legal-rag-ragas-eval` (SQLite, persists in the `mlflow_data` volume, so trends
across runs are visible), and one Langfuse trace per question with its scores
attached to the trace.

### Alerting on faithfulness

`eval.ragas_eval` writes `data/eval/latest_scores.json`; the app republishes it
as the `rag_ragas_metric` gauge every 60 s. That is what makes the quality gate
alertable at all, since Ragas itself lives in MLflow and cannot be scraped.

```
rag_ragas_metric{metric="faithfulness"} < 0.80   ->  Alertmanager webhook
```

Set `ALERT_WEBHOOK_URL` in `.env` (Slack, Discord, Teams or PagerDuty all
accept a generic incoming webhook). With it empty the rules still evaluate and
log, so you can verify them before wiring a destination.

---

## Observability

| Signal | Where |
|---|---|
| Per-request trace with `span` → `retriever` → `generation` | Langfuse, :3000 |
| Token counts per model | `rag_llm_tokens_total` |
| Request rate, latency, TTFT, PII redactions | `rag_requests_total`, `rag_ask_latency_seconds`, `rag_first_token_latency_seconds`, `rag_pii_redactions_total` |
| Cost per hour | Grafana dashboard "Legal-RAG — observability" |
| Embedding drift vs baseline | `rag_embedding_drift_delta` |

Grafana needs `--profile metrics`; the dashboard and its Prometheus datasource
are provisioned automatically, so it is useful on first load.

### Why some panels read zero

Prometheus counters live in the serving process, so **every rebuild or restart of
`bento-api` resets them to zero** (`rag_requests_total`, tokens, PII). History
is not lost: Prometheus keeps its own time series, so `rate()`-based panels keep
working, and the dashboard's "API process uptime" panel shows when the last reset
happened. Until new traffic arrives, rate panels like "questions asked / hour"
read `0` — that is a correct reading of an idle hour, not a broken pipeline.

Gauges (live evaluation, drift, Ragas) are published from files on disk, so they
are restored on the next Prometheus scrape after a restart:

| Gauge | Source file | Written by |
|---|---|---|
| `rag_live_eval_score` | `data/runtime/latest_live_eval.json` | the API, on every evaluated request |
| `rag_ragas_metric` | `data/eval/latest_scores.json` | the Ragas evaluation job |
| `rag_embedding_drift_*` | `data/eval/latest_drift.json` | `scripts/embedding_drift.py` |

`data/eval` is mounted **read-only** into the API on purpose, so evaluation
evidence stays immutable to the serving process; that is why live scores live in
`data/runtime` instead. `GET /api/v1/metrics` returns an `X-Eval-Bridge` header
reporting what the bridge found, e.g. `scores=missing published=0 live=found:4`.

The Ragas panels are fed by the committed `latest_scores.json` from the real
54-question run above (faithfulness 0.785).

![Grafana Observability Dashboard](docs/assets/grafana_dashboard.png)

### Embedding drift baseline

Drift is a **drop against the baseline's own mean cosine**, never an absolute
similarity: the baseline questions sit about `0.85` cosine from their own centroid
even with zero drift, so an absolute "below 0.90" rule would alarm forever. The
alert fires when `rag_embedding_drift_delta < -0.05` and a baseline exists.

```bash
# create the baseline (once, after indexing and before going live)
docker compose --profile eval run --rm eval-job python -m scripts.embedding_drift --set-baseline

# score the questions against it (safe to run on a schedule)
docker compose --profile eval run --rm eval-job python -m scripts.embedding_drift
```

Run it on the host (`python -m scripts.embedding_drift --set-baseline`) only when
the embedding model and Qdrant are reachable from the host; the container command
above always is. Re-create the baseline after any intentional re-embedding, since
the baseline records the distribution the index was built for.

---

## Operations

**Batch re-index** — drives upload → chunk → embed → verify for every PDF in a
directory, idempotent:

```bash
python -m scripts.reindex --dir storage/uploads
python -m scripts.reindex --dir storage/uploads --dry-run
```

**Load test & 50-user reranker serving ablation** — 50 concurrent users (`-u 50 -r 5 -t 2m`), artifacts in [`reports/`](reports/), plus a live interactive Locust Web Dashboard at **`http://localhost:8089`** (`locust-ui` service):

```bash
docker compose --profile metrics up -d locust-ui    # live dashboard on http://localhost:8089
docker compose --profile loadtest run --rm loadtest   # headless 50-user report -> reports/
# reports/locust_report.html, reports/locust_report_stats.csv
```

![Locust 50-User Load Test Dashboard](docs/assets/locust_dashboard.png)

With Qdrant's in-memory BM25 index cache (`QdrantProvider`, cutting warm `/search` from `11.88 s` on cold scroll to `0.12 s`) and SaaS persistence, the upgraded **22-endpoint Enterprise SaaS workload** (auth registration/login JWT, API keys, usage/audit logs, conversations/messages, documents, history, feedback, hybrid search, RAG `/ask`, SSE `/ask/stream`, health, metrics across 4 concurrent personas at **50 users**) sustains **8.66 RPS** with **0.09% failure rate (99.91% success)** — compared to the earlier 3-endpoint RAG-only reranker-ON (`bge-reranker-base`) vs. reranker-OFF baseline:

| Workload & Config (`50 users`, `2m`) | Endpoint | Requests | Failures | RPS | p50 | p95 | p99 |
|---|---|---|---|---|---|---|---|
| **Full SaaS (22 endpoints, `LAW_API_RERANK=false`)** | `POST /api/v1/search` | 102 | 0 (0.0%) | 0.83 | 8,000 ms | 15,000 ms | 16,000 ms |
| (`locust_report_stats.csv`) | `POST /api/v1/ask/stream` | 7 | 0 (0.0%) | 0.06 | 5,100 ms | 6,500 ms | 6,500 ms |
| | `POST /api/v1/ask` | 2 | 0 (0.0%) | 0.02 | 48,000 ms | 48,000 ms | 48,000 ms |
| | `POST /api/v1/conversations/{id}/messages` | 4 | 0 (0.0%) | 0.03 | 44,000 ms | 44,000 ms | 44,000 ms |
| | Auth/JWT (`/register`, `/login`, `/me`) | 139 | 0 (0.0%) | 1.13 | 2.0–8.8 s | 3.9–15.0 s | 5.3–15.0 s |
| | Tenants (`/api-keys`, `/usage`, `/audit-logs`) | 313 | 0 (0.0%) | 2.53 | 1.8–4.2 s | 4.0–6.7 s | 4.3–7.2 s |
| | Workspace (`/documents`, `/conversations*`, `/feedback`, `/history`) | 386 | 0 (0.0%) | 3.13 | 1.7–6.0 s | 4.0–12.0 s | 4.4–14.0 s |
| | Ops (`/health`, `/health/ready`, `/metrics`) | 116 | 1 (0.86%) | 0.94 | 1.9–2.4 s | 4.1–4.8 s | 4.3–11.0 s |
| | **Aggregated (22 endpoints)** | **1,069** | **1 (0.09%)** | **8.66** | **2,600 ms** | **10,000 ms** | **15,000 ms** |
| **RAG-only (`LAW_API_RERANK=true`, `bge-reranker-base`)** | `POST /api/v1/search` | 27 | 0 (0.0%) | 0.15 | 104,000 ms | 160,000 ms | 165,000 ms |
| (`locust_rerank_on_stats.csv`) | `POST /api/v1/ask` | 17 | 17 (100% 120s timeout) | 0.10 | 120,000 ms | 120,000 ms | 120,000 ms |
| | **Aggregated** | **44** | **17 (38.6%)** | **0.25** | **120,000 ms** | **153,000 ms** | **171,000 ms** |

**Engineering takeaway:** Enabling `bge-reranker-base` improves top-1/top-3 ranking precision (`+3.7 pp` `Hit@1` and `Hit@3`), so it stays enabled on `bento-canary` (`--profile canary`) and in GPU-accelerated deployments. For single-node CPU-bound retrieval (`top_k=5`), `LAW_API_RERANK=false` delivers identical `Hit@5` (`0.8333`), higher RAGAS faithfulness (`0.7855` vs `0.7547`), **64.6x** faster single-query retrieval, and **99.91% reliability** (`8.66 RPS`, `0.09%` errors) across all 22 SaaS endpoints at 50 concurrent users.

**Canary rollout** — `bento-canary` runs the same app with a different
*retrieval* configuration. It deliberately shares the single vLLM engine,
because a 6 GB card cannot host two. The frontend's nginx shifts traffic with
`split_clients`:

```bash
docker compose --profile canary --profile ui up -d
CANARY_SPLIT_PERCENT=10    # .env, then restart frontend
```

Both variants write their own Langfuse traces, tagged with an
`X-Canary-Variant` header, so Ragas quality can be compared before widening the
split. `CANARY_SPLIT_PERCENT=0` disables it.

### Data versioning (DVC & remotes)

Raw PDF sources and processed JSONL corpus artifacts (`src/data/raw/egyptian_civil_code.pdf.dvc`, `dvc.yaml`, `dvc.lock`) are versioned with DVC and three remotes configured in [`.dvc/config`](.dvc/config):

| Remote | URI | Purpose |
|---|---|---|
| `gdrive` *(default)* | `gdrive://1OoII14Uhxx0-sGC-0cANZnGUcpLPfmg1` | Google Drive remote (requires a custom Google Cloud `gdrive_client_id` + OAuth login, as Google blocks DVC's legacy shared default client) |
| `github_http` | `https://raw.githubusercontent.com/aliosama8399/Legal-RAG/main/data/dvc_remote` | Zero-auth HTTPS fallback for remote `dvc pull -r github_http` |
| `repo_cache` | `../data/dvc_remote` | Local repository cache used by CI & fresh clones (`dvc pull -r repo_cache && dvc repro`) |

---

## Configuration

| Where | What |
|---|---|
| `config/providers.yaml` | non-secret settings: providers, models, chunking, top_k, reranking |
| `.env` | every secret, plus the Langfuse keys and compose toggles |
| `docker-compose.yml` | references `${VAR}` only — it holds no defaults, so a missing secret fails loudly instead of silently becoming `password` |

Non-secret configuration has exactly one home. If a value appears in both
`providers.yaml` and `.env`, the environment wins.

---

## Known limitations

- **AWQ is not available** on Turing GPUs (`sm_75`); NF4 (`bitsandbytes`) is the 4-bit path for local vLLM.
- **Local 1.5B judge noise.** When running local single-GPU vLLM, a 1.5B judge produces noisy
  Ragas scores. Set `LAW_API_EVAL_JUDGE_PROVIDER` / `EVAL_JUDGE_PROVIDER` to `openai`, `gemini`,
  or `claude` (with the matching model and API key) for reliable automated grading.
- **Retrieved-context quality is the real ceiling.** Hybrid dense + lexical RRF improves exact
  article lookups, while general semantic recall remains bounded by the configured embedder.
- Streaming redaction holds text until a scanned sentence boundary, so
  time-to-first-token is slightly worse when the guardrail is active.

---

## Session changelog & release tags

| Tag | Session | Highlights |
|---|---|---|
| `v0.1.0` | Corpus & baseline RAG | PDF → 1,149 articles / 1,366 bilingual chunks, Qdrant index, FastAPI `/ask` |
| `v0.2.0` | Serving | vLLM (NF4) generation, SSE `/ask/stream`, BentoML packaging, Docker Compose |
| `v0.3.0` | UI, guardrails & observability | React workspace, PII guardrail, Prometheus/Grafana/Alertmanager, Langfuse traces |
| `v0.4.0` | SaaS & orchestration | multi-tenant auth/rate limits, async ingest jobs, monthly Airflow evaluation DAG |
| `v1.0.0` | MLOps hardening | Typer `legal-rag` CLI, CPU compose profile, DVC remotes (GDrive + repo cache), MLflow Model Registry `@champion`, GitHub Actions CI with Ragas quality gate, 54-question eval, 50-user Locust benchmark, Grafana evidence |
