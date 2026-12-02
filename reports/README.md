# Reports

Generated artifacts live here. Nothing in this directory is committed by hand —
every file is produced by a command, so the numbers always match the code that
produced them.

## Load test & reranker ablation

- `locust_report.html` and `locust_report_stats.csv` capture the 50-user **22-endpoint Enterprise SaaS benchmark** (`LAW_API_RERANK=false`, **1,069 requests**, **1 failure / 0.09% errors**, **8.66 RPS**, `p50=2.6s`, `p95=10.0s`) across tenant auth/JWT, API keys, usage & audit logs, conversations CRUD/messages, documents, history, feedback, hybrid search, `/ask`, `/ask/stream`, health probes, and Prometheus metrics.
- `locust_rerank_off_stats.csv` and `locust_rerank_on_stats.csv` preserve both sides of the 50-concurrent-user reranker comparison (`LAW_API_RERANK=false`: `8.66 RPS`, `0.09%` errors vs `LAW_API_RERANK=true` with `bge-reranker-base` on CPU: `0.25 RPS`, `38.6%` errors, `p95=153.0s`).
- Live interactive Locust Web UI: `docker compose --profile metrics up -d locust-ui` → `http://localhost:8089`.

![Locust 50-User Load Test Dashboard](../docs/assets/locust_dashboard.png)

```bash
docker compose --profile gpu up -d bento-api
docker compose --profile loadtest run --rm loadtest
```

Then open `locust_report.html` in a browser. The run is 3 minutes with a ramp of
5 users/second, and `locustfile.py` fails any `/ask/stream` request that returns
zero tokens, so a passing report also proves streaming works under load.

To vary it:

```bash
docker compose --profile loadtest run --rm loadtest \
  python -m locust -f locustfile.py --host http://bento-api:3000 \
  --headless -u 50 -r 5 -t 5m --html reports/locust_report.html
```

## Evaluation

`../data/eval/evaluation_report.md` is the RAG evaluation report — retrieval
sweep, chunk sweep and Ragas scores, including how many questions were scored.

## Latency

`../data/eval/latency_report.md` accumulates one table per configuration, so the
before/after quantization comparison in the top-level README quotes measured
p50/p95 rather than estimates:

```bash
python -m scripts.latency_bench --label fp16
# switch .env to the 4-bit settings, restart vllm, then:
python -m scripts.latency_bench --label nf4-4bit
```
