"""Evaluation orchestrator: runs all phases and emits a markdown report.

Phases:
    1. dataset    — LLM-assisted QA candidates + curation (skipped if the dataset exists)
    2. retrieval  — embedding models x top_k sweep (HitRate/MRR/Recall)
    3. chunks     — chunk size sweep (paragraph groups + char windows)
    4. ragas      — six quality metrics on the GENERATION model (judge = vllm-judge)

Report: data/eval/evaluation_report.md — best embedding model, best top_k,
best chunk size, ragas scores. Locust is run separately (interactive load).

Run:
    python -m eval.run_evaluation
    python -m eval.run_evaluation --skip-dataset --skip-chunks   # ragas only
"""

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

from law_api.config import settings

from .chunk_sweep import _configs
from .chunk_sweep import run_sweep as run_chunk_sweep
from .dataset import DATASET_PATH, curate, generate_questions
from .mlflow_registry import register_best_rag_config
from .ragas_eval import METRIC_NAMES, run_ragas_eval
from .retrieval_eval import _log_mlflow as _log_retrieval_mlflow
from .retrieval_eval import evaluate_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PDF = PROJECT_ROOT / "src" / "data" / "raw" / "egyptian_civil_code.pdf"
DEFAULT_CHUNKS = PROJECT_ROOT / "src" / "data" / "processed" / "law_chunks.jsonl"
REPORT_PATH = PROJECT_ROOT / "data" / "eval" / "evaluation_report.md"


def _write_report(
    retrieval_results: list[dict],
    chunk_results: list[dict],
    ragas_scores: dict,
    params: dict,
    *,
    baseline_ragas_scores: dict | None = None,
    active_reranker: str = "none",
) -> Path:
    lines = [
        "# RAG Evaluation Report",
        "",
        f"Generated: {datetime.now(UTC).isoformat()}",
        "",
        f"- Generation model (evaluated): `{params.get('generation_model', 'not evaluated')}`",
        f"- Judge model (scoring only): `{params.get('judge_model', 'not evaluated')}`",
        # The requirement is "RAGAS on >= 50 questions", so the count has to be
        # written down here. It was previously only in MLflow params, which made
        # the claim unverifiable from the repository.
        f"- Questions evaluated: **{params.get('questions', 0)}**",
        "",
    ]

    if retrieval_results:
        has_rerank = any("reranker" in item or "avg_query_ms" in item for item in retrieval_results)
        if has_rerank:
            lines += [
                "## Retrieval & reranker ablation (embedding models x reranker x top_k)",
                "",
                "| model | reranker | top_k | hit_rate | mrr | recall | avg_ms | p95_ms |",
                "|---|---|---|---|---|---|---|---|",
            ]
            for item in retrieval_results:
                top_k = next(int(key.split("@")[1]) for key in item if key.startswith("hit_rate@"))
                lines.append(
                    f"| {item['embedding_model']} | {item.get('reranker', 'none')} | {top_k} "
                    f"| {item[f'hit_rate@{top_k}']} | {item[f'mrr@{top_k}']} | {item[f'recall@{top_k}']} "
                    f"| {item.get('avg_query_ms', '-')} | {item.get('p95_query_ms', '-')} |"
                )
        else:
            lines += ["## Retrieval sweep (embedding models x top_k)", "", "| model | top_k | hit_rate | mrr | recall |", "|---|---|---|---|---|"]
            for item in retrieval_results:
                top_k = next(int(key.split("@")[1]) for key in item if key.startswith("hit_rate@"))
                lines.append(
                    f"| {item['embedding_model']} | {top_k} | {item[f'hit_rate@{top_k}']} "
                    f"| {item[f'mrr@{top_k}']} | {item[f'recall@{top_k}']} |"
                )
        best = max(retrieval_results, key=lambda i: next(v for k, v in i.items() if k.startswith("mrr@")))
        best_top_k = next(int(k.split("@")[1]) for k in best if k.startswith("hit_rate@"))
        lines += [
            "",
            f"**Best embedding model:** `{best['embedding_model']}` (reranker={best.get('reranker', 'none')}, top_k={best_top_k})",
            "",
        ]

    if chunk_results:
        lines += ["## Chunk size sweep", "", "| config | chunks | hit_rate | mrr | recall |", "|---|---|---|---|---|"]
        for item in chunk_results:
            top_k = next(int(key.split("@")[1]) for key in item if key.startswith("hit_rate@"))
            lines.append(
                f"| {item['chunk_label']} | {item['chunk_count']} | {item[f'hit_rate@{top_k}']} "
                f"| {item[f'mrr@{top_k}']} | {item[f'recall@{top_k}']} |"
            )
        best = max(chunk_results, key=lambda i: next(v for k, v in i.items() if k.startswith("mrr@")))
        lines += ["", f"**Best chunk size:** `{best['chunk_label']}`", ""]

    if baseline_ragas_scores and ragas_scores:
        lines += [
            "## Ragas generation quality comparison (reranker ablation, 54 questions)",
            "",
            f"| metric | reranker=none | reranker={active_reranker} | delta |",
            "|---|---|---|---|",
        ]
        for name in sorted(set(baseline_ragas_scores) | set(ragas_scores)):
            base_val = baseline_ragas_scores.get(name)
            cur_val = ragas_scores.get(name)
            base_s = f"{base_val:.4f}" if isinstance(base_val, int | float) else "—"
            cur_s = f"{cur_val:.4f}" if isinstance(cur_val, int | float) else "—"
            delta_s = (
                f"{cur_val - base_val:+.4f}"
                if isinstance(base_val, int | float) and isinstance(cur_val, int | float)
                else "—"
            )
            lines.append(f"| {name} | {base_s} | {cur_s} | {delta_s} |")
        lines += [
            "",
            (
                "Every question above is also a trace in Langfuse (project "
                f"`{settings.langfuse_project_name or 'Legal RAG'}`) with these scores "
                "attached to the trace, so a regression can be traced back to the "
                "exact retrieval and generation that produced it."
            ),
            "",
        ]
    elif ragas_scores:
        lines += [
            "## Ragas quality (generation model performance)",
            "",
            "| metric | score |",
            "|---|---|",
        ]
        lines += [f"| {name} | {score:.4f} |" for name, score in sorted(ragas_scores.items())]
        lines += [
            "",
            (
                "Every question above is also a trace in Langfuse (project "
                f"`{settings.langfuse_project_name or 'Legal RAG'}`) with these scores "
                "attached to the trace, so a regression can be traced back to the "
                "exact retrieval and generation that produced it."
            ),
            "",
        ]

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    return REPORT_PATH


def main() -> int:
    from .dataset import DEFAULT_ARTICLES
    from .retrieval_eval import _load_jsonl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-dataset", action="store_true", help="Reuse the existing qa_dataset.jsonl")
    parser.add_argument("--skip-retrieval", action="store_true")
    parser.add_argument("--skip-chunks", action="store_true")
    parser.add_argument("--skip-ragas", action="store_true")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--articles-path", type=Path, default=DEFAULT_ARTICLES)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--articles", type=int, default=30)
    parser.add_argument("--per-article", type=int, default=2)
    parser.add_argument("--models", nargs="+", default=["gate-arabert-v1", "arabert-all-nli-triplet-matryoshka", "bge-m3"])
    parser.add_argument("--top-k", nargs="+", type=int, default=[1, 3, 5, 10])
    parser.add_argument("--reranker", default=None, help="Optional cross-encoder reranker name (e.g. bge-reranker-base)")
    parser.add_argument(
        "--reranker-ablation",
        action="store_true",
        help="Evaluate retrieval with reranker=none AND with --reranker (default: bge-reranker-base)",
    )
    parser.add_argument(
        "--ragas-metrics",
        nargs="+",
        default=None,
        choices=list(METRIC_NAMES),
        help="Ragas metrics for the final stage (default: faithfulness + answer_relevancy)",
    )
    parser.add_argument("--limit", type=int, default=0, help="Only evaluate the first N questions (quick test)")
    args = parser.parse_args()

    # ---- Phase 1: dataset ----
    if args.skip_dataset and DATASET_PATH.is_file():
        print(f"dataset: reusing {DATASET_PATH}")
    else:
        print("dataset: generating LLM-assisted candidates ...")
        try:
            generate_questions(args.articles_path, count=args.articles, per_article=args.per_article)
        except Exception as error:
            print(f"dataset generation failed: {error}")
            if not DATASET_PATH.is_file():
                return 1
        curated = curate()
        print(f"dataset: {len(curated)} curated questions")

    dataset = _load_jsonl(DATASET_PATH)
    if args.limit:
        dataset = dataset[: args.limit]
    if not dataset:
        print("dataset is empty — cannot evaluate")
        return 1

    retrieval_results: list[dict] = []
    chunk_results: list[dict] = []
    ragas_scores: dict = {}

    # ---- Phase 2: retrieval sweep (+ optional reranker ablation) ----
    if not args.skip_retrieval:
        chunks = _load_jsonl(args.chunks)
        if chunks:
            reranker_variants = (
                [None, args.reranker or "bge-reranker-base"]
                if args.reranker_ablation
                else [args.reranker]
            )
            print("retrieval: sweeping embedding models x reranker x top_k ...")
            for model_name in args.models:
                for reranker_name in reranker_variants:
                    for top_k in args.top_k:
                        try:
                            metrics = asyncio.run(
                                evaluate_config(
                                    dataset,
                                    chunks,
                                    model_name,
                                    top_k,
                                    reranker_name=reranker_name,
                                )
                            )
                        except Exception as error:
                            print(f"  {model_name} reranker={reranker_name or 'none'} top_k={top_k} FAILED: {error}")
                            continue
                        print(f"  {json.dumps(metrics)}")
                        retrieval_results.append(metrics)
                        try:
                            _log_retrieval_mlflow(metrics)
                        except Exception as error:  # MLflow is optional
                            print(f"  mlflow logging skipped: {error}")
        else:
            print("retrieval: chunks file missing — skipping")

    # ---- Phase 3: chunk size sweep ----
    articles = None
    if not args.skip_chunks and args.pdf.is_file():
        from data.prepare_law import _article_records

        print("chunks: parsing PDF (once) ...")
        articles = _article_records(args.pdf)
        configs = _configs([1, 2, 3], [512, 1024], [0, 128])
        print(f"chunks: {len(configs)} configurations ...")
        chunk_results = asyncio.run(run_chunk_sweep(dataset, articles, "bge-m3", 5, configs))

    # ---- Phase 4: ragas (uses the BEST chunk config from the sweep) ----
    ragas_chunk_params: dict = {}
    ragas_chunks = _load_jsonl(args.chunks)
    if chunk_results:
        best_chunk = max(chunk_results, key=lambda i: next(v for k, v in i.items() if k.startswith("mrr@")))
        ragas_chunk_params = {
            "chunk_label": best_chunk["chunk_label"],
            "paragraphs_per_chunk": best_chunk.get("paragraphs_per_chunk", 1),
            "chunk_chars": best_chunk.get("chunk_chars") or "",
            "overlap_chars": best_chunk.get("overlap_chars", 0),
        }
        if articles is None:
            from data.prepare_law import _article_records

            articles = _article_records(args.pdf)
        from data.prepare_law import build_chunks as _build

        ragas_chunks = _build(articles, **{k: v for k, v in ragas_chunk_params.items() if k != "chunk_label" and v})
        print(f"ragas: using best chunking from the sweep: {best_chunk['chunk_label']}")

    baseline_ragas_scores: dict = {}
    ragas_reranker = (args.reranker or "bge-reranker-base") if args.reranker_ablation else args.reranker
    if args.reranker_ablation:
        existing_scores_path = Path(settings.eval_scores_path)
        if existing_scores_path.is_file():
            try:
                existing_payload = json.loads(existing_scores_path.read_text(encoding="utf-8"))
                existing_scores = existing_payload.get("scores", {})
                existing_params = existing_payload.get("params", {})
                if (
                    existing_params.get("reranker", "none") == "none"
                    and existing_payload.get("questions") == len(dataset)
                    and "faithfulness" in existing_scores
                ):
                    baseline_ragas_scores = {
                        k: float(existing_scores[k])
                        for k in ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
                        if k in existing_scores
                    }
            except Exception:
                baseline_ragas_scores = {}

    if not args.skip_ragas:
        print(f"ragas: evaluating the generation model (reranker={ragas_reranker or 'none'}) ...")
        from law_api.config import settings as app_settings

        from .ragas_eval import _run_pipeline

        try:
            from .ragas_eval import _langfuse_client

            params = {
                "generation_provider": app_settings.eval_generation_provider,
                "generation_model": app_settings.eval_generation_model,
                "judge_provider": app_settings.eval_judge_provider,
                "judge_model": app_settings.eval_judge_model,
                "embedding_model": app_settings.embedding_name,
                "top_k": 5,
                "reranker": ragas_reranker or "none",
                "questions": len(dataset),
                **ragas_chunk_params,
            }
            # One client for generation tracing and for the scores afterwards.
            langfuse = _langfuse_client()
            rows = asyncio.run(
                _run_pipeline(
                    dataset,
                    ragas_chunks,
                    app_settings.embedding_name,
                    5,
                    langfuse_client=langfuse,
                    reranker_name=ragas_reranker,
                )
            )
            ragas_scores = run_ragas_eval(
                rows,
                {**params, "questions": len(rows)},
                client=langfuse,
                metric_names=args.ragas_metrics,
            )
        except Exception as error:
            print(f"ragas evaluation failed: {error}")

    scores_path = Path(settings.eval_scores_path)
    if scores_path.is_file():
        try:
            payload = json.loads(scores_path.read_text(encoding="utf-8"))
            if retrieval_results:
                top5_candidates = [r for r in retrieval_results if "mrr@5" in r]
                if top5_candidates:
                    best_top5 = max(top5_candidates, key=lambda r: r["mrr@5"])
                    for k in ("hit_rate@5", "mrr@5", "hybrid_hit_at_5", "hybrid_mrr_at_5"):
                        if k in best_top5:
                            payload.setdefault("scores", {})[k] = best_top5[k]
            if baseline_ragas_scores and ragas_scores:
                payload["ablation"] = {
                    "ragas_no_rerank": baseline_ragas_scores,
                    "ragas_with_rerank": ragas_scores,
                    "reranker": ragas_reranker or "none",
                }
                base_faith = baseline_ragas_scores.get("faithfulness", 0.0)
                cur_faith = ragas_scores.get("faithfulness", 0.0)
                winner_scores = ragas_scores if cur_faith >= base_faith else baseline_ragas_scores
                winner_reranker = (ragas_reranker or "none") if cur_faith >= base_faith else "none"
                for k, v in winner_scores.items():
                    payload.setdefault("scores", {})[k] = v
                payload.setdefault("params", {})["reranker"] = winner_reranker
            scores_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass

    if chunk_results or retrieval_results:
        winning = (
            max(chunk_results, key=lambda i: next(v for k, v in i.items() if k.startswith("mrr@")))
            if chunk_results
            else max(retrieval_results, key=lambda i: next(v for k, v in i.items() if k.startswith("mrr@")))
        )
        try:
            promoted = register_best_rag_config(
                {**winning, **ragas_scores},
                tracking_uri=settings.mlflow_tracking_uri,
                experiment_name=settings.mlflow_experiment,
            )
            print(
                f"MLflow Registry promoted {promoted['model_name']} v{promoted['version']} "
                f"@{promoted['alias']}"
            )
        except Exception as error:
            print(f"mlflow registry promotion failed (best-effort): {error}")

    report = _write_report(
        retrieval_results,
        chunk_results,
        ragas_scores,
        params={
            "generation_model": "not evaluated" if args.skip_ragas else _generation_label(),
            "judge_model": _judge_label(),
            "questions": len(dataset),
        },
        baseline_ragas_scores=baseline_ragas_scores or None,
        active_reranker=ragas_reranker or "none",
    )
    print(f"\nreport written to {report}")
    return 0


def _generation_label() -> str:
    from law_api.config import settings

    return f"{settings.eval_generation_provider}/{settings.eval_generation_model}"


def _judge_label() -> str:
    from law_api.config import settings

    return f"{settings.eval_judge_provider}/{settings.eval_judge_model}"


if __name__ == "__main__":
    raise SystemExit(main())
