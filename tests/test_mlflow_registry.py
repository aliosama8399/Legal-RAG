"""Tests for MLflow experiment comparison and Model Registry promotion."""

from __future__ import annotations

from pathlib import Path

from mlflow import MlflowClient

from eval.mlflow_registry import register_best_rag_config


def test_mlflow_registry_logs_and_promotes_best_config(tmp_path: Path):
    import mlflow

    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    experiment_name = "test-legal-rag-registry"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    configs = [
        {"chunk_label": "paragraphs1", "embedding_model": "bge-m3", "mrr@5": 0.42, "hit_rate@5": 0.65},
        {"chunk_label": "paragraphs2", "embedding_model": "bge-m3", "mrr@5": 0.51, "hit_rate@5": 0.72},
        {"chunk_label": "paragraphs3", "embedding_model": "bge-m3", "mrr@5": 0.48, "hit_rate@5": 0.70},
        {"chunk_label": "window512+0", "embedding_model": "bge-m3", "mrr@5": 0.62, "hit_rate@5": 0.80},
        {"chunk_label": "window1024+128", "embedding_model": "bge-m3", "mrr@5": 0.57, "hit_rate@5": 0.76},
    ]

    for cfg in configs:
        with mlflow.start_run(run_name=f"chunks-{cfg['chunk_label']}"):
            mlflow.log_params({"chunk_label": cfg["chunk_label"], "embedding_model": cfg["embedding_model"]})
            mlflow.log_metrics({"mrr_at_5": cfg["mrr@5"], "hit_rate_at_5": cfg["hit_rate@5"]})

    best = max(configs, key=lambda c: c["mrr@5"])
    promoted = register_best_rag_config(
        best,
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        model_name="legal-rag-retriever-config",
        alias="champion",
    )
    assert promoted["model_name"] == "legal-rag-retriever-config"
    assert promoted["alias"] == "champion"

    client = MlflowClient(tracking_uri=tracking_uri)
    mv = client.get_model_version_by_alias("legal-rag-retriever-config", "champion")
    assert str(mv.version) == promoted["version"]
    assert mv.tags.get("stage") == "production"
