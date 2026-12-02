"""MLflow Model Registry helper for registering and promoting the best RAG config."""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path
from typing import Any


def _safe_mlflow_key(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z_\-\. :/]", "_", name.replace("@", "_at_"))


def register_best_rag_config(
    best_config: dict[str, Any],
    *,
    tracking_uri: str,
    experiment_name: str,
    model_name: str = "legal-rag-retriever-config",
    alias: str = "champion",
) -> dict[str, Any]:
    """Log the winning retrieval/chunking configuration and promote it in MLflow Registry."""
    import mlflow
    from mlflow import MlflowClient

    class LegalRAGConfigModel(mlflow.pyfunc.PythonModel):
        """Lightweight MLflow PyFunc wrapping the winning retrieval & chunking configuration."""

        def __init__(self, config: dict[str, Any]) -> None:
            self._config = {
                k: v for k, v in config.items() if isinstance(v, str | int | float | bool) or v is None
            }

        def predict(self, context, model_input):  # noqa: ANN001, ARG002
            del context
            n = len(model_input) if hasattr(model_input, "__len__") else 1
            return [dict(self._config) for _ in range(max(1, n))]

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    clean_params = {
        _safe_mlflow_key(k): v
        for k, v in best_config.items()
        if isinstance(v, str | int | float | bool)
    }
    numeric_metrics = {
        _safe_mlflow_key(k): float(v)
        for k, v in best_config.items()
        if isinstance(v, int | float) and not isinstance(v, bool)
    }

    with mlflow.start_run(run_name=f"registry-{best_config.get('chunk_label', best_config.get('embedding_model', 'best'))}") as run:
        mlflow.set_tag("eval_phase", "registry_promotion")
        mlflow.set_tag("registry_alias", alias)
        if clean_params:
            mlflow.log_params(clean_params)
        if numeric_metrics:
            mlflow.log_metrics(numeric_metrics)

        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg_file = Path(tmp_dir) / "best_rag_config.json"
            cfg_file.write_text(json.dumps(best_config, indent=2, ensure_ascii=False), encoding="utf-8")
            mlflow.log_artifact(str(cfg_file), artifact_path="config")

        model_info = mlflow.pyfunc.log_model(
            name="rag_config_model",
            python_model=LegalRAGConfigModel(best_config),
            registered_model_name=model_name,
            pip_requirements=["mlflow>=3.0"],
        )
        run_id = run.info.run_id

    client = MlflowClient(tracking_uri=tracking_uri)
    version = str(getattr(model_info, "registered_model_version", "") or "")
    if not version:
        versions = client.search_model_versions(f"name='{model_name}'")
        matching = [v for v in versions if v.run_id == run_id]
        version = str((matching or versions)[0].version)

    client.set_registered_model_alias(name=model_name, alias=alias, version=version)
    client.set_model_version_tag(name=model_name, version=version, key="stage", value="production")
    return {
        "model_name": model_name,
        "version": version,
        "alias": alias,
        "run_id": run_id,
    }
