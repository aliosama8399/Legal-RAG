"""Command-line interface for Legal-RAG corpus preparation, serving, and quality gates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(
    name="legal-rag",
    help="Legal-RAG CLI for corpus preparation, API serving, and CI quality gates.",
    no_args_is_help=True,
)


@app.command("prepare")
def prepare_command(
    pdf: Annotated[
        Path,
        typer.Option("--pdf", help="Path to canonical bilingual law PDF."),
    ] = Path("src/data/raw/egyptian_civil_code.pdf"),
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Output directory for JSONL corpus files."),
    ] = Path("src/data/processed"),
    paragraphs_per_chunk: Annotated[
        int,
        typer.Option("--paragraphs-per-chunk", min=1, help="Paragraphs grouped per chunk."),
    ] = 1,
    chunk_chars: Annotated[
        int,
        typer.Option("--chunk-chars", min=0, help="Fixed char window (0 uses paragraph mode)."),
    ] = 0,
    overlap_chars: Annotated[
        int,
        typer.Option("--overlap-chars", min=0, help="Character overlap in windowed mode."),
    ] = 0,
) -> None:
    """Extract articles and build citation-preserving chunks from the Civil Code PDF."""
    from data.prepare_law import prepare

    if not pdf.is_file():
        typer.echo(f"error: PDF not found at {pdf}", err=True)
        raise typer.Exit(code=1)

    article_path, chunk_path = prepare(
        pdf,
        output_dir,
        paragraphs_per_chunk=paragraphs_per_chunk,
        chunk_chars=chunk_chars or None,
        overlap_chars=overlap_chars,
    )
    typer.echo(f"wrote articles: {article_path}")
    typer.echo(f"wrote chunks: {chunk_path}")


@app.command("serve")
def serve_command(
    host: Annotated[str, typer.Option("--host", help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", min=1, max=65535, help="Bind port.")] = 8000,
    reload: Annotated[bool, typer.Option("--reload", help="Enable auto-reload.")] = False,
) -> None:
    """Start the FastAPI Legal-RAG application via Uvicorn."""
    import uvicorn

    uvicorn.run("law_api.main:app", host=host, port=port, reload=reload)


@app.command("check-gate")
def check_gate_command(
    scores_path: Annotated[
        Path,
        typer.Option("--scores-path", help="Path to evaluation latest_scores.json."),
    ] = Path("data/eval/latest_scores.json"),
    min_faithfulness: Annotated[
        float,
        typer.Option("--min-faithfulness", min=0.0, max=1.0, help="Minimum Ragas faithfulness."),
    ] = 0.75,
    min_hit_rate: Annotated[
        float,
        typer.Option("--min-hit-rate", min=0.0, max=1.0, help="Minimum retrieval Hit@5."),
    ] = 0.0,
) -> None:
    """Enforce CI/CD quality thresholds on evaluation metrics."""
    if not scores_path.is_file():
        typer.echo(f"error: evaluation scores file not found: {scores_path}", err=True)
        raise typer.Exit(code=1)

    payload = json.loads(scores_path.read_text(encoding="utf-8"))
    scores = payload.get("scores") or {}
    faithfulness = scores.get("faithfulness")
    hit_rate = scores.get("hybrid_hit_at_5", scores.get("hit_rate@5"))

    failures: list[str] = []
    if not isinstance(faithfulness, int | float):
        failures.append("faithfulness metric is missing")
    elif float(faithfulness) < min_faithfulness:
        failures.append(f"faithfulness={float(faithfulness):.4f} < {min_faithfulness:.2f}")

    if min_hit_rate > 0.0:
        if not isinstance(hit_rate, int | float):
            failures.append("hit_at_5 metric is missing")
        elif float(hit_rate) < min_hit_rate:
            failures.append(f"hit_at_5={float(hit_rate):.4f} < {min_hit_rate:.2f}")

    summary = {
        "passed": not failures,
        "faithfulness": faithfulness,
        "min_faithfulness": min_faithfulness,
        "hit_at_5": hit_rate,
        "min_hit_rate": min_hit_rate,
        "failures": failures,
    }
    typer.echo(json.dumps(summary, indent=2))
    if failures:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
