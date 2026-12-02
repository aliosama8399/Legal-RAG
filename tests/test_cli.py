"""Unit tests for the legal-rag Typer CLI entrypoint and quality gate checks."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from law_api.cli import app

runner = CliRunner()


def test_cli_help_lists_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "prepare" in result.stdout
    assert "serve" in result.stdout
    assert "check-gate" in result.stdout


def test_check_gate_passes_and_fails_on_faithfulness_threshold(tmp_path: Path):
    passing_file = tmp_path / "passing.json"
    passing_file.write_text(
        json.dumps({"scores": {"faithfulness": 0.86, "hybrid_hit_at_5": 0.80}}),
        encoding="utf-8",
    )
    ok = runner.invoke(
        app,
        [
            "check-gate",
            "--scores-path",
            str(passing_file),
            "--min-faithfulness",
            "0.75",
            "--min-hit-rate",
            "0.70",
        ],
    )
    assert ok.exit_code == 0, ok.stdout

    failing_file = tmp_path / "failing.json"
    failing_file.write_text(
        json.dumps({"scores": {"faithfulness": 0.60, "hybrid_hit_at_5": 0.80}}),
        encoding="utf-8",
    )
    bad = runner.invoke(
        app,
        [
            "check-gate",
            "--scores-path",
            str(failing_file),
            "--min-faithfulness",
            "0.75",
        ],
    )
    assert bad.exit_code == 1
    assert "faithfulness=0.6000 < 0.75" in bad.stdout
