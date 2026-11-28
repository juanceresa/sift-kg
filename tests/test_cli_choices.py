"""Tests for the choice options of sift extract."""

from typer.testing import CliRunner

from sift_kg.cli import app

runner = CliRunner()


def test_extract_rejects_unknown_extractor(tmp_dir):
    result = runner.invoke(app, ["extract", str(tmp_dir), "--extractor", "bogus"])
    assert result.exit_code == 2
    assert "bogus" in result.output


def test_extract_rejects_unknown_ocr_backend(tmp_dir):
    result = runner.invoke(app, ["extract", str(tmp_dir), "--ocr-backend", "bogus"])
    assert result.exit_code == 2
    assert "bogus" in result.output

