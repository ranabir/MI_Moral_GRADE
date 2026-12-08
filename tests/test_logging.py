"""Tests for logging utilities."""
import json
import tempfile
from pathlib import Path
from moral_strain.utils.logging_utils import log_to_jsonl, log_to_json, setup_logger


class TestLogging:
    def test_log_to_jsonl(self, tmp_path):
        filepath = tmp_path / "test.jsonl"
        log_to_jsonl(filepath, {"key": "value1"})
        log_to_jsonl(filepath, {"key": "value2"})
        lines = filepath.read_text().strip().split("\n")
        assert len(lines) == 2
        assert json.loads(lines[0])["key"] == "value1"

    def test_log_to_json(self, tmp_path):
        filepath = tmp_path / "test.json"
        log_to_json(filepath, {"a": 1, "b": [2, 3]})
        data = json.loads(filepath.read_text())
        assert data["a"] == 1

    def test_setup_logger(self, tmp_path):
        logger = setup_logger("test_logger", tmp_path)
        assert logger.name == "test_logger"
        logger.info("Test message")

    def test_creates_parent_dirs(self, tmp_path):
        filepath = tmp_path / "nested" / "dir" / "test.jsonl"
        log_to_jsonl(filepath, {"test": True})
        assert filepath.exists()
