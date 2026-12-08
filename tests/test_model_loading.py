"""Tests for model loading — requires model download, skip if unavailable."""
import pytest
import os

# Skip all tests in this module if no GPU/model available
pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_MODEL_TESTS") != "1",
    reason="Model tests require RUN_MODEL_TESTS=1 and model access"
)


class TestModelLoading:
    def test_config_loading(self):
        from moral_strain.utils.io_utils import load_yaml
        from pathlib import Path
        config = load_yaml(Path(__file__).parent.parent / "configs" / "models" / "qwen2_5_1_5b_instruct.yaml")
        assert config["model"]["name"] == "qwen2_5_1_5b_instruct"
        assert config["model"]["num_layers"] == 28
