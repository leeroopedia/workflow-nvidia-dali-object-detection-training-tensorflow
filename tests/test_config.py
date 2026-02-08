"""Tests for configuration loading and merging."""

import os
import tempfile

import pytest

from src.utils.config import load_config, merge_config


def test_load_config():
    """Config should load from a YAML file."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write("model:\n  image_size: [512, 512]\ntraining:\n  epochs: 10\n")
        f.flush()

        config = load_config(f.name)
        assert config["model"]["image_size"] == [512, 512]
        assert config["training"]["epochs"] == 10

    os.unlink(f.name)


def test_load_config_not_found():
    """Config should raise FileNotFoundError for missing files."""
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/path.yaml")


def test_merge_config_simple():
    """Merging should override simple values."""
    base = {"a": 1, "b": 2}
    overrides = {"b": 3}
    merged = merge_config(base, overrides)
    assert merged == {"a": 1, "b": 3}


def test_merge_config_nested():
    """Merging should recursively merge nested dicts."""
    base = {"model": {"image_size": [512, 512], "num_classes": 90}}
    overrides = {"model": {"image_size": [640, 640]}}
    merged = merge_config(base, overrides)
    assert merged["model"]["image_size"] == [640, 640]
    assert merged["model"]["num_classes"] == 90


def test_merge_config_preserves_base():
    """Merging should not modify the base dict."""
    base = {"a": {"b": 1}}
    overrides = {"a": {"b": 2}}
    merge_config(base, overrides)
    assert base["a"]["b"] == 1
