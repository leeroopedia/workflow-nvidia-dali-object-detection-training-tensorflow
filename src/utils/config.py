"""
Configuration loading and merging.

Loads YAML configuration files and merges them with command-line overrides.
"""

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    logger.info("Configuration loaded from %s", config_path)
    return config


def merge_config(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Deep merge overrides into base configuration.

    Values in overrides replace corresponding values in base. Nested
    dictionaries are merged recursively rather than replaced wholesale.

    Args:
        base: Base configuration dictionary.
        overrides: Override values to merge.

    Returns:
        Merged configuration dictionary.
    """
    merged = base.copy()
    for key, value in overrides.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = merge_config(merged[key], value)
        elif value is not None:
            merged[key] = value
    return merged
