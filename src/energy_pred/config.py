"""Configuration loading.

A single YAML file (configs/config.yaml) holds all tunable parameters so the
Python pipeline and the R script read from the same source of truth.
"""

from __future__ import annotations

from pathlib import Path

import yaml


def repo_root() -> Path:
    """Return the repository root (two levels up from this file's package)."""
    return Path(__file__).resolve().parents[2]


def default_config_path() -> Path:
    return repo_root() / "configs" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict:
    """Load the YAML configuration into a dictionary.

    Parameters
    ----------
    path:
        Optional path to a config file. Defaults to configs/config.yaml at the
        repository root.
    """
    cfg_path = Path(path) if path is not None else default_config_path()
    with open(cfg_path, "r") as f:
        return yaml.safe_load(f)


def resolve_path(value: str | Path) -> Path:
    """Resolve a config path relative to the repository root if not absolute."""
    p = Path(value)
    return p if p.is_absolute() else repo_root() / p
