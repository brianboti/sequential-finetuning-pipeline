from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def project_root(start: Path | None = None) -> Path:
    candidate = (start or Path.cwd()).resolve()
    for path in (candidate, *candidate.parents):
        if (path / "src").exists() and (path / "configs").exists():
            return path
    return candidate


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = project_root() / config_path
    config_path = config_path.resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config at {config_path} did not deserialize to a mapping.")
    config.setdefault("project", {})
    configured_root = config["project"].get("root_dir")
    if configured_root in (None, "", "."):
        config["project"]["root_dir"] = str(project_root(config_path.parent))
    else:
        root_path = Path(configured_root)
        if not root_path.is_absolute():
            root_path = (config_path.parent / root_path).resolve()
        config["project"]["root_dir"] = str(root_path)
    return config


def resolve_path(config: dict[str, Any], raw_path: str | Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    root = Path(config["project"]["root_dir"])
    return (root / path).resolve()


def ensure_parent(path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def stage_settings(config: dict[str, Any], stage_name: str) -> dict[str, Any]:
    training = config.get("training", {})
    if stage_name not in training:
        raise KeyError(f"Missing training config for stage '{stage_name}'.")
    return training[stage_name]
