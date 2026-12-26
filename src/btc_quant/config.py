from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "btcusdt.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else DEFAULT_CONFIG
    with config_path.open(encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Configuração inválida: {config_path}")
    loaded["_config_path"] = str(config_path)
    loaded["_root"] = str(ROOT)
    return loaded


def data_root(config: dict[str, Any]) -> Path:
    root = Path(config["data"]["root"])
    if not root.is_absolute():
        root = Path(config["_root"]) / root
    return root
