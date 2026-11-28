"""Carga y combinación de configuraciones YAML de experimentos."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def merge_configs(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Combina mapas anidados y sustituye listas y escalares sin modificar las entradas."""
    merged = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(base.get(key), dict) and isinstance(value, dict):
            merged[key] = merge_configs(base[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    """Lee una configuración con un campo opcional ``extends`` relativo al archivo hijo."""
    return _load_config(Path(path).resolve(), ())


def _load_config(path: Path, ancestors: tuple[Path, ...]) -> dict[str, Any]:
    if path in ancestors:
        raise ValueError(f"Herencia circular de configuración en {path}")
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Se esperaba un mapa YAML en {path}")
    if "extends" not in config:
        return config
    parent = config.pop("extends")
    if not isinstance(parent, str) or not parent:
        raise ValueError(f"extends debe indicar un archivo en {path}")
    base = _load_config((path.parent / parent).resolve(), (*ancestors, path))
    return merge_configs(base, config)
