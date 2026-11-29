"""Métricas por capa a lo largo del entrenamiento usando revisiones intermedias del modelo.

Para cada revisión de ``training_dynamics.revisions`` (por defecto, una lista en escala
logarítmica de checkpoints de Pythia) ejecuta la extracción de ``extract_metrics`` con
``model.revision`` sustituida y salida en ``<output.dir>/<revision>/``. Concatena después los
resúmenes por capa en un CSV largo ``<output.dir>/training_dynamics.csv`` con columnas
``(revision, step, layer, depth, métricas..., model, family, params)``.

Uso:
    python scripts/training_dynamics.py --config configs/training_dynamics/pythia-160m.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from layercollapse.checkpoints import DEFAULT_REVISIONS, parse_step
from layercollapse.config import load_config, merge_configs

if __package__:
    from .extract_metrics import extract_metrics
else:
    from extract_metrics import extract_metrics


def configured_revisions(cfg: dict[str, Any]) -> list[str]:
    """Devuelve las revisiones de la config (o las de por defecto) validadas como ``step<N>``."""
    revisions = list(cfg.get("training_dynamics", {}).get("revisions") or DEFAULT_REVISIONS)
    for revision in revisions:
        parse_step(revision)
    if len(set(revisions)) != len(revisions):
        raise ValueError(f"Revisiones repetidas en training_dynamics.revisions: {revisions}")
    return revisions


def training_dynamics(cfg: dict[str, Any]) -> pd.DataFrame:
    """Extrae las métricas por capa de cada revisión y las devuelve en formato largo."""
    base_dir = Path(cfg["output"]["dir"])
    frames = []
    for revision in configured_revisions(cfg):
        run_cfg = merge_configs(cfg, {
            "model": {"revision": revision},
            "output": {"dir": str(base_dir / revision)},
        })
        summary, metadata = extract_metrics(run_cfg)
        frame = summary.reset_index().assign(**metadata)
        frame.insert(0, "step", parse_step(revision))
        frame.insert(0, "revision", revision)
        frames.append(frame)
    return (
        pd.concat(frames, ignore_index=True)
        .sort_values(["step", "layer"], kind="stable")
        .reset_index(drop=True)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/training_dynamics/pythia-160m.yaml"))
    parser.add_argument("--output", type=Path, default=None,
                        help="CSV largo de salida (por defecto <output.dir>/training_dynamics.csv)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    output = args.output or Path(cfg["output"]["dir"]) / "training_dynamics.csv"
    df = training_dynamics(cfg)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(df)


if __name__ == "__main__":
    main()
