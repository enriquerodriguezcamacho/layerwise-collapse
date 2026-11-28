"""Ejecuta un barrido y guarda las métricas por capa en un CSV común.

Uso:
    python scripts/sweep.py configs/models/pythia-70m.yaml configs/models/mamba-130m.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from layercollapse.config import load_config

if __package__:
    from .extract_metrics import extract_metrics
else:
    from extract_metrics import extract_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="Configuraciones YAML del barrido")
    parser.add_argument("--output", type=Path, default=Path("results/sweep/metrics_all.csv"))
    parser.add_argument(
        "--collect", action="store_true",
        help="Concatena los CSV de tareas ya ejecutadas en vez de leer configuraciones",
    )
    args = parser.parse_args()

    if args.collect:
        frames = [pd.read_csv(path) for path in args.inputs]
    else:
        frames = []
        for path in args.inputs:
            summary, metadata = extract_metrics(load_config(path))
            frames.append(summary.reset_index().assign(**metadata))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
