r"""Guarda figuras de métricas por capa con la accuracy de probing superpuesta.

Uso:
    python scripts/make_figures.py \
        --probe EleutherAI/pythia-70m results/probe/probe_per_layer.csv \
        --prompts EleutherAI/pythia-70m results/pythia-70m/metrics_per_prompt.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from layercollapse.plots import plot_metric


def read_model_csvs(entries: list[list[str]]) -> pd.DataFrame:
    """Combina CSV individuales que carecen de la columna de modelo."""
    return pd.concat(
        [pd.read_csv(path).assign(model=model) for model, path in entries],
        ignore_index=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", type=Path, default=Path("results/sweep/metrics_all.csv"))
    parser.add_argument(
        "--probe", nargs=2, action="append", required=True, metavar=("MODELO", "CSV"),
        help="CSV de probing de un modelo del barrido. Se puede repetir.",
    )
    parser.add_argument(
        "--prompts", nargs=2, action="append", default=[], metavar=("MODELO", "CSV"),
        help="CSV por prompt para calcular las bandas de un modelo. Se puede repetir.",
    )
    parser.add_argument("--output", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    sweep = pd.read_csv(args.sweep)
    probes = read_model_csvs(args.probe)
    prompts = read_model_csvs(args.prompts) if args.prompts else pd.DataFrame()
    for model in set(probes["model"]).union(prompts.get("model", [])) - set(sweep["model"]):
        parser.error(f"El modelo {model} no aparece en el CSV del barrido")

    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {"model", "family", "params", "layer", "depth", "prompt"}
    for metric in sweep.select_dtypes(include="number").columns:
        if metric in metadata or not sweep[metric].notna().any():
            continue
        rows = sweep[["model", "layer", "depth", metric]]
        if metric in prompts:
            raw = prompts[["model", "layer", "depth", metric]].dropna(subset=[metric])
            available = pd.MultiIndex.from_frame(raw[["model", "layer"]])
            keys = pd.MultiIndex.from_frame(rows[["model", "layer"]])
            rows = pd.concat([rows.loc[~keys.isin(available)], raw], ignore_index=True)

        figure = plot_metric(rows, probes, metric)
        figure.savefig(args.output / f"{metric}.png", dpi=180)
        figure.savefig(args.output / f"{metric}.pdf")
        figure.clear()


if __name__ == "__main__":
    main()
