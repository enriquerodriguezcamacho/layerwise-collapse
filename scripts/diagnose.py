r"""Tabla resumen del diagnóstico capa a capa por modelo (issue #13).

Para cada modelo localiza la capa de máxima compresión, el inicio del colapso de rango y
del desvanecimiento de los gradientes Q/K, y la mejor capa en probing (funciones de
``layercollapse.diagnosis``). Guarda ``diagnosis.csv`` (una fila por modelo) y
``diagnosis.md`` (una columna por modelo) en ``--output``.

Uso:
    python scripts/diagnose.py --sweep results/sweep/metrics_all.csv \
        --grads EleutherAI/pythia-70m results/pythia-70m/qk_grads_per_layer.csv \
        --probe EleutherAI/pythia-70m results/probe/probe_per_layer.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from layercollapse.diagnosis import (
    CollapseProfile,
    best_probe_layer,
    collapse_profile,
    compression_layer,
)

if __package__:
    from .make_figures import read_model_csvs
else:
    from make_figures import read_model_csvs

PROFILE_FIELDS = ["peak_layer", "onset_layer", "onset_depth", "max_drop_layer", "concentration",
                  "recovery", "kind"]
COLUMNS = [
    "model", "num_layers",
    "compression_layer", "compression_depth",
    *(f"{signal}_{field}" for signal in ("rank", "grad_q", "grad_k") for field in PROFILE_FIELDS),
    "best_probe_layer", "best_probe_depth", "best_probe_accuracy", "final_probe_accuracy",
    "probe_gap",
]
LAYER_COLUMNS = [c for c in COLUMNS if c.endswith("_layer") or c == "num_layers"]


def _by_layer(frame: pd.DataFrame | None, source: str, model: str) -> pd.DataFrame | None:
    """Ordena por capa y rechaza capas repetidas (p. ej., dos runs del mismo modelo)."""
    if frame is None or frame.empty:
        return None
    frame = frame.sort_values("layer")
    if frame["layer"].duplicated().any():
        raise ValueError(f"{source} de {model}: hay capas repetidas")
    return frame


def _has(frame: pd.DataFrame | None, column: str) -> bool:
    return frame is not None and column in frame and frame[column].notna().any()


def _profile_columns(prefix: str, profile: CollapseProfile, num_layers: int) -> dict:
    onset = profile.onset_layer
    return {
        f"{prefix}_peak_layer": profile.peak_layer,
        f"{prefix}_onset_layer": onset,
        f"{prefix}_onset_depth": None if onset is None else onset / num_layers,
        f"{prefix}_max_drop_layer": profile.max_drop_layer,
        f"{prefix}_concentration": profile.concentration,
        f"{prefix}_recovery": profile.recovery,
        f"{prefix}_kind": profile.kind,
    }


def diagnose_model(
    model: str,
    metrics: pd.DataFrame | None = None,
    grads: pd.DataFrame | None = None,
    probe: pd.DataFrame | None = None,
    entropy_column: str = "prompt_entropy",
    rank_column: str = "effective_rank_centered",
    rank_drop: float = 0.1,
    grad_drop: float = 0.5,
    abrupt_threshold: float = 0.5,
) -> dict:
    """Fila de la tabla de diagnóstico de un modelo.

    ``metrics`` y ``probe`` tienen una fila por capa 0..L y ``grads`` por capa 1..L. Cada
    fuente es opcional; sus columnas quedan vacías si falta.

    - Rango: por defecto el rango efectivo centrado (colapso de rango de Dong et al., 2021),
      en escala lineal.
    - Gradientes: ||dL/dW_Q||_F y ||dL/dW_K||_F por separado, en escala logarítmica. No se
      combinan en sqrt(q^2 + k^2) porque pueden ir en sentidos opuestos (en Pythia-70M Q baja
      con la profundidad y K sube un orden de magnitud) y la suma ocultaría la caída de Q.

    La profundidad normalizada es ``layer / L``.
    """
    metrics = _by_layer(metrics, "métricas", model)
    grads = _by_layer(grads, "gradientes", model)
    probe = _by_layer(probe, "probing", model)
    depths = {name: int(frame["layer"].max())
              for name, frame in (("métricas", metrics), ("probing", probe), ("gradientes", grads))
              if frame is not None}
    if not depths:
        raise ValueError(f"{model}: no hay datos")
    num_layers = next(iter(depths.values()))
    if len(set(depths.values())) > 1:
        raise ValueError(f"{model}: número de capas distinto entre fuentes: {depths}")

    row: dict = {"model": model, "num_layers": num_layers}
    if _has(metrics, entropy_column):
        layer = compression_layer(metrics[entropy_column], metrics["layer"])
        row.update(compression_layer=layer, compression_depth=layer / num_layers)
    if _has(metrics, rank_column):
        profile = collapse_profile(metrics[rank_column], metrics["layer"], drop=rank_drop,
                                   abrupt_threshold=abrupt_threshold)
        row.update(_profile_columns("rank", profile, num_layers))
    for projection in ("q", "k"):
        if _has(grads, projection):
            profile = collapse_profile(grads[projection], grads["layer"], drop=grad_drop,
                                       abrupt_threshold=abrupt_threshold, log=True)
            row.update(_profile_columns(f"grad_{projection}", profile, num_layers))
    if _has(probe, "accuracy"):
        accuracy = probe.set_index("layer")["accuracy"]
        best = best_probe_layer(accuracy.to_numpy(), accuracy.index)
        row.update(
            best_probe_layer=best,
            best_probe_depth=best / num_layers,
            best_probe_accuracy=float(accuracy[best]),
            final_probe_accuracy=float(accuracy[num_layers]),
            probe_gap=float(accuracy[best] - accuracy[num_layers]),
        )
    return row


def diagnosis_table(
    metrics: pd.DataFrame, grads: pd.DataFrame, probes: pd.DataFrame, **options,
) -> pd.DataFrame:
    """Aplica ``diagnose_model`` a cada modelo presente en alguna de las tres tablas."""
    sources = (metrics, grads, probes)
    models = sorted(set().union(*(frame["model"] for frame in sources if "model" in frame)))

    def part(frame: pd.DataFrame, model: str) -> pd.DataFrame | None:
        return frame.loc[frame["model"] == model] if "model" in frame else None

    rows = [diagnose_model(model, *(part(frame, model) for frame in sources), **options)
            for model in models]
    table = pd.DataFrame(rows).reindex(columns=COLUMNS)
    return table.astype({column: "Int64" for column in LAYER_COLUMNS})


def to_markdown(table: pd.DataFrame) -> str:
    """Tabla markdown traspuesta: una fila por magnitud y una columna por modelo."""

    def cell(value) -> str:
        if pd.isna(value):
            return "—"
        if isinstance(value, float):
            return f"{value:.3f}"
        return str(value)

    models = table["model"].tolist()
    lines = ["| | " + " | ".join(models) + " |", "|---" * (len(models) + 1) + "|"]
    for column in COLUMNS[1:]:
        lines.append(f"| {column} | " + " | ".join(cell(v) for v in table[column]) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep", type=Path, help="CSV del barrido (columna model, capas 0..L)")
    parser.add_argument(
        "--metrics", nargs=2, action="append", default=[], metavar=("MODELO", "CSV"),
        help="metrics_per_layer.csv de un modelo. Se puede repetir.",
    )
    parser.add_argument(
        "--grads", nargs=2, action="append", default=[], metavar=("MODELO", "CSV"),
        help="qk_grads_per_layer.csv de un modelo. Se puede repetir.",
    )
    parser.add_argument(
        "--probe", nargs=2, action="append", default=[], metavar=("MODELO", "CSV"),
        help="probe_per_layer.csv de un modelo. Se puede repetir.",
    )
    parser.add_argument("--entropy-column", default="prompt_entropy")
    parser.add_argument("--rank-column", default="effective_rank_centered",
                        help="Columna de rango (effective_rank para la versión sin centrar)")
    parser.add_argument("--rank-drop", type=float, default=0.1,
                        help="Caída relativa al pico que marca el inicio del colapso de rango")
    parser.add_argument("--grad-drop", type=float, default=0.5,
                        help="Caída relativa al pico que marca el desvanecimiento de gradientes")
    parser.add_argument("--abrupt-threshold", type=float, default=0.5,
                        help="Concentración mínima de la caída en un bloque para ser abrupta")
    parser.add_argument("--output", type=Path, default=Path("results/diagnosis"))
    args = parser.parse_args()
    if not (args.sweep or args.metrics or args.grads or args.probe):
        parser.error("Indica al menos un CSV (--sweep, --metrics, --grads o --probe)")

    frames = [pd.read_csv(args.sweep)] if args.sweep else []
    if args.metrics:
        frames.append(read_model_csvs(args.metrics))
    metrics = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    missing = [c for c in (args.entropy_column, args.rank_column) if frames and c not in metrics]
    if missing:
        parser.error(f"Los CSV de métricas no tienen las columnas {missing}. Recalcúlalos con "
                     "extract_metrics o elige otras con --entropy-column / --rank-column.")
    empty = pd.DataFrame()
    table = diagnosis_table(
        metrics,
        read_model_csvs(args.grads) if args.grads else empty,
        read_model_csvs(args.probe) if args.probe else empty,
        entropy_column=args.entropy_column, rank_column=args.rank_column,
        rank_drop=args.rank_drop, grad_drop=args.grad_drop,
        abrupt_threshold=args.abrupt_threshold,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output / "diagnosis.csv", index=False)
    (args.output / "diagnosis.md").write_text(to_markdown(table), encoding="utf-8")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
