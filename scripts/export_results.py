r"""Exporta los resúmenes pequeños de una ejecución a ``docs/`` (tablas markdown y figuras).

Lee los CSV de ``--run`` (``metrics_per_layer.csv``, ``probe/probe_per_layer.csv``,
``qk_grads_per_layer.csv`` y la dispersión entre prompts de ``metrics_per_prompt.csv``), la tabla ``diagnosis.md`` de ``scripts/diagnose.py`` y copia como
mucho ``MAX_FIGURES`` PNG de ``--figures``, cada uno de menos de ``MAX_FIGURE_BYTES``.

Uso:
    python scripts/export_results.py --run results/preliminary/pythia-70m \
        --diagnosis results/preliminary/diagnosis/diagnosis.md \
        --figures results/preliminary/figures --output docs/resultados/pythia-70m
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

MAX_FIGURES = 6
MAX_FIGURE_BYTES = 300 * 1024
DEFAULT_FIGURES = ["prompt_entropy", "effective_rank", "dataset_entropy", "curvature",
                   "infonce", "dime"]

# (CSV relativo a --run, archivo markdown de salida, título)
TABLES = [
    ("metrics_per_layer.csv", "metricas_por_capa.md", "Métricas por capa (media sobre prompts)"),
    ("probe/probe_per_layer.csv", "probing_por_capa.md", "Probing lineal por capa"),
    ("qk_grads_per_layer.csv", "gradientes_por_capa.md",
     "Normas de Frobenius del gradiente en W_Q y W_K por capa"),
]


def markdown_table(frame: pd.DataFrame, digits: int = 4) -> str:
    """Tabla markdown sin dependencias extra (``DataFrame.to_markdown`` pide ``tabulate``).

    Los enteros se escriben tal cual, los reales con ``digits`` cifras significativas y los
    valores ausentes como ``—``.
    """

    def cell(value) -> str:
        if pd.isna(value):
            return "—"
        if isinstance(value, (int, np.integer)):
            return str(value)
        if isinstance(value, (float, np.floating)):
            return f"{value:.{digits}g}"
        return str(value)

    columns = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(cell(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def prompt_spread(per_prompt: pd.DataFrame) -> pd.DataFrame:
    """Media, desviación típica y error estándar entre prompts de cada métrica por prompt.

        SE_l = std_l / sqrt(P)

    con ``std`` la desviación muestral (ddof = 1) sobre los P prompts de la capa l.
    Devuelve una fila por capa con columnas ``<métrica>_mean``, ``_std`` y ``_se``.
    """
    metrics = [c for c in per_prompt.columns if c not in ("prompt", "layer", "depth")]
    grouped = per_prompt.groupby("layer")
    count = grouped.size()
    columns = {"layer": count.index, "num_prompts": count.to_numpy()}
    for name in metrics:
        std = grouped[name].std()
        columns[f"{name}_mean"] = grouped[name].mean().to_numpy()
        columns[f"{name}_std"] = std.to_numpy()
        columns[f"{name}_se"] = (std / np.sqrt(count)).to_numpy()
    return pd.DataFrame(columns)


def select_figures(figures: Path, names: list[str]) -> list[Path]:
    """PNG a copiar; falla si faltan, si son más de ``MAX_FIGURES`` o si alguno pesa demasiado."""
    if len(names) > MAX_FIGURES:
        raise ValueError(f"Como mucho {MAX_FIGURES} figuras, se pidieron {len(names)}")
    paths = [figures / f"{name}.png" for name in names]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size >= MAX_FIGURE_BYTES:
            raise ValueError(f"{path} pesa {path.stat().st_size} bytes (límite {MAX_FIGURE_BYTES})")
    return paths


def export(run: Path, output: Path, diagnosis: Path | None = None, figures: Path | None = None,
           figure_names: list[str] | None = None) -> list[Path]:
    """Escribe las tablas markdown y copia las figuras; devuelve los archivos creados."""
    output.mkdir(parents=True, exist_ok=True)
    written = []
    for source, target, title in TABLES:
        path = run / source
        if not path.is_file():
            continue
        text = f"# {title}\n\nFuente: `{path.as_posix()}`.\n\n" + markdown_table(pd.read_csv(path))
        (output / target).write_text(text, encoding="utf-8")
        written.append(output / target)
    per_prompt = run / "metrics_per_prompt.csv"
    if per_prompt.is_file():
        text = ("# Dispersión entre prompts de las métricas por prompt\n\n"
                f"Fuente: `{per_prompt.as_posix()}`. `se` = `std / sqrt(num_prompts)`.\n\n"
                + markdown_table(prompt_spread(pd.read_csv(per_prompt))))
        (output / "dispersion_por_capa.md").write_text(text, encoding="utf-8")
        written.append(output / "dispersion_por_capa.md")
    if diagnosis is not None:
        text = (f"# Diagnóstico (`scripts/diagnose.py`)\n\nFuente: `{diagnosis.as_posix()}`.\n\n"
                + diagnosis.read_text(encoding="utf-8"))
        (output / "diagnostico.md").write_text(text, encoding="utf-8")
        written.append(output / "diagnostico.md")
    if figures is not None:
        target_dir = output / "figuras"
        target_dir.mkdir(exist_ok=True)
        for path in select_figures(figures, figure_names or DEFAULT_FIGURES):
            shutil.copyfile(path, target_dir / path.name)
            written.append(target_dir / path.name)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="Directorio output.dir del run")
    parser.add_argument("--diagnosis", type=Path, help="diagnosis.md de scripts/diagnose.py")
    parser.add_argument("--figures", type=Path, help="Directorio de scripts/make_figures.py")
    parser.add_argument("--figure", action="append", dest="figure_names", metavar="MÉTRICA",
                        help=f"Figura a copiar (se puede repetir; por defecto {DEFAULT_FIGURES})")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for path in export(args.run, args.output, args.diagnosis, args.figures, args.figure_names):
        print(path)


if __name__ == "__main__":
    main()
