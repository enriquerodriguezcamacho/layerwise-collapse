"""Exportación de resúmenes pequeños a docs/ (tablas markdown y figuras con límite de tamaño)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import export_results


def test_markdown_table_formats_cells() -> None:
    frame = pd.DataFrame({"layer": [0, 1], "accuracy": [0.123456, np.nan], "kind": ["a", "b"]})
    assert export_results.markdown_table(frame, digits=3) == (
        "| layer | accuracy | kind |\n"
        "|---|---|---|\n"
        "| 0 | 0.123 | a |\n"
        "| 1 | — | b |\n"
    )


def test_prompt_spread_matches_closed_form() -> None:
    # Capa 0: valores 1, 3 -> media 2, std muestral sqrt(2), SE = sqrt(2)/sqrt(2) = 1.
    # Capa 1: valores constantes -> std 0.
    per_prompt = pd.DataFrame({"prompt": [0, 0, 1, 1], "layer": [0, 1, 0, 1],
                               "depth": [0.0, 1.0, 0.0, 1.0], "rank": [1.0, 5.0, 3.0, 5.0]})
    spread = export_results.prompt_spread(per_prompt)
    assert spread["num_prompts"].tolist() == [2, 2]
    np.testing.assert_allclose(spread["rank_mean"], [2.0, 5.0])
    np.testing.assert_allclose(spread["rank_std"], [np.sqrt(2.0), 0.0])
    np.testing.assert_allclose(spread["rank_se"], [1.0, 0.0])


def _png(path: Path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG" + b"\0" * (size - 4))


def test_export_writes_tables_and_figures(tmp_path: Path) -> None:
    run = tmp_path / "run"
    (run / "probe").mkdir(parents=True)
    pd.DataFrame({"layer": [0, 1], "depth": [0.0, 1.0], "effective_rank": [3.0, 1.0]}).to_csv(
        run / "metrics_per_layer.csv", index=False)
    pd.DataFrame({"layer": [0, 1], "depth": [0.0, 1.0], "accuracy": [0.5, 0.75]}).to_csv(
        run / "probe" / "probe_per_layer.csv", index=False)
    diagnosis = tmp_path / "diagnosis.md"
    diagnosis.write_text("| | m |\n|---|---|\n| num_layers | 1 |\n", encoding="utf-8")
    _png(tmp_path / "figs" / "a.png", 100)
    _png(tmp_path / "figs" / "b.png", 100)

    out = tmp_path / "docs"
    written = export_results.export(run, out, diagnosis, tmp_path / "figs", ["a"])

    # Sin CSV de gradientes no se escribe su tabla; solo se copia la figura pedida.
    assert sorted(p.relative_to(out).as_posix() for p in written) == [
        "diagnostico.md", "figuras/a.png", "metricas_por_capa.md", "probing_por_capa.md"]
    assert "| 1 | 1 | 0.75 |" in (out / "probing_por_capa.md").read_text(encoding="utf-8")
    assert "| num_layers | 1 |" in (out / "diagnostico.md").read_text(encoding="utf-8")


def test_select_figures_enforces_limits(tmp_path: Path) -> None:
    _png(tmp_path / "big.png", export_results.MAX_FIGURE_BYTES)
    with pytest.raises(ValueError, match="pesa"):
        export_results.select_figures(tmp_path, ["big"])
    with pytest.raises(ValueError, match="Como mucho"):
        export_results.select_figures(tmp_path, ["big"] * (export_results.MAX_FIGURES + 1))
    with pytest.raises(FileNotFoundError):
        export_results.select_figures(tmp_path, ["missing"])
