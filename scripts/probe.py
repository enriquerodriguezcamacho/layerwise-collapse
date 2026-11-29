"""Probing lineal por capa sobre un dataset de clasificación y CSV ``probe_per_layer.csv``.

Uso:
    python scripts/probe.py --config configs/probe.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from tqdm import tqdm

from layercollapse.config import load_config
from layercollapse.data import load_labeled_texts
from layercollapse.models import batched_hidden_states, load_model
from layercollapse.probing import DEFAULT_L2_GRID, probe_per_layer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/probe.yaml")
    args = ap.parse_args()
    print(probe(load_config(args.config)))


def mean_representations(model, tok, texts: list[str], device, max_length: int,
                         batch_size: int) -> torch.Tensor:
    """Media sobre tokens reales (sin padding) por prompt y capa, forma ``(L+1, P, D)``."""
    means = []
    for start in tqdm(range(0, len(texts), batch_size), desc="lotes"):
        states = batched_hidden_states(model, tok, texts[start:start + batch_size], device,
                                       max_length)
        means.extend(torch.stack([Z.mean(dim=0) for Z in layers]) for layers in states)
    return torch.stack(means, dim=1)


def probe(cfg: dict[str, Any]) -> pd.DataFrame:
    """Extrae representaciones, entrena un probe por capa y guarda el CSV en ``output.dir``."""
    seed = cfg["runtime"]["seed"]
    torch.manual_seed(seed)
    batch_size = cfg["runtime"].get("batch_size", 1)
    m, d, p = cfg["model"], cfg["probe_data"], cfg.get("probe", {})
    model, tok, dev = load_model(
        m["name"], m["revision"], m["dtype"], cfg["runtime"]["device"],
        final_layer=m.get("final_layer", "pre_norm"),
    )
    texts, labels = load_labeled_texts(
        d["dataset"], d.get("subset"), d["split"], d["num_examples"],
        d.get("text_field", "text"), d.get("label_field", "label"), seed,
    )
    reps = mean_representations(model, tok, texts, dev, d["max_length"], batch_size)
    rows = probe_per_layer(
        reps, torch.tensor(labels), p.get("test_fraction", 0.2), p.get("val_fraction", 0.2),
        seed, p.get("l2_grid", DEFAULT_L2_GRID), p.get("max_iter", 200),
    )
    df = pd.DataFrame(rows)[["layer", "depth", "accuracy", "val_accuracy", "l2"]]
    out = Path(cfg["output"]["dir"])
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "probe_per_layer.csv", index=False)
    return df


if __name__ == "__main__":
    main()
