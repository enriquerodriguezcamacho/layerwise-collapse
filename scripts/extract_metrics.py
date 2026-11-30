"""Calcula métricas por capa para un modelo y guarda un CSV en ``output.dir``.

Uso:
    python scripts/extract_metrics.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from tqdm import tqdm

from layercollapse.augment import augment_batch
from layercollapse.config import load_config
from layercollapse.data import load_prompts
from layercollapse.metrics import (
    center_views,
    curvature,
    dataset_effective_rank,
    dataset_entropy,
    dime,
    effective_rank,
    infonce,
    lidar,
    prompt_entropy,
)
from layercollapse.models import batched_hidden_states, hidden_states, load_model

METRICS = {
    "prompt_entropy": lambda Z, cfg: prompt_entropy(Z, alpha=cfg["metrics"]["alpha"]),
    "effective_rank": lambda Z, cfg: effective_rank(Z),
    "effective_rank_centered": lambda Z, cfg: effective_rank(Z, center=True),
    "curvature": lambda Z, cfg: curvature(Z),
}

# Métricas de dataset: una por capa, sobre ``reps`` (P, D) con la media de tokens de cada prompt.
DATASET_METRICS = {
    "dataset_entropy": lambda R, cfg: dataset_entropy(R, alpha=cfg["metrics"]["alpha"]),
    "dataset_effective_rank": lambda R, cfg: dataset_effective_rank(R),
}


def dataset_metrics_per_layer(prompt_means: list[torch.Tensor], names: list[str], cfg) -> pd.DataFrame:
    """Calcula las métricas de dataset por capa.

    ``prompt_means[p]`` tiene forma (L+1, D): media sobre tokens (ya sin padding) del prompt p
    en cada capa. Devuelve un DataFrame indexado por ``layer``.
    """
    reps = torch.stack(prompt_means, dim=1)  # (L+1, P, D)
    rows = [
        {"layer": layer, **{name: DATASET_METRICS[name](R, cfg) for name in names}}
        for layer, R in enumerate(reps)
    ]
    return pd.DataFrame(rows).set_index("layer")


# Métricas de invarianza: una por capa, sobre ``views`` (P, K, D) con la media de tokens de
# cada una de las K vistas aumentadas de cada prompt.
AUGMENTATION_METRICS = {
    "infonce": lambda V, cfg: infonce(V, temperature=cfg["metrics"].get("temperature", 0.1)),
    "lidar": lambda V, cfg: lidar(V),
    "dime": lambda V, cfg: dime(V, alpha=cfg["metrics"]["alpha"], seed=cfg["runtime"]["seed"]),
}


def view_means(model, tok, prompts: list[str], cfg, device=None) -> torch.Tensor:
    """Genera ``num_views`` vistas aumentadas por prompt y devuelve sus medias de tokens.

    Cada prompt se tokeniza (truncado a ``data.max_length``) y se perturba con
    ``augment_batch`` (método ``metrics.aug_method``, probabilidad ``metrics.aug_prob``,
    semilla ``runtime.seed``). Cada vista se pasa sola por el modelo, sin padding.
    Devuelve un tensor (L+1, P, K, D).
    """
    m = cfg["metrics"]
    k = m.get("num_views", 2)
    if not isinstance(k, int) or k < 2:
        raise ValueError("metrics.num_views debe ser un entero >= 2")
    ids = [tok(t, truncation=True, max_length=cfg["data"]["max_length"])["input_ids"] for t in prompts]
    views = augment_batch(ids, k=k, method=m.get("aug_method", "replace"), p=m.get("aug_prob", 0.1),
                          vocab_size=len(tok), seed=cfg["runtime"]["seed"])
    per_prompt = []
    for prompt_views in tqdm(views, desc="vistas"):
        per_view = [
            torch.stack([Z.mean(dim=0) for Z in
                         hidden_states(model, input_ids=torch.tensor(v), device=device)])
            for v in prompt_views
        ]
        per_prompt.append(torch.stack(per_view, dim=1))   # (L+1, K, D)
    return torch.stack(per_prompt, dim=1)                  # (L+1, P, K, D)


def augmentation_metrics_per_layer(views: torch.Tensor, names: list[str], cfg) -> pd.DataFrame:
    """Calcula las métricas de invarianza por capa a partir de ``views`` (L+1, P, K, D).

    Como en la implementación de referencia de Skean et al. (2025), en cada capa las medias de
    cada vista se centran sobre los prompts y se normalizan en L2 (``center_views``) antes de
    calcular las métricas.

    Decisión explícita: el centrado es global sobre los P prompts de la capa, no por lote de
    inferencia como en el código de referencia (que centra cada lote antes de concatenar).
    Así las métricas no dependen de ``runtime.batch_size`` (aquí cada vista se pasa sola por
    el modelo) y la media restada es un estimador menos ruidoso. Con P grande la diferencia
    con el centrado por lote es pequeña, pero los valores absolutos no son idénticos.
    """
    rows = []
    for layer, V in enumerate(views):
        V = center_views(V)
        rows.append({"layer": layer, **{name: AUGMENTATION_METRICS[name](V, cfg) for name in names}})
    return pd.DataFrame(rows).set_index("layer")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    summary, _ = extract_metrics(load_config(args.config))
    print(summary)


def extract_metrics(cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, str | int]]:
    """Guarda las métricas y devuelve el resumen por capa con los metadatos del modelo."""
    torch.manual_seed(cfg["runtime"]["seed"])
    batch_size = cfg["runtime"].get("batch_size", 1)
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("runtime.batch_size debe ser un entero positivo")

    compute = cfg["metrics"]["compute"]
    known = METRICS.keys() | DATASET_METRICS.keys() | AUGMENTATION_METRICS.keys()
    unknown = [n for n in compute if n not in known]
    if unknown:
        raise ValueError(f"Métricas desconocidas en metrics.compute: {unknown}")
    prompt_names = [n for n in compute if n in METRICS]
    dataset_names = [n for n in compute if n in DATASET_METRICS]
    augmentation_names = [n for n in compute if n in AUGMENTATION_METRICS]

    m = cfg["model"]
    model, tok, dev = load_model(
        m["name"], m["revision"], m["dtype"], cfg["runtime"]["device"],
        final_layer=m.get("final_layer", "pre_norm"),
    )
    d = cfg["data"]
    prompts = load_prompts(d["dataset"], d.get("subset"), d["split"], d["num_prompts"])

    rows = []
    prompt_means = []
    for start in tqdm(range(0, len(prompts), batch_size), desc="lotes"):
        batch = prompts[start:start + batch_size]
        states = batched_hidden_states(model, tok, batch, dev, d["max_length"])
        for i, layers in enumerate(states, start=start):
            # Los hidden states ya vienen sin padding, así que la media es solo sobre tokens reales.
            prompt_means.append(torch.stack([Z.mean(dim=0) for Z in layers]))
            num_layers = len(layers) - 1
            for layer, Z in enumerate(layers):
                row = {"prompt": i, "layer": layer, "depth": layer / num_layers}
                for name in prompt_names:
                    row[name] = METRICS[name](Z, cfg)
                rows.append(row)

    out = Path(cfg["output"]["dir"])
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "metrics_per_prompt.csv", index=False)
    summary = df.drop(columns="prompt").groupby("layer").mean()
    if dataset_names:
        summary = summary.join(dataset_metrics_per_layer(prompt_means, dataset_names, cfg))
    if augmentation_names:
        views = view_means(model, tok, prompts, cfg, dev)
        summary = summary.join(augmentation_metrics_per_layer(views, augmentation_names, cfg))
    summary.to_csv(out / "metrics_per_layer.csv")
    if cfg["output"].get("save_representations", False):
        # Forma (L+1, número de prompts, D), con el mismo orden de prompts que el CSV.
        torch.save(torch.stack(prompt_means, dim=1), out / "prompt_representations.pt")
    metadata = {
        "model": m["name"],
        "family": m.get("family") or model.config.model_type,
        "params": sum(parameter.numel() for parameter in model.parameters()),
    }
    return summary, metadata


if __name__ == "__main__":
    main()
