"""Calcula métricas por capa para un modelo y guarda un CSV en ``output.dir``.

Uso:
    python scripts/extract_metrics.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
import yaml
from tqdm import tqdm

from layercollapse.data import load_prompts
from layercollapse.metrics import curvature, effective_rank, matrix_entropy
from layercollapse.models import batched_hidden_states, load_model

METRICS = {
    "prompt_entropy": lambda Z, cfg: matrix_entropy(Z, alpha=cfg["metrics"]["alpha"]),
    "effective_rank": lambda Z, cfg: effective_rank(Z),
    "curvature": lambda Z, cfg: curvature(Z),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    torch.manual_seed(cfg["runtime"]["seed"])
    batch_size = cfg["runtime"].get("batch_size", 1)
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("runtime.batch_size debe ser un entero positivo")

    m = cfg["model"]
    model, tok, dev = load_model(m["name"], m["revision"], m["dtype"], cfg["runtime"]["device"])
    d = cfg["data"]
    prompts = load_prompts(d["dataset"], d.get("subset"), d["split"], d["num_prompts"])

    rows = []
    prompt_means = []
    save_representations = cfg["output"].get("save_representations", False)
    for start in tqdm(range(0, len(prompts), batch_size), desc="lotes"):
        batch = prompts[start:start + batch_size]
        states = batched_hidden_states(model, tok, batch, dev, d["max_length"])
        for i, layers in enumerate(states, start=start):
            if save_representations:
                prompt_means.append(torch.stack([Z.mean(dim=0) for Z in layers]))
            for layer, Z in enumerate(layers):
                row = {"prompt": i, "layer": layer}
                for name in cfg["metrics"]["compute"]:
                    row[name] = METRICS[name](Z, cfg)
                rows.append(row)

    out = Path(cfg["output"]["dir"])
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "metrics_per_prompt.csv", index=False)
    summary = df.drop(columns="prompt").groupby("layer").mean()
    summary.to_csv(out / "metrics_per_layer.csv")
    if save_representations:
        # Forma (L+1, número de prompts, D), con el mismo orden de prompts que el CSV.
        torch.save(torch.stack(prompt_means, dim=1), out / "prompt_representations.pt")
    print(summary)


if __name__ == "__main__":
    main()
