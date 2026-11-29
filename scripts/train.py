"""Baseline de entrenamiento continuado con monitorización de métricas por capa.

Lee la config, carga el modelo (``model``), empaqueta en bloques de ``training.seq_len``
tokens los textos de entrenamiento y validación (``training.data``) y entrena con
``layercollapse.train.train``. Las métricas por capa se calculan sobre los prompts fijos de
la sección ``data`` (los mismos que usa ``extract_metrics``). Escribe en ``output.dir``:

- ``train_log.csv``: step, lr, loss, grad_norm y, con ``training.entropy_regularization``,
  reg_entropy (suma de entropías de las capas regularizadas; ``loss`` es solo loss_LM)
- ``eval.csv``: step, eval_loss, perplexity y, si se activa la parada temprana,
  capas monitorizadas, entropía media del cuello de botella, cumplimiento del límite de perplejidad,
  mejor paso, contador de paciencia y motivo de parada; con regularización, reg_layers
- ``layer_metrics.csv``: step, layer, depth, métricas...

y los checkpoints en ``training.checkpoint_dir/step<N>/``.

Uso:
    python scripts/train.py --config configs/train_baseline.yaml
"""

from __future__ import annotations

import argparse
from dataclasses import fields
from pathlib import Path
from typing import Any

import torch

from layercollapse.config import load_config
from layercollapse.data import load_prompts
from layercollapse.models import load_model
from layercollapse.regularization import EntropyRegConfig
from layercollapse.train import EarlyStoppingConfig, TrainConfig, TrainResult, pack_texts, train

CSV_NAMES = {"log": "train_log.csv", "eval": "eval.csv", "layers": "layer_metrics.csv"}


def train_config(cfg: dict[str, Any]) -> TrainConfig:
    """Construye ``TrainConfig`` con las claves de ``training`` que le corresponden."""
    t = cfg["training"]
    known = {f.name for f in fields(TrainConfig)}
    kwargs = {k: v for k, v in t.items() if k in known}
    kwargs.setdefault("seed", cfg.get("runtime", {}).get("seed", 0))
    if t.get("early_stopping") is not None:
        kwargs["early_stopping"] = EarlyStoppingConfig(**t["early_stopping"])
    if t.get("entropy_regularization") is not None:
        kwargs["entropy_regularization"] = EntropyRegConfig.from_dict(t["entropy_regularization"])
    return TrainConfig(**kwargs)


def write_csvs(result: TrainResult, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for attr, name in CSV_NAMES.items():
        getattr(result, attr).to_csv(out / name, index=False)


def run(cfg: dict[str, Any]) -> TrainResult:
    """Ejecuta el entrenamiento descrito por ``cfg`` y escribe CSV y checkpoints."""
    tcfg = train_config(cfg)
    t = cfg["training"]
    m, d = cfg["model"], cfg["data"]
    torch.manual_seed(tcfg.seed)
    model, tok, dev = load_model(
        m["name"], m.get("revision", "main"), m.get("dtype", "float32"),
        cfg["runtime"]["device"], final_layer=m.get("final_layer", "pre_norm"),
    )

    td = t["data"]
    dataset, subset = td.get("dataset", d["dataset"]), td.get("subset", d.get("subset"))
    seq_len = t["seq_len"]
    train_texts = load_prompts(dataset, subset, td.get("train_split", "train"),
                               td.get("num_train_texts"), min_chars=1)
    eval_texts = load_prompts(dataset, subset, td.get("eval_split", "validation"),
                              td.get("num_eval_texts"), min_chars=1)
    train_blocks = pack_texts(tok, train_texts, seq_len)
    eval_blocks = pack_texts(tok, eval_texts, seq_len, max_blocks=td.get("num_eval_blocks"))
    prompts = load_prompts(d["dataset"], d.get("subset"), d["split"], d["num_prompts"])
    print(f"{len(train_blocks)} bloques de entrenamiento, {len(eval_blocks)} de validación, "
          f"{len(prompts)} prompts para métricas")

    out = Path(cfg["output"]["dir"])
    result = train(
        model, tok, train_blocks, eval_blocks, prompts, tcfg,
        list(t.get("metrics", [])), alpha=cfg.get("metrics", {}).get("alpha", 1.0),
        max_length=d["max_length"], device=dev,
        checkpoint_dir=Path(t.get("checkpoint_dir", "checkpoints/train_baseline")),
        on_eval=lambda r: write_csvs(r, out),
    )
    write_csvs(result, out)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/train_baseline.yaml"))
    args = parser.parse_args()
    result = run(load_config(args.config))
    print(result.eval)


if __name__ == "__main__":
    main()
