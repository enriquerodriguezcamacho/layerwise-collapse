"""Pruebas del baseline de entrenamiento con modelo tiny y datos sintéticos (sin red)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml

from layercollapse.config import load_config
from layercollapse.metrics import dataset_entropy, matrix_entropy, prompt_entropy
from layercollapse.models import hidden_states, load_model
from layercollapse.train import TrainConfig, layer_metrics, lr_factor, pack_texts
from layercollapse import train as train_mod
from scripts import train as train_script

ROOT = Path(__file__).resolve().parents[1]
METRICS = ["prompt_entropy", "effective_rank", "curvature", "dataset_entropy",
           "dataset_effective_rank"]


def test_lr_factor_warmup_and_cosine() -> None:
    W, T, r = 10, 110, 0.1
    assert lr_factor(0, W, T, r) == 0.0
    assert lr_factor(5, W, T, r) == pytest.approx(0.5)
    assert lr_factor(W, W, T, r) == pytest.approx(1.0)
    # A mitad del coseno: r + (1 - r) / 2.
    assert lr_factor(60, W, T, r) == pytest.approx(r + (1 - r) / 2)
    assert lr_factor(T, W, T, r) == pytest.approx(r)
    assert lr_factor(T + 50, W, T, r) == pytest.approx(r)
    values = [lr_factor(s, W, T, r) for s in range(W, T + 1)]
    assert all(a >= b for a, b in zip(values, values[1:]))
    assert lr_factor(0, 0, T) == pytest.approx(1.0)


def test_pack_texts_concatenates_with_eos(tiny_tokenizer) -> None:
    eos = tiny_tokenizer.eos_token_id
    blocks = pack_texts(tiny_tokenizer, ["abc", "de"], seq_len=3)
    # Flujo: a b c <eos> d e <eos> (7 tokens) -> 2 bloques de 3, se descarta el último.
    ids = tiny_tokenizer("abcde", add_special_tokens=False)["input_ids"]
    expected = torch.tensor([ids[0], ids[1], ids[2], eos, ids[3], ids[4]]).view(2, 3)
    assert torch.equal(blocks, expected)
    assert pack_texts(tiny_tokenizer, ["abc", "de"], seq_len=2, max_blocks=1).shape == (1, 2)
    with pytest.raises(ValueError):
        pack_texts(tiny_tokenizer, ["ab"], seq_len=8)


def test_layer_metrics_matches_direct_computation(tiny_gpt_neox, tiny_tokenizer) -> None:
    prompts = ["Hola mundo", "Capa a capa sin padding", "Otra frase"]
    df = layer_metrics(tiny_gpt_neox, tiny_tokenizer, prompts, METRICS, batch_size=2)
    assert df["layer"].tolist() == [0, 1, 2]
    assert df["depth"].tolist() == [0.0, 0.5, 1.0]
    # Con padding en el lote, el resultado coincide con procesar cada prompt por separado.
    states = [hidden_states(tiny_gpt_neox, tiny_tokenizer, p) for p in prompts]
    for layer in range(3):
        # La monitorización del entrenamiento usa la entropía sin preprocesar (es la señal de
        # los controles: umbral, mejor checkpoint y capa auto del regularizador).
        expected = sum(matrix_entropy(s[layer]) for s in states) / len(states)
        assert df.loc[layer, "prompt_entropy"] == pytest.approx(expected, rel=1e-5)
        R = torch.stack([s[layer].mean(dim=0) for s in states])
        assert df.loc[layer, "dataset_entropy"] == pytest.approx(
            dataset_entropy(R, preprocess=False), rel=1e-5)
    with pytest.raises(ValueError):
        layer_metrics(tiny_gpt_neox, tiny_tokenizer, prompts, ["infonce"])


def test_train_monitoring_uses_raw_entropy_not_preprocessed() -> None:
    # Filas = dirección común grande + ruido pequeño: la entropía sin preprocesar es ~0 y la
    # centrada y normalizada es alta. Los controles del entrenamiento deben ver la primera.
    torch.manual_seed(0)
    Z = 100.0 * torch.ones(6, 16) + 0.01 * torch.randn(6, 16)
    raw = train_mod.PROMPT_METRICS["prompt_entropy"](Z, 1.0)
    assert raw == pytest.approx(matrix_entropy(Z), abs=1e-12)
    assert raw < 0.05 and prompt_entropy(Z) > 0.5
    raw_ds = train_mod.DATASET_METRICS["dataset_entropy"](Z, 1.0)
    assert raw_ds == pytest.approx(dataset_entropy(Z, preprocess=False), abs=1e-12)
    assert raw_ds < 0.05 and dataset_entropy(Z) > 0.5


def test_train_config_validates() -> None:
    with pytest.raises(ValueError):
        TrainConfig(amp="int8")
    with pytest.raises(ValueError):
        TrainConfig(max_steps=0)


def _tiny_blocks(tok) -> torch.Tensor:
    return pack_texts(tok, ["abcdefgh " * 8] * 4, seq_len=16)


def test_early_stopping_patience_and_perplexity() -> None:
    config = train_mod.EarlyStoppingConfig(layers=(1, 2), max_perplexity=20.0, patience=2)
    stopping = train_mod.EarlyStopping(config)
    sequence = [(1.0, 20.0), (2.0, 21.0), (1.5, 19.0), (1.5, 19.0), (1.4, 19.0)]
    assert [stopping.update(step, *pair) for step, pair in enumerate(sequence)] == [
        (True, True, None),
        (False, False, None),
        (True, True, None),
        (True, False, None),
        (True, False, "patience"),
    ]
    assert stopping.best_step == 2
    assert stopping.best_entropy == 1.5
    assert stopping.evaluations_without_improvement == 2


def test_early_stopping_threshold_is_strict() -> None:
    config = train_mod.EarlyStoppingConfig(
        layers=(1,), max_perplexity=20.0, entropy_threshold=0.5,
    )
    stopping = train_mod.EarlyStopping(config)
    assert stopping.update(0, 0.5, 19.0) == (True, True, None)
    assert stopping.update(1, 0.4, 21.0) == (False, False, "entropy_threshold")
    assert stopping.best_step == 0


def test_train_stops_and_records_best_checkpoint(
    tiny_gpt_neox, tiny_tokenizer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = train_script.train_config(yaml.safe_load("""
training:
  max_steps: 5
  batch_size: 2
  eval_every: 1
  log_every: 5
  early_stopping:
    layers: [1, 2]
    max_perplexity: 200.0
    patience: 3
    entropy_threshold: 0.5
"""))
    scores = iter([(0.6, 1.0), (1.0, 1.4), (0.2, 0.4)])

    def fake_layer_metrics(model, tok, prompts, names, *args) -> pd.DataFrame:
        assert names == ["prompt_entropy"]
        low, high = next(scores)
        return pd.DataFrame({"layer": [0, 1, 2], "depth": [0, 0.5, 1],
                             "prompt_entropy": [10.0, low, high]})

    monkeypatch.setattr(train_mod, "layer_metrics", fake_layer_metrics)
    blocks = _tiny_blocks(tiny_tokenizer)[:2]
    checkpoints = tmp_path / "checkpoints"
    out = tmp_path / "results"
    train_mod.train(
        tiny_gpt_neox, tiny_tokenizer, blocks, blocks, ["abc"], cfg, [],
        device="cpu", checkpoint_dir=checkpoints,
        on_eval=lambda result: train_script.write_csvs(result, out),
    )

    evaluations = pd.read_csv(out / "eval.csv")
    assert evaluations["step"].tolist() == [0, 1, 2]
    assert evaluations["bottleneck_entropy"].tolist() == pytest.approx([0.8, 1.2, 0.3])
    assert evaluations["perplexity_ok"].tolist() == [True, True, True]
    assert evaluations["best_step"].tolist() == [0, 1, 1]
    assert evaluations["evaluations_without_improvement"].tolist() == [0, 0, 1]
    assert evaluations["stop_reason"].dropna().tolist() == ["entropy_threshold"]
    assert pd.read_csv(out / "train_log.csv")["step"].tolist() == [2]
    assert pd.read_csv(out / "layer_metrics.csv")["step"].tolist() == [0] * 3 + [1] * 3 + [2] * 3
    assert sorted(path.name for path in checkpoints.iterdir()) == ["step0", "step1"]
    best_checkpoint = checkpoints / f"step{evaluations['best_step'].iloc[-1]}"
    assert (best_checkpoint / "trainer_state.pt").is_file()


def test_train_runs_without_torch_amp_grad_scaler(
    tiny_gpt_neox, tiny_tokenizer, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # PyTorch 2.2 (versión mínima declarada) no expone torch.amp.GradScaler.
    monkeypatch.delattr(torch.amp, "GradScaler", raising=False)
    blocks = _tiny_blocks(tiny_tokenizer)
    cfg = TrainConfig(max_steps=2, batch_size=2, warmup_steps=0, log_every=1, eval_every=2)
    res = train_mod.train(tiny_gpt_neox, tiny_tokenizer, blocks, blocks, [], cfg, [],
                          device="cpu")
    assert res.log["step"].tolist() == [1, 2]
    assert res.eval["step"].tolist() == [0, 2]


def test_early_stopping_auto_tracks_initial_bottleneck(
    tiny_gpt_neox, tiny_tokenizer, monkeypatch: pytest.MonkeyPatch,
) -> None:
    scores = iter([(0.3, 0.8), (0.4, 0.2), (0.35, 0.1)])

    def fake_layer_metrics(*args):
        return pd.DataFrame({"layer": [0, 1, 2], "prompt_entropy": [0.0, *next(scores)]})

    monkeypatch.setattr(train_mod, "layer_metrics", fake_layer_metrics)
    blocks = _tiny_blocks(tiny_tokenizer)[:2]
    cfg = TrainConfig(
        max_steps=5, eval_every=1, warmup_steps=0,
        early_stopping=train_mod.EarlyStoppingConfig("auto", max_perplexity=1e4, patience=1),
    )
    result = train_mod.train(tiny_gpt_neox, tiny_tokenizer, blocks, blocks, ["abc"], cfg, [])
    assert result.eval["early_stopping_layers"].tolist() == ["1"] * 3
    assert result.eval["bottleneck_entropy"].tolist() == pytest.approx([0.3, 0.4, 0.35])
    assert result.eval["best_step"].tolist() == [0, 1, 1]
    assert result.eval["stop_reason"].iloc[-1] == "patience"


def test_nonfinite_unscaled_gradient_aborts_before_optimizer_step(tiny_gpt_neox, tiny_tokenizer):
    blocks = _tiny_blocks(tiny_tokenizer)
    parameter = next(tiny_gpt_neox.parameters())
    before = parameter.detach().clone()
    hook = parameter.register_hook(lambda grad: torch.full_like(grad, float("nan")))
    cfg = TrainConfig(max_steps=1, warmup_steps=0)
    try:
        with pytest.raises(RuntimeError, match="non-finite"):
            train_mod.train(tiny_gpt_neox, tiny_tokenizer, blocks, blocks, [], cfg, [])
    finally:
        hook.remove()
    assert torch.equal(parameter, before)


def test_scheduler_does_not_advance_on_skipped_step(
    tiny_gpt_neox, tiny_tokenizer, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SkipFirstScaler:
        """Imita GradScaler: en el primer paso omite optimizer.step() y reduce la escala."""

        def __init__(self) -> None:
            self.scale_value, self.calls = 1.0, 0

        def scale(self, loss):
            return loss

        def unscale_(self, optimizer) -> None:
            pass

        def get_scale(self) -> float:
            return self.scale_value

        def step(self, optimizer) -> None:
            self.calls += 1
            if self.calls > 1:
                optimizer.step()

        def update(self) -> None:
            if self.calls == 1:
                self.scale_value /= 2

    monkeypatch.setattr(train_mod, "_grad_scaler", lambda enabled: SkipFirstScaler())
    blocks = _tiny_blocks(tiny_tokenizer)
    cfg = TrainConfig(max_steps=3, batch_size=2, lr=1.0, warmup_steps=4, log_every=1,
                      eval_every=3)
    res = train_mod.train(tiny_gpt_neox, tiny_tokenizer, blocks, blocks, [], cfg, [],
                          device="cpu")
    # Warmup lineal s/4: el paso omitido no consume warmup, así que lr = 0, 0, 1/4.
    assert res.log["lr"].tolist() == pytest.approx([0.0, 0.0, 0.25])


def test_baseline_config_loads() -> None:
    cfg = load_config(ROOT / "configs/train_baseline.yaml")
    tcfg = train_script.train_config(cfg)
    assert cfg["model"]["name"] == "EleutherAI/pythia-70m"
    assert tcfg.amp == "bf16" and tcfg.max_steps > tcfg.warmup_steps
    assert set(cfg["training"]["metrics"]) <= set(METRICS)


def test_gpu_experiment_matrix() -> None:
    baseline = load_config(ROOT / "configs/train_baseline.yaml")
    output_dirs, checkpoint_dirs = set(), set()
    for size, suffix in (("70m", ""), ("160m", "_160m")):
        for variant in ("baseline", "entropy_reg", "early_stopping"):
            config = load_config(ROOT / f"configs/train_{variant}{suffix}.yaml")
            cfg = train_script.train_config(config)
            assert config["model"]["name"] == f"EleutherAI/pythia-{size}"
            assert config["model"]["dtype"] == "float32"
            assert config["runtime"]["device"] == "cuda" and cfg.amp == "bf16"
            assert (cfg.entropy_regularization is not None) == (variant == "entropy_reg")
            assert (cfg.early_stopping is not None) == (variant == "early_stopping")
            for key in ("data", "seq_len", "batch_size", "grad_accum_steps", "max_steps", "eval_every"):
                assert config["training"][key] == baseline["training"][key]
            assert cfg.batch_size * cfg.grad_accum_steps == 16
            output_dirs.add(config["output"]["dir"])
            checkpoint_dirs.add(config["training"]["checkpoint_dir"])
    assert len(output_dirs) == len(checkpoint_dirs) == 6


def test_eval_callback_sees_saved_checkpoint(tiny_gpt_neox, tiny_tokenizer, tmp_path):
    blocks = _tiny_blocks(tiny_tokenizer)
    cfg = TrainConfig(max_steps=2, warmup_steps=0, eval_every=1, save_every=1)

    def on_eval(result):
        step = int(result.eval["step"].iloc[-1])
        if step:
            state = torch.load(tmp_path / f"step{step}/trainer_state.pt", weights_only=True)
            assert state["step"] == state["scheduler"]["last_epoch"] == step
            expected_lr = cfg.lr * lr_factor(step, 0, cfg.max_steps, cfg.min_lr_ratio)
            assert state["optimizer"]["param_groups"][0]["lr"] == pytest.approx(expected_lr)

    train_mod.train(tiny_gpt_neox, tiny_tokenizer, blocks, blocks, [], cfg, [],
                    checkpoint_dir=tmp_path, on_eval=on_eval)


def test_smoke_training_loss_decreases_and_writes_csvs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Texto periódico: un LM a nivel de carácter lo aprende en pocos pasos.
    synthetic = ["abcdefgh " * 8] * 40
    prompts = ["abcdefgh abcd", "hgfedcba hgfe", "aabbccdd eeff"]

    def fake_load_prompts(dataset, subset, split, num, min_chars=200):
        return prompts if split == "test" else synthetic

    monkeypatch.setattr(train_script, "load_prompts", fake_load_prompts)
    output, ckpt = tmp_path / "results", tmp_path / "checkpoints"
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "model": {"name": "tiny:gpt_neox", "revision": "main", "dtype": "float32"},
        "data": {"dataset": "local", "split": "test", "num_prompts": 3, "max_length": 16},
        "metrics": {"alpha": 1.0},
        "runtime": {"seed": 0, "device": "cpu"},
        "training": {
            "data": {"num_eval_blocks": 4}, "seq_len": 32, "max_steps": 30,
            "batch_size": 4, "grad_accum_steps": 2, "lr": 1e-2, "warmup_steps": 3,
            "log_every": 5, "eval_every": 15, "save_every": 15, "eval_batch_size": 4,
            "metrics": METRICS, "checkpoint_dir": str(ckpt),
        },
        "output": {"dir": str(output)},
    }))
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(config)])
    torch.manual_seed(0)

    train_script.main()

    log = pd.read_csv(output / "train_log.csv")
    assert list(log.columns) == ["step", "lr", "loss", "grad_norm"]
    assert log["step"].tolist() == [5, 10, 15, 20, 25, 30]
    assert log["loss"].iloc[-1] < 0.5 * log["loss"].iloc[0]
    assert (log["grad_norm"] > 0).all()

    ev = pd.read_csv(output / "eval.csv")
    assert ev["step"].tolist() == [0, 15, 30]
    assert ev["perplexity"].iloc[-1] < 0.5 * ev["perplexity"].iloc[0]
    assert ev["perplexity"].to_numpy() == pytest.approx(ev["eval_loss"].map(math.exp).to_numpy())

    layers = pd.read_csv(output / "layer_metrics.csv")
    assert list(layers.columns) == ["step", "layer", "depth", *METRICS]
    assert layers["step"].tolist() == [0] * 3 + [15] * 3 + [30] * 3
    assert layers[METRICS].notna().all().all()

    assert sorted(p.name for p in ckpt.iterdir()) == ["step15", "step30"]
    assert (ckpt / "step30" / "trainer_state.pt").exists()
    # El checkpoint final se recarga y reproduce la perplejidad de la última evaluación.
    reloaded, tok, _ = load_model(str(ckpt / "step30"), device="cpu")
    blocks = pack_texts(tok, synthetic, 32, max_blocks=4)
    with torch.no_grad():
        loss = reloaded(input_ids=blocks, labels=blocks).loss.item()
    assert loss == pytest.approx(ev["eval_loss"].iloc[-1], rel=1e-4)
