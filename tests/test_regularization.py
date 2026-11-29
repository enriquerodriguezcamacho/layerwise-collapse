"""Pruebas del regularizador de entropía por capa (issue #15)."""

from __future__ import annotations

import copy
import math

import pytest
import torch
import yaml

from layercollapse import train as train_mod
from layercollapse.diagnosis import compression_layer
from layercollapse.metrics import matrix_entropy
from layercollapse.models import hidden_states, load_model
from layercollapse.regularization import (
    EntropyRegConfig,
    bottleneck_entropy,
    differentiable_matrix_entropy,
    layer_entropy,
)
from layercollapse.train import TrainConfig, pack_texts
from scripts import train as train_script


@pytest.mark.parametrize("alpha", [1.0, 2.0])
@pytest.mark.parametrize("shape", [(6, 4), (4, 9)])
def test_gradient_matches_finite_differences(alpha: float, shape: tuple[int, int]) -> None:
    torch.manual_seed(0)
    Z = torch.randn(*shape, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda z: differentiable_matrix_entropy(z, alpha), (Z,), eps=1e-6, atol=1e-6,
    )


@pytest.mark.parametrize("alpha", [1.0, 2.0])
def test_gradient_with_degenerate_spectrum(alpha: float) -> None:
    # Filas ortonormales escaladas: los N autovalores de K valen 1/N (degenerados).
    torch.manual_seed(1)
    Q, _ = torch.linalg.qr(torch.randn(8, 3, dtype=torch.float64))
    Z = (3.0 * Q.T).requires_grad_()
    value = differentiable_matrix_entropy(Z, alpha)
    assert value.item() == pytest.approx(1.0)
    (grad,) = torch.autograd.grad(value, Z)
    # Máximo de la entropía: el gradiente es finito y nulo.
    assert torch.isfinite(grad).all()
    assert grad.abs().max().item() < 1e-10
    assert torch.autograd.gradcheck(
        lambda z: differentiable_matrix_entropy(z, alpha), (Z,), eps=1e-6, atol=1e-6,
    )


def test_gradient_finite_for_rank_one() -> None:
    # Rango 1 con alpha=1: lambda_i = 0 haría diverger log; el gradiente sigue finito.
    u, v = torch.randn(5, 1, dtype=torch.float64), torch.randn(1, 7, dtype=torch.float64)
    Z = (u @ v).requires_grad_()
    for alpha in (1.0, 2.0):
        value = differentiable_matrix_entropy(Z, alpha)
        assert value.item() == pytest.approx(0.0, abs=1e-6)
        (grad,) = torch.autograd.grad(value, Z)
        assert torch.isfinite(grad).all()


@pytest.mark.parametrize("alpha", [1.0, 2.0])
@pytest.mark.parametrize("scale", [1e-8, 1e-4, 1.0, 1e4])
def test_scale_invariance(alpha: float, scale: float) -> None:
    # S(cZ) = S(Z): K = Z Z^T / tr(Z Z^T) no depende de c. Caso de la revisión:
    # Z = c I_2 tiene espectro plano -> S = 1 y gradiente nulo para cualquier c > 0.
    eye = (scale * torch.eye(2, dtype=torch.float64)).requires_grad_()
    value = differentiable_matrix_entropy(eye, alpha)
    assert value.item() == pytest.approx(1.0, abs=1e-9)
    (grad,) = torch.autograd.grad(value, eye)
    assert grad.abs().max().item() < 1e-6
    torch.manual_seed(5)
    Z = torch.randn(6, 4, dtype=torch.float64)
    reference = differentiable_matrix_entropy(Z, alpha).item()
    assert differentiable_matrix_entropy(scale * Z, alpha).item() == pytest.approx(
        reference, rel=1e-9)


@pytest.mark.parametrize("alpha", [1.0, 2.0])
def test_zero_matrix_defined(alpha: float) -> None:
    # Z = 0 no tiene espectro: se define S(0) = 0 con gradiente nulo (sin NaN).
    Z = torch.zeros(4, 3, dtype=torch.float64, requires_grad=True)
    value = differentiable_matrix_entropy(Z, alpha)
    assert value.item() == 0.0
    (grad,) = torch.autograd.grad(value, Z)
    assert torch.equal(grad, torch.zeros_like(grad))


@pytest.mark.parametrize("alpha", [1.0, 2.0])
@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_scale_invariance_at_float64_extremes(alpha: float, scale: float) -> None:
    Z = torch.diag(torch.tensor([1.0, 2.0], dtype=torch.float64)).requires_grad_()
    expected = differentiable_matrix_entropy(Z, alpha)
    actual = differentiable_matrix_entropy(Z * scale, alpha)
    assert actual.item() == pytest.approx(expected.item())
    (grad,) = torch.autograd.grad(actual, Z)
    (expected_grad,) = torch.autograd.grad(expected, Z)
    torch.testing.assert_close(grad, expected_grad)


def test_layer_entropy_ignores_fully_padded_prompts() -> None:
    hidden = torch.stack([torch.eye(2), torch.full((2, 2), float("nan"))]).requires_grad_()
    mask = torch.tensor([[True, True], [False, False]])
    assert layer_entropy(hidden, attention_mask=mask).item() == pytest.approx(1.0)
    value = layer_entropy(hidden, attention_mask=torch.zeros_like(mask))
    assert value.item() == 0.0
    (grad,) = torch.autograd.grad(value, hidden)
    assert torch.equal(grad, torch.zeros_like(grad))
    with pytest.raises(ValueError, match="attention_mask"):
        layer_entropy(hidden, attention_mask=mask[:1])


@pytest.mark.parametrize("alpha", [1.0, 2.0])
def test_value_matches_matrix_entropy(alpha: float) -> None:
    torch.manual_seed(2)
    Z = torch.randn(10, 6)
    assert differentiable_matrix_entropy(Z, alpha).item() == pytest.approx(
        matrix_entropy(Z, alpha=alpha), rel=1e-8,
    )
    raw = differentiable_matrix_entropy(Z, alpha, normalize=False).item()
    assert raw == pytest.approx(matrix_entropy(Z, alpha=alpha, normalize=False), rel=1e-8)
    with pytest.raises(ValueError):
        differentiable_matrix_entropy(Z, alpha=0.5)


def test_layer_entropy_ignores_padding() -> None:
    torch.manual_seed(3)
    a, b = torch.randn(5, 8), torch.randn(3, 8)
    hidden = torch.zeros(2, 5, 8)
    hidden[0], hidden[1, :3] = a, b
    hidden[1, 3:] = 100.0                  # basura en las posiciones de padding
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    expected = (differentiable_matrix_entropy(a) + differentiable_matrix_entropy(b)) / 2
    assert layer_entropy(hidden, 2.0, mask).item() == pytest.approx(expected.item())
    states = [hidden * 0 + 1, hidden, hidden]
    assert bottleneck_entropy(states, [1, 2], 2.0, mask).item() == pytest.approx(
        2 * expected.item())
    with pytest.raises(ValueError):
        bottleneck_entropy(states, [3])
    with pytest.raises(ValueError):
        bottleneck_entropy(states, [0])


def test_config_parsing_and_validation() -> None:
    cfg = train_script.train_config(yaml.safe_load("""
training:
  entropy_regularization: {lambda: 0.5, layers: [1, 2], alpha: 1}
"""))
    assert cfg.entropy_regularization == EntropyRegConfig(weight=0.5, layers=(1, 2), alpha=1.0)
    assert train_script.train_config({"training": {}}).entropy_regularization is None
    assert EntropyRegConfig.from_dict({"lambda": 1.0}).layers == "auto"
    for bad in ({"weight": -1.0}, {"weight": 1.0, "alpha": 3},
                {"weight": 1.0, "layers": [0]}, {"weight": 1.0, "layers": [1, 1]},
                {"weight": 1.0, "layers": "last"}):
        with pytest.raises(ValueError):
            EntropyRegConfig(**bad)


def test_entropy_reg_config_loads() -> None:
    from pathlib import Path

    from layercollapse.config import load_config

    root = Path(__file__).resolve().parents[1]
    tcfg = train_script.train_config(load_config(root / "configs/train_entropy_reg.yaml"))
    assert tcfg.entropy_regularization == EntropyRegConfig(weight=0.1, layers="auto", alpha=2.0)
    baseline = train_script.train_config(load_config(root / "configs/train_baseline.yaml"))
    assert baseline.entropy_regularization is None
    assert tcfg.max_steps == baseline.max_steps and tcfg.seed == baseline.seed


def _blocks(tok) -> torch.Tensor:
    return pack_texts(tok, ["abcdefgh ijklmnop " * 6] * 4, seq_len=16)


def _entropy(model, blocks: torch.Tensor, layer: int) -> float:
    model.eval()
    with torch.no_grad():
        states = model(input_ids=blocks, output_hidden_states=True).hidden_states
    return bottleneck_entropy(states, [layer]).item()


def _one_step(model, tok, blocks, weight: float):
    # lr pequeño: el primer paso de AdamW es ~lr * signo(g) en cada parámetro; con lr
    # grande (1e-2) el paso deja de ser local y no garantiza subir la entropía.
    reg = EntropyRegConfig(weight=weight, layers=(1,), alpha=2.0)
    cfg = TrainConfig(max_steps=1, batch_size=len(blocks), lr=1e-3, warmup_steps=0,
                      log_every=1, eval_every=1, max_grad_norm=1e9, weight_decay=0.0,
                      entropy_regularization=reg)
    return train_mod.train(model, tok, blocks, blocks, [], cfg, [], device="cpu")


def test_one_step_increases_regularized_entropy(tiny_gpt_neox, tiny_tokenizer) -> None:
    blocks = _blocks(tiny_tokenizer)
    before = _entropy(tiny_gpt_neox, blocks, 1)

    regularized = copy.deepcopy(tiny_gpt_neox)
    res = _one_step(regularized, tiny_tokenizer, blocks, weight=10.0)
    after = _entropy(regularized, blocks, 1)
    assert after > before + 1e-3
    # El log registra la entropía antes del paso y loss_LM sin el término de regularización.
    assert list(res.log.columns) == ["step", "lr", "loss", "grad_norm", "reg_entropy"]
    assert res.log["reg_entropy"].iloc[0] == pytest.approx(before, rel=1e-6)
    assert res.eval["reg_layers"].tolist() == ["1", "1"]

    # Con lambda = 0 el mismo paso sube menos la entropía de la capa 1.
    baseline = copy.deepcopy(tiny_gpt_neox)
    _one_step(baseline, tiny_tokenizer, blocks, weight=0.0)
    assert after > _entropy(baseline, blocks, 1)


def test_auto_layers_use_compression_layer(tiny_gpt_neox, tiny_tokenizer) -> None:
    blocks = _blocks(tiny_tokenizer)
    reg = EntropyRegConfig(weight=0.1, layers="auto")
    cfg = TrainConfig(max_steps=1, batch_size=2, warmup_steps=0, log_every=1, eval_every=1,
                      entropy_regularization=reg)
    prompts = ["abcdefgh abcd", "hgfedcba hgfe"]
    model = copy.deepcopy(tiny_gpt_neox)
    res = train_mod.train(model, tiny_tokenizer, blocks, blocks, prompts, cfg, [],
                          device="cpu")
    first = res.layers[res.layers["step"] == 0]
    expected = compression_layer(first["prompt_entropy"], first["layer"])
    assert res.eval["reg_layers"].tolist() == [str(expected)] * 2
    assert math.isfinite(res.log["reg_entropy"].iloc[0])
    with pytest.raises(ValueError):
        train_mod.train(copy.deepcopy(tiny_gpt_neox), tiny_tokenizer, blocks, blocks, [], cfg,
                        [], device="cpu")


@pytest.mark.parametrize("final_layer", ["pre_norm", "post_norm"])
def test_regularizer_uses_configured_final_layer(final_layer: str) -> None:
    torch.manual_seed(0)
    model, tok, device = load_model("tiny:gpt_neox", device="cpu", final_layer=final_layer)
    blocks = _blocks(tok)[:2]
    layer = model.config.num_hidden_layers
    states = torch.stack([hidden_states(model, input_ids=block)[layer] for block in blocks])
    expected = layer_entropy(states, alpha=2.0).item()
    cfg = TrainConfig(
        max_steps=1, batch_size=len(blocks), warmup_steps=0, log_every=1, eval_every=1,
        entropy_regularization=EntropyRegConfig(weight=0.1, layers=(layer,), alpha=2.0),
    )
    result = train_mod.train(model, tok, blocks, blocks, [], cfg, [], device=device)
    assert result.log["reg_entropy"].iloc[0] == pytest.approx(expected, rel=1e-6)
