"""Tests de extracción de hidden states sobre modelos tiny (GPT-NeoX, Llama, Mamba)."""

from __future__ import annotations

import pytest
import torch

from conftest import HIDDEN_SIZE, build_tiny_model
from layercollapse.metrics import curvature, effective_rank, matrix_entropy
from layercollapse.models import batched_hidden_states, hidden_states, load_model


def test_final_layer_matches_norm_input_or_output(tiny_model, random_input_ids, monkeypatch):
    ids = random_input_ids(n_tokens=8)
    arch = tiny_model.config.model_type
    final_norm = {
        "gpt_neox": lambda: tiny_model.gpt_neox.final_layer_norm,
        "llama": lambda: tiny_model.model.norm,
        "mamba": lambda: tiny_model.backbone.norm_f,
    }[arch]()
    captured = []
    with final_norm.register_forward_pre_hook(lambda _module, args: captured.append(args[0])):
        with torch.no_grad():
            original = tiny_model(input_ids=ids, output_hidden_states=True).hidden_states

    pre_norm = hidden_states(tiny_model, input_ids=ids)
    torch.testing.assert_close(pre_norm[-1], captured[0][0], rtol=0, atol=0)
    assert not torch.allclose(pre_norm[-1], original[-1][0])
    for actual, expected in zip(pre_norm[:-1], original[:-1]):
        torch.testing.assert_close(actual, expected[0], rtol=0, atol=0)

    # Reutiliza los mismos pesos para comprobar también la opción de carga.
    with monkeypatch.context() as patch:
        patch.setattr("layercollapse.models._build_tiny_model", lambda _arch: (tiny_model, None))
        patch.setattr(tiny_model, "_layercollapse_final_layer", "pre_norm", raising=False)
        model, _, _ = load_model(f"tiny:{arch}", device="cpu", final_layer="post_norm")
        post_norm = hidden_states(model, input_ids=ids)
    for actual, expected in zip(post_norm, original):
        torch.testing.assert_close(actual, expected[0], rtol=0, atol=0)


def test_load_model_rejects_invalid_final_layer():
    with pytest.raises(ValueError, match="model.final_layer"):
        load_model("tiny:gpt_neox", final_layer="invalid")


def test_layer_count_and_shapes(tiny_model, random_input_ids):
    ids = random_input_ids(n_tokens=12)
    hs = hidden_states(tiny_model, input_ids=ids)
    assert len(hs) == tiny_model.config.num_hidden_layers + 1
    for Z in hs:
        assert Z.shape == (12, HIDDEN_SIZE)
        assert Z.dtype == torch.float32
        assert torch.isfinite(Z).all()


def test_accepts_1d_input_ids(tiny_model, random_input_ids):
    ids = random_input_ids(n_tokens=10)
    a = hidden_states(tiny_model, input_ids=ids)
    b = hidden_states(tiny_model, input_ids=ids[0])
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y)


@pytest.mark.parametrize("arch", ["gpt_neox", "llama", "mamba"])
def test_deterministic_with_seed(arch, random_input_ids):
    ids = random_input_ids(n_tokens=8, seed=3)
    a = hidden_states(build_tiny_model(arch, seed=1), input_ids=ids)
    b = hidden_states(build_tiny_model(arch, seed=1), input_ids=ids)
    c = hidden_states(build_tiny_model(arch, seed=2), input_ids=ids)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    # Semilla distinta -> pesos distintos -> representaciones distintas en la última capa.
    assert not torch.allclose(a[-1], c[-1])


def test_right_padding_is_removed(tiny_model, random_input_ids):
    """En un modelo causal, el padding a la derecha no altera los tokens previos: tras quitarlo
    con la ``attention_mask`` hay que recuperar exactamente las representaciones sin padding."""
    n, pad = 9, 4
    ids = random_input_ids(n_tokens=n)
    padded = torch.cat([ids, torch.zeros(1, pad, dtype=ids.dtype)], dim=1)
    mask = torch.cat([torch.ones(1, n), torch.zeros(1, pad)], dim=1).long()
    ref = hidden_states(tiny_model, input_ids=ids)
    got = hidden_states(tiny_model, input_ids=padded, attention_mask=mask)
    for x, y in zip(ref, got):
        assert y.shape == (n, HIDDEN_SIZE)
        torch.testing.assert_close(x, y, rtol=1e-4, atol=1e-5)


def test_left_padding_is_removed_in_single_prompt_path(tiny_model, random_input_ids):
    """Auditoría (#40): con padding a la izquierda en el camino por prompt, las posiciones y el
    estado causal (Mamba) deben coincidir con los del prompt sin padding."""
    n, pad = 9, 4
    ids = random_input_ids(n_tokens=n)
    padded = torch.cat([torch.zeros(1, pad, dtype=ids.dtype), ids], dim=1)
    mask = torch.cat([torch.zeros(1, pad), torch.ones(1, n)], dim=1).long()
    ref = hidden_states(tiny_model, input_ids=ids)
    got = hidden_states(tiny_model, input_ids=padded, attention_mask=mask)
    for x, y in zip(ref, got):
        assert y.shape == (n, HIDDEN_SIZE)
        torch.testing.assert_close(x, y, rtol=1e-4, atol=1e-5)


def test_text_and_input_ids_agree(tiny_gpt_neox, tiny_tokenizer):
    text = "Layer by layer, hello world!"
    from_text = hidden_states(tiny_gpt_neox, tiny_tokenizer, text, torch.device("cpu"), max_length=64)
    ids = tiny_tokenizer(text, return_tensors="pt")["input_ids"]
    assert ids.shape[1] == len(text)                     # tokenizer a nivel de carácter
    from_ids = hidden_states(tiny_gpt_neox, input_ids=ids)
    assert len(from_text) == tiny_gpt_neox.config.num_hidden_layers + 1
    for x, y in zip(from_text, from_ids):
        torch.testing.assert_close(x, y)


def test_text_is_truncated_to_max_length(tiny_llama, tiny_tokenizer):
    hs = hidden_states(tiny_llama, tiny_tokenizer, "a" * 50, max_length=20)
    assert all(Z.shape == (20, HIDDEN_SIZE) for Z in hs)


def test_requires_ids_or_text(tiny_gpt_neox, random_input_ids):
    with pytest.raises(ValueError):
        hidden_states(tiny_gpt_neox)
    with pytest.raises(ValueError):
        hidden_states(tiny_gpt_neox, input_ids=random_input_ids(batch=2))


@pytest.mark.parametrize("padding_side", ["left", "right"])
@pytest.mark.parametrize("final_layer", ["pre_norm", "post_norm"])
def test_batched_metrics_match_individual(
    tiny_model, tiny_tokenizer, monkeypatch, padding_side, final_layer,
):
    monkeypatch.setattr(tiny_tokenizer, "padding_side", padding_side)
    monkeypatch.setattr(tiny_model, "_layercollapse_final_layer", final_layer, raising=False)
    texts = ["Hola", "Capa a capa", "Un prompt más largo"]
    max_length = 13
    got = batched_hidden_states(tiny_model, tiny_tokenizer, texts, max_length=max_length)
    assert len(got) == len(texts)

    for text, layers in zip(texts, got):
        expected = hidden_states(tiny_model, tiny_tokenizer, text, max_length=max_length)
        assert len(layers) == len(expected)
        for Z, ref in zip(layers, expected):
            assert Z.shape == (min(len(text), max_length), HIDDEN_SIZE)
            torch.testing.assert_close(Z, ref, atol=1e-5, rtol=0)
            for metric in (matrix_entropy, effective_rank, curvature):
                assert metric(Z) == pytest.approx(metric(ref), abs=1e-5, rel=0)
