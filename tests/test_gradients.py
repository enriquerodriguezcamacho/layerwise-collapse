"""Comprueba las proyecciones, el padding y la limpieza de gradientes en CPU."""

from __future__ import annotations

import pytest
import torch

from layercollapse.gradients import qk_grad_norms


def test_gpt_neox_reconstructs_projection_gradients(tiny_gpt_neox, random_input_ids):
    model = tiny_gpt_neox
    batch = {"input_ids": random_input_ids(n_tokens=7, batch=2)}
    layer = model.gpt_neox.layers[0].attention
    projections = []

    def capture_projection(_module, args, output):
        output.retain_grad()
        projections.append((args[0], output))

    handle = layer.query_key_value.register_forward_hook(capture_projection)
    try:
        norms = qk_grad_norms(model, batch)
    finally:
        handle.remove()

    hidden, qkv = projections[0]
    # Camino del forward de GPTNeoX hasta la separación en Q, K y V.
    dq, dk, _ = qkv.grad.unflatten(-1, (-1, 3 * layer.head_size)).transpose(1, 2).chunk(3, -1)
    for name, derivative in (("q", dq), ("k", dk)):
        # Para una proyección lineal, dL/dW es la contracción dL/dsalida con la entrada.
        reconstructed = torch.einsum("bhtd,bti->hdi", derivative, hidden.detach())
        assert reconstructed.norm().item() > 0
        assert norms[1][name] == pytest.approx(reconstructed.norm().item(), rel=1e-5)


def test_llama_projection_weights(tiny_llama, random_input_ids):
    model = tiny_llama
    ids = random_input_ids(n_tokens=7)
    norms = qk_grad_norms(model, {"input_ids": ids})
    loss = model(input_ids=ids, labels=ids, use_cache=False).loss
    for index, layer in enumerate(model.model.layers, start=1):
        q, k = torch.autograd.grad(
            loss, (layer.self_attn.q_proj.weight, layer.self_attn.k_proj.weight),
            retain_graph=True,
        )
        assert norms[index] == pytest.approx({"q": q.norm().item(), "k": k.norm().item()})


def test_mamba_projection_rows(tiny_mamba, random_input_ids):
    model = tiny_mamba
    ids = random_input_ids(n_tokens=7)
    norms = qk_grad_norms(model, {"input_ids": ids})
    loss = model(input_ids=ids, labels=ids, use_cache=False).loss
    for index, layer in enumerate(model.backbone.layers, start=1):
        (grad,) = torch.autograd.grad(loss, (layer.mixer.x_proj.weight,), retain_graph=True)
        b, c = grad[-2 * model.config.state_size:].chunk(2, dim=0)
        assert min(b.norm().item(), c.norm().item()) > 0
        assert norms[index] == pytest.approx({"q": b.norm().item(), "k": c.norm().item()}, rel=1e-5)


def test_right_padding_and_gradient_cleanup(tiny_model, random_input_ids):
    ids = random_input_ids(n_tokens=7)
    expected = qk_grad_norms(tiny_model, {"input_ids": ids})
    padded_ids = torch.nn.functional.pad(ids, (0, 3))
    mask = torch.nn.functional.pad(torch.ones_like(ids), (0, 3))
    first_param = next(tiny_model.parameters())
    first_param.grad = torch.ones_like(first_param)

    with torch.no_grad():
        actual = qk_grad_norms(
            tiny_model, {"input_ids": padded_ids, "attention_mask": mask, "labels": padded_ids},
        )

    assert list(actual) == list(range(1, tiny_model.config.num_hidden_layers + 1))
    for index in actual:
        assert actual[index] == pytest.approx(expected[index], rel=1e-4, abs=0)
    assert torch.equal(mask, torch.nn.functional.pad(torch.ones_like(ids), (0, 3)))
    assert torch.all(padded_ids[:, 7:] == 0)
    assert all(param.grad is None for param in tiny_model.parameters())


def test_left_padding_preserves_boolean_attention_mask(tiny_gpt_neox, random_input_ids):
    ids = random_input_ids(n_tokens=7)
    padded = torch.nn.functional.pad(ids, (2, 0))
    mask = torch.tensor([[False, False, True, True, True, True, True, True, True]])
    expected = qk_grad_norms(
        tiny_gpt_neox, {"input_ids": padded, "attention_mask": mask.long()},
    )
    actual = qk_grad_norms(tiny_gpt_neox, {"input_ids": padded, "attention_mask": mask})
    assert mask[0, 2:].all()
    for layer in actual:
        assert actual[layer] == pytest.approx(expected[layer])
