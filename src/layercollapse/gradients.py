"""Normas de gradiente por capa para el diagnóstico de la fase 2 de `docs/plan.md`."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from transformers import PreTrainedModel


def _projection_gradients(
    layer: torch.nn.Module, architecture: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extrae los bloques de filas que corresponden a las dos proyecciones."""
    if architecture == "gpt_neox":
        attention = layer.attention
        grad = attention.query_key_value.weight.grad
        # El forward agrupa Q, K y V dentro de cada cabeza.
        heads = grad.reshape(-1, 3, attention.head_size, grad.shape[-1])
        return heads[:, 0], heads[:, 1]
    if architecture == "llama":
        return layer.self_attn.q_proj.weight.grad, layer.self_attn.k_proj.weight.grad

    mixer = layer.mixer
    _, b, c = mixer.x_proj.weight.grad.split(
        (mixer.time_step_rank, mixer.ssm_state_size, mixer.ssm_state_size), dim=0,
    )
    return b, c


@torch.enable_grad()
def qk_grad_norms(
    model: PreTrainedModel, batch: Mapping[str, torch.Tensor],
) -> dict[int, dict[str, float]]:
    """Calcula ||∂L/∂W||_F = sqrt(sum_ij (∂L/∂W_ij)^2) para Q y K.

    L es la entropía cruzada causal del lote, con `input_ids`, una
    `attention_mask` opcional y `labels` opcionales (por defecto, `input_ids`).
    Se ignoran las transiciones que incluyen padding. Los bloques se numeran
    desde 1, como en la extracción de métricas (0 son los embeddings).

    En Mamba se usa W_B como «q» y W_C como «k». Son las proyecciones de
    `x_proj` que condicionan al contenido la escritura y lectura del estado
    del SSM, respectivamente. Se excluyen las filas del paso temporal Δ.

    Requiere pesos diferenciables en las proyecciones. Descarta los gradientes
    previos y limpia los del diagnóstico incluso si falla el cálculo.
    """
    architecture = model.config.model_type
    if architecture not in {"gpt_neox", "llama", "mamba"}:
        raise ValueError(f"Arquitectura no soportada: {architecture}")

    model.zero_grad(set_to_none=True)
    try:
        inputs = dict(batch)
        labels = inputs.pop("labels", inputs["input_ids"])
        if "attention_mask" in inputs:
            valid = inputs["attention_mask"].to(dtype=torch.bool, copy=True)
            # El modelo desplaza las etiquetas un token al calcular la loss.
            valid[:, 1:] = valid[:, 1:] & valid[:, :-1]
            labels = labels.masked_fill(~valid, -100)

        model(**inputs, labels=labels, use_cache=False).loss.backward()
        return {
            index: {
                name: torch.linalg.vector_norm(
                    grad.to(dtype=torch.promote_types(grad.dtype, torch.float32))
                ).item()
                for name, grad in zip(("q", "k"), _projection_gradients(layer, architecture))
            }
            for index, layer in enumerate(model.base_model.layers, start=1)
        }
    finally:
        model.zero_grad(set_to_none=True)
