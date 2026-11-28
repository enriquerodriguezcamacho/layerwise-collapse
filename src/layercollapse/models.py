"""Carga de modelos y extracción de hidden states por capa.

La carga (``load_model``, con red) está separada de la extracción (``hidden_states``), que
acepta cualquier modelo ya construido —descargado o creado desde config en los tests— y
puede recibir texto o directamente ``input_ids``/``attention_mask``.
"""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def load_model(name: str, revision: str = "main", dtype: str = "float32", device: str = "auto"):
    """Carga modelo y tokenizer de Hugging Face. Funciona igual para Pythia, Llama o Mamba (-hf)."""
    dev = resolve_device(device)
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, torch_dtype=getattr(torch, dtype)
    ).to(dev)
    model.eval()
    return model, tok, dev


def encode(tok, text: str, max_length: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokeniza un prompt y devuelve ``(input_ids, attention_mask)``, ambos de forma ``(1, N)``."""
    enc = tok(text, return_tensors="pt", truncation=True, max_length=max_length)
    ids = enc["input_ids"]
    mask = enc.get("attention_mask")
    if mask is None:
        mask = torch.ones_like(ids)
    return ids, mask


@torch.no_grad()
def hidden_states(
    model,
    tok=None,
    text: str | None = None,
    device=None,
    max_length: int = 128,
    *,
    input_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
) -> list[torch.Tensor]:
    """Devuelve una lista de ``L+1`` tensores ``Z`` de forma ``(N, D)``: embeddings + cada capa.

    Entrada: o bien ``tok`` + ``text`` (se tokeniza con truncado a ``max_length``), o bien
    ``input_ids`` de forma ``(N,)`` o ``(1, N)`` con ``attention_mask`` opcional. Se procesa
    un único prompt. Las posiciones de padding (``attention_mask == 0``) se eliminan, de modo
    que ``N`` es el número de tokens reales. ``device`` por defecto es el del modelo.
    Los tensores devueltos están en CPU y en ``float32``.
    """
    if input_ids is None:
        if tok is None or text is None:
            raise ValueError("hace falta `input_ids` o bien `tok` y `text`")
        input_ids, mask_from_tok = encode(tok, text, max_length)
        if attention_mask is None:
            attention_mask = mask_from_tok
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    if input_ids.dim() != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"se espera un único prompt, input_ids tiene forma {tuple(input_ids.shape)}")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    attention_mask = attention_mask.reshape(input_ids.shape)

    if device is None:
        device = next(model.parameters()).device
    out = model(
        input_ids=input_ids.to(device),
        attention_mask=attention_mask.to(device),
        output_hidden_states=True,
    )
    keep = attention_mask[0].bool().cpu()
    return [h[0].float().cpu()[keep] for h in out.hidden_states]
