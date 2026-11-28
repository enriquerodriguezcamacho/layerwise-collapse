"""Carga de modelos y extracción de hidden states por capa.

La carga (``load_model``, con red) está separada de la extracción (``hidden_states``), que
acepta cualquier modelo ya construido —descargado o creado desde config en los tests— y
puede recibir texto o directamente ``input_ids``/``attention_mask``.
"""

from __future__ import annotations

from inspect import signature

import torch
from tokenizers import Tokenizer, models
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def load_model(name: str, revision: str = "main", dtype: str = "float32", device: str = "auto"):
    """Carga desde Hugging Face o construye en memoria un modelo ``tiny:<arquitectura>``."""
    dev = resolve_device(device)
    if name.startswith("tiny:"):
        model, tok = _build_tiny_model(name.removeprefix("tiny:"))
        return model.to(device=dev, dtype=getattr(torch, dtype)).eval(), tok, dev

    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, torch_dtype=getattr(torch, dtype)
    ).to(dev)
    model.eval()
    return model, tok, dev


def _build_tiny_model(architecture: str) -> tuple[torch.nn.Module, PreTrainedTokenizerFast]:
    """Construye un modelo causal diminuto con un tokenizer ASCII local."""
    options = {
        "gpt_neox": dict(num_attention_heads=4, intermediate_size=64),
        "llama": dict(num_attention_heads=4, num_key_value_heads=2, intermediate_size=64),
        "mamba": dict(state_size=8, expand=2, conv_kernel=4),
    }
    if architecture not in options:
        raise ValueError(f"Arquitectura tiny desconocida: {architecture}")
    vocab = {token: i for i, token in enumerate(["<pad>", "<unk>", "<eos>"])}
    vocab.update({char: i for i, char in enumerate(map(chr, range(32, 127)), start=len(vocab))})
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>", eos_token="<eos>",
    )
    config = AutoConfig.for_model(
        architecture, vocab_size=128, hidden_size=32, num_hidden_layers=2,
        pad_token_id=tok.pad_token_id, bos_token_id=tok.eos_token_id,
        eos_token_id=tok.eos_token_id, **options[architecture],
    )
    return AutoModelForCausalLM.from_config(config), tok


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

    return _masked_hidden_states(model, input_ids, attention_mask, device)[0]


@torch.no_grad()
def batched_hidden_states(
    model, tok, texts: list[str], device=None, max_length: int = 128,
) -> list[list[torch.Tensor]]:
    """Devuelve por prompt las L+1 matrices (N_i, D) de tokens reales en CPU y float32."""
    if not texts:
        return []
    enc = tok(texts, return_tensors="pt", padding=len(texts) > 1, truncation=True,
              max_length=max_length, return_attention_mask=True)
    ids, mask = enc["input_ids"], enc["attention_mask"]
    forward_kwargs = {"use_cache": False}
    if tok.padding_side == "left":
        if model.config.model_type == "mamba":
            # Mamba arranca su estado causal en el primer token real con padding a la derecha.
            order = mask.argsort(dim=1, descending=True, stable=True)
            ids, mask = ids.gather(1, order), mask.gather(1, order)
        elif "position_ids" in signature(model.forward).parameters:
            forward_kwargs["position_ids"] = (mask.cumsum(dim=1) - 1).clamp_min(0)
    return _masked_hidden_states(model, ids, mask, device, **forward_kwargs)


def _masked_hidden_states(
    model, input_ids: torch.Tensor, attention_mask: torch.Tensor, device, **forward_kwargs,
) -> list[list[torch.Tensor]]:
    """Ejecuta el modelo y conserva los tokens reales en orden dentro de cada prompt."""
    if device is None:
        device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    if "position_ids" in forward_kwargs:
        forward_kwargs["position_ids"] = forward_kwargs["position_ids"].to(device)
    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
        **forward_kwargs,
    )
    keep = attention_mask.bool()
    return [
        [h[i, prompt_mask].float().cpu() for h in out.hidden_states]
        for i, prompt_mask in enumerate(keep)
    ]
