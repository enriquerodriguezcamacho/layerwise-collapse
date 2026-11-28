"""Perturbaciones reproducibles de prompts tokenizados para métricas de invarianza.

Skean et al. (2025), apéndice D, aplican en secuencia tres operaciones de
NLPAug sobre el texto: división de palabras, edición aleatoria de caracteres
y sustitución por teclas vecinas. Para InfoNCE y DiME comparan dos vistas
aumentadas entre sí. Aquí se elige una operación por llamada y se generan
k vistas directamente sobre los IDs de tokens, sin retokenizar.
Referencia: https://proceedings.mlr.press/v267/skean25a.html
"""

from __future__ import annotations

from collections.abc import Sequence
from random import Random
from typing import Literal


def augment_batch(
    prompts: Sequence[Sequence[int]],
    *,
    k: int,
    method: Literal["delete", "swap", "replace"],
    p: float,
    vocab_size: int,
    seed: int,
) -> list[list[list[int]]]:
    """Devuelve las vistas agrupadas como ``[prompt][vista][token]``.

    Recibe IDs sin padding en el intervalo [0, vocab_size). Cada vista
    parte del prompt original y usa un generador local a la llamada.
    El borrado y la sustitución prueban cada token con probabilidad p.
    Si el borrado vacía un prompt no vacío, se conserva un token al azar.
    El intercambio recorre de izquierda a derecha los pares adyacentes:
    prueba cada par elegible con probabilidad p y salta ambos tokens
    cuando los intercambia. La sustitución muestrea uniformemente del
    vocabulario completo y puede volver a seleccionar el mismo ID.
    """
    if method not in ("delete", "swap", "replace"):
        raise ValueError(f"método de aumento desconocido: {method}")
    if not 0 <= p <= 1:
        raise ValueError("p debe estar entre 0 y 1")
    if k < 0:
        raise ValueError("k debe ser no negativo")
    if vocab_size <= 0:
        raise ValueError("vocab_size debe ser positivo")

    rng = Random(seed)
    batch = []
    for tokens in prompts:
        if any(not 0 <= token < vocab_size for token in tokens):
            raise ValueError("el prompt contiene IDs fuera del vocabulario")
        batch.append([_augment(tokens, method, p, vocab_size, rng) for _ in range(k)])
    return batch


def _augment(
    tokens: Sequence[int], method: str, p: float, vocab_size: int, rng: Random,
) -> list[int]:
    """Genera una vista usando el estado actual del generador."""
    if p == 0:
        return list(tokens)
    if method == "delete":
        kept = [token for token in tokens if rng.random() >= p]
        return kept or ([rng.choice(tokens)] if len(tokens) else [])
    if method == "replace":
        return [rng.randrange(vocab_size) if rng.random() < p else token for token in tokens]

    view = list(tokens)
    i = 0
    while i + 1 < len(view):
        if rng.random() < p:
            view[i], view[i + 1] = view[i + 1], view[i]
            i += 2
        else:
            i += 1
    return view
