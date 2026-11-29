"""Revisiones intermedias de entrenamiento (checkpoints de Pythia en Hugging Face).

Pythia publica las revisiones ``step0``, ``step{2^k}`` para ``k = 0..9`` y ``step1000`` a
``step143000`` cada 1000 pasos (Biderman et al., 2023, *Pythia*, sección 2).
"""

from __future__ import annotations

import re

PYTHIA_FINAL_STEP = 143_000

# Escala aproximadamente logarítmica: inicialización, potencias de 2 hasta 512, después
# duplicando desde 1000 (solo existen múltiplos de 1000) y el checkpoint final.
DEFAULT_REVISIONS: tuple[str, ...] = tuple(
    f"step{step}"
    for step in (
        0, *(2**k for k in range(10)),
        *(1000 * 2**k for k in range(8)),
        PYTHIA_FINAL_STEP,
    )
)

_STEP_PATTERN = re.compile(r"step(\d+)")


def parse_step(revision: str) -> int:
    """Convierte una revisión ``step<N>`` en el entero ``N`` (p. ej. ``"step1000" -> 1000``)."""
    match = _STEP_PATTERN.fullmatch(revision)
    if match is None:
        raise ValueError(f"Revisión sin paso de entrenamiento (se espera 'step<N>'): {revision!r}")
    return int(match.group(1))
