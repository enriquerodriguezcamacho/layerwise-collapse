"""Diagnóstico capa a capa: compresión, colapso de rango y gradientes Q/K (fase 2 de
``docs/plan.md``).

Todas las funciones reciben una curva por capa ``y_l`` (una fila por capa del CSV, con
``layers`` consecutivas; 0 son los embeddings) y devuelven etiquetas de capa, no posiciones.

(a) ``compression_layer``: capa de máxima compresión (mínimo de la entropía de prompt).
(b) y (c) ``collapse_profile``: inicio de la caída de una curva que debería mantenerse
    (rango efectivo, normas de gradiente en W_Q / W_K) y si esa caída es gradual o abrupta.
(d) ``best_probe_layer``: mejor capa en probing lineal.

Referencias: Skean et al. (2025), *Layer by layer*, §4 (las capas intermedias superan a las
finales); Dong et al. (2021), *Attention is not all you need: pure attention loses rank
doubly exponentially with depth* (colapso de rango: los tokens convergen a un mismo vector);
Noci et al. (2022), *Signal propagation in transformers: theoretical perspectives and the
role of rank collapse*, NeurIPS 2022 (el colapso de rango hace que se desvanezcan los
gradientes de W_Q y W_K); Bengio et al. (1994) y Pascanu et al. (2013) (el desvanecimiento de gradientes
es multiplicativo con la profundidad).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

ArrayLike = Sequence[float] | np.ndarray


@dataclass(frozen=True)
class CollapseProfile:
    """Resumen de la caída de una curva por capa (ver ``collapse_profile``).

    ``kind`` vale ``"none"`` (no cae por debajo del umbral), ``"gradual"`` o ``"abrupt"``.
    """

    peak_layer: int
    onset_layer: int | None
    max_drop_layer: int | None
    concentration: float
    kind: str


def _curve(values: ArrayLike, layers: ArrayLike | None) -> tuple[np.ndarray, np.ndarray]:
    """Valida la curva y devuelve ``(y, capas)`` en float64 / int64.

    Las capas deben ser enteras y consecutivas: la concentración de la caída se mide por
    bloque (transición l-1 -> l), así que no se admiten huecos.
    """
    y = np.asarray(values, dtype=np.float64)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("se espera una curva 1-D con al menos una capa")
    if not np.all(np.isfinite(y)):
        raise ValueError("la curva contiene valores no finitos")
    if layers is None:
        return y, np.arange(y.size, dtype=np.int64)
    raw = np.asarray(layers)
    if raw.shape != y.shape:
        raise ValueError(f"valores {y.shape} y capas {raw.shape} con formas distintas")
    idx = raw.astype(np.int64)
    if not np.array_equal(idx, raw):
        raise ValueError("las capas deben ser enteras")
    if np.any(np.diff(idx) != 1):
        raise ValueError("las capas deben ser consecutivas y crecientes")
    return y, idx


def compression_layer(
    entropy: ArrayLike, layers: ArrayLike | None = None, skip_embeddings: bool = True,
) -> int:
    """Capa de máxima compresión (Skean et al., 2025, *Layer by layer*, §4).

        l_c = argmin_{l in 1..L} H(Z_l)

    con H la entropía de prompt (``metrics.matrix_entropy``) media sobre prompts. Con
    ``skip_embeddings`` se excluye la capa 0, que no es un bloque del modelo. En caso de
    empate se devuelve la capa menos profunda.

    Nota: la entropía de prompt (sobre sigma_i^2 / sum sigma^2) y el rango efectivo
    (log erank = entropía de sigma_i / sum sigma) son entropías espectrales de la misma Z,
    así que sus mínimos tienden a coincidir por construcción.
    """
    y, idx = _curve(entropy, layers)
    candidates = np.flatnonzero(idx >= 1) if skip_embeddings else np.arange(y.size)
    if candidates.size == 0:
        raise ValueError("no hay capas candidatas (solo embeddings)")
    return int(idx[candidates[np.argmin(y[candidates])]])


def best_probe_layer(accuracy: ArrayLike, layers: ArrayLike | None = None) -> int:
    """Mejor capa en probing lineal: l_p = argmax_l acc_l (empate: la menos profunda).

    Incluye los embeddings (capa 0) como referencia de bolsa de embeddings.
    """
    y, idx = _curve(accuracy, layers)
    return int(idx[np.argmax(y)])


def _check_fraction(name: str, value: float, include_one: bool) -> None:
    upper_ok = value <= 1 if include_one else value < 1
    if not (0 < value and upper_ok):
        interval = "(0, 1]" if include_one else "(0, 1)"
        raise ValueError(f"{name} debe estar en {interval}")


def collapse_onset(
    values: ArrayLike, layers: ArrayLike | None = None, drop: float = 0.1,
) -> int | None:
    """Inicio de la caída de una curva positiva tras su máximo.

        l* = argmax_l y_l                                   (primera aparición)
        l_on = min{ l > l* : y_l <= (1 - drop) * y_{l*} }

    Devuelve ``None`` si la curva nunca cae por debajo del umbral. ``l_on`` es la primera
    capa cuya salida ya muestra la caída; el bloque responsable es la transición
    l_on - 1 -> l_on. Al buscar solo después del pico, una subida inicial no cuenta.
    El criterio es multiplicativo, así que es el mismo en escala lineal y logarítmica.
    """
    y, idx = _curve(values, layers)
    _check_fraction("drop", drop, include_one=False)
    peak = int(np.argmax(y))
    if y[peak] <= 0:
        raise ValueError("el máximo de la curva debe ser positivo")
    below = np.flatnonzero(y[peak + 1:] <= (1.0 - drop) * y[peak])
    return int(idx[peak + 1 + below[0]]) if below.size else None


def drop_concentration(
    values: ArrayLike, layers: ArrayLike | None = None, log: bool = False,
) -> float:
    """Fracción de la caída total tras el máximo que ocurre en un único bloque.

        c = max_{l > l*} (y_{l-1} - y_l) / (y_{l*} - min_{l >= l*} y_l)   en [0, 1]

    Es la máxima derivada discreta relativa a la caída total. Escalón: c = 1. Rampa lineal
    de k capas: c = 1/k. Vale 0 si la curva no baja tras el máximo. Es invariante a
    y -> a y + b (a > 0).

    Con ``log=True`` se aplica a log y_l (requiere y > 0): un decaimiento exponencial
    y_l = q^l (l = 0..k), el desvanecimiento gradual canónico, da entonces c = 1/k, mientras
    que en escala lineal concentra la caída en el primer bloque: c = (1 - q) / (1 - q^k).
    """
    y, idx = _curve(values, layers)
    return _largest_drop(y, idx, log)[0]


def _largest_drop(y: np.ndarray, idx: np.ndarray, log: bool) -> tuple[float, int | None]:
    """Concentración c y capa de la mayor caída tras el máximo (``None`` si no baja).

        l_max = argmax_{l > l*} (y_{l-1} - y_l)      (en empate, la capa menos profunda)
    """
    if log:
        if np.any(y <= 0):
            raise ValueError("la escala logarítmica requiere valores positivos")
        y = np.log(y)
    peak = int(np.argmax(y))
    tail = y[peak:]
    total = tail[0] - tail.min()
    if total <= 0:
        return 0.0, None
    steps = tail[:-1] - tail[1:]
    largest = int(np.argmax(steps))
    return float(steps[largest] / total), int(idx[peak + 1 + largest])


def collapse_profile(
    values: ArrayLike,
    layers: ArrayLike | None = None,
    drop: float = 0.1,
    abrupt_threshold: float = 0.5,
    log: bool = False,
) -> CollapseProfile:
    """Pico, inicio de la caída, mayor caída, concentración y tipo de caída de una curva.

    Combina ``collapse_onset`` (umbral ``drop`` relativo al pico) y ``drop_concentration``
    (escala logarítmica si ``log``):

        kind = "none"     si l_on no existe
               "abrupt"   si c >= abrupt_threshold
               "gradual"  en otro caso

    Con ``abrupt_threshold = 0.5`` una caída es abrupta si al menos la mitad de la caída
    total ocurre en un solo bloque; una rampa lineal de k >= 3 capas es gradual. La
    concentración se devuelve aunque ``kind`` sea ``"none"``.

    ``max_drop_layer`` = argmax_{l > l*} (y_{l-1} - y_l) (en la escala elegida) es la capa
    donde ocurre la caída que decide la concentración. Puede no coincidir con ``onset_layer``:
    una curva puede empezar a bajar poco a poco y desplomarse más tarde.
    """
    y, idx = _curve(values, layers)
    _check_fraction("abrupt_threshold", abrupt_threshold, include_one=True)
    onset = collapse_onset(y, idx, drop)
    concentration, max_drop_layer = _largest_drop(y, idx, log)
    if onset is None:
        kind = "none"
    else:
        kind = "abrupt" if concentration >= abrupt_threshold else "gradual"
    return CollapseProfile(
        peak_layer=int(idx[np.argmax(y)]),
        onset_layer=onset,
        max_drop_layer=max_drop_layer,
        concentration=concentration,
        kind=kind,
    )
