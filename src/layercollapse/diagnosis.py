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
    recovery: float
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


def _episode(y: np.ndarray, drop: float) -> tuple[int, int | None, int]:
    """Posiciones (pico, inicio, suelo) del primer episodio de caída de ``y``.

    Con M_l = max_{j<l} y_j el máximo acumulado antes de la capa l:

        l_on = min{ l >= 1 : y_l <= (1 - drop) * M_l }      (inicio)
        p    = argmax_{j < l_on} y_j                        (pico de referencia)
        r    = min{ l > l_on : y_l > y_p }                  (la curva supera el pico: fin)
        m    = argmin_{l_on <= l < r} y_l                   (suelo del episodio)

    Si no hay inicio, el episodio va del máximo global p = argmax y a su mínimo posterior.
    En empates se toma la primera aparición. Todos los valores entre p y m quedan en
    [y_m, y_p], así que la concentración está en [0, 1].
    """
    _check_fraction("drop", drop, include_one=False)
    if y.max() <= 0:
        raise ValueError("el máximo de la curva debe ser positivo")
    running = np.maximum.accumulate(y)
    below = np.flatnonzero(y[1:] <= (1.0 - drop) * running[:-1]) + 1
    if below.size == 0:
        peak = int(np.argmax(y))
        return peak, None, peak + int(np.argmin(y[peak:]))
    onset = int(below[0])
    peak = int(np.argmax(y[:onset]))
    above = np.flatnonzero(y[onset:] > y[peak])
    end = onset + int(above[0]) if above.size else y.size
    return peak, onset, onset + int(np.argmin(y[onset:end]))


def collapse_onset(
    values: ArrayLike, layers: ArrayLike | None = None, drop: float = 0.1,
) -> int | None:
    """Inicio del primer episodio de caída de una curva positiva.

        M_l  = max_{j<l} y_j                                (máximo acumulado)
        l_on = min{ l >= 1 : y_l <= (1 - drop) * M_l }

    Devuelve ``None`` si la curva nunca cae un ``drop`` por debajo de su máximo acumulado.
    ``l_on`` es la primera capa cuya salida ya muestra la caída; el bloque responsable es la
    transición l_on - 1 -> l_on. Al comparar con el máximo acumulado, una subida inicial no
    cuenta como caída y se detecta un valle intermedio aunque la curva se recupere después
    (y su máximo global quede al final). Si la curva sube hasta su máximo y luego cae, es la
    primera caída tras ese máximo. El criterio es multiplicativo, así que es el mismo en
    escala lineal y logarítmica.
    """
    y, idx = _curve(values, layers)
    onset = _episode(y, drop)[1]
    return None if onset is None else int(idx[onset])


def drop_concentration(
    values: ArrayLike, layers: ArrayLike | None = None, drop: float = 0.1, log: bool = False,
) -> float:
    """Fracción de la caída del primer episodio que ocurre en un único bloque.

        c = max_{p < l <= m} (y_{l-1} - y_l) / (y_p - y_m)   en [0, 1]

    con p el pico de referencia y m el suelo del episodio (``_episode``). Es la máxima
    derivada discreta relativa a la caída total del episodio. Escalón: c = 1. Rampa lineal
    de k capas: c = 1/k. Vale 0 si la curva no baja. Es invariante a y -> a y (a > 0) y, si
    el episodio no cambia (p. ej., en una curva decreciente), también a y -> a y + b.

    Con ``log=True`` se aplica a log y_l (requiere y > 0; el episodio es el mismo porque el
    logaritmo es creciente): un decaimiento exponencial y_l = q^l (l = 0..k), el
    desvanecimiento gradual canónico, da entonces c = 1/k, mientras que en escala lineal
    concentra la caída en el primer bloque: c = (1 - q) / (1 - q^k).
    """
    y, idx = _curve(values, layers)
    peak, _, floor = _episode(y, drop)
    return _largest_drop(y, idx, peak, floor, log)[0]


def _largest_drop(
    y: np.ndarray, idx: np.ndarray, peak: int, floor: int, log: bool,
) -> tuple[float, int | None]:
    """Concentración c y capa de la mayor caída del episodio (``None`` si no baja).

        l_max = argmax_{p < l <= m} (y_{l-1} - y_l)      (en empate, la capa menos profunda)
    """
    if log:
        if np.any(y <= 0):
            raise ValueError("la escala logarítmica requiere valores positivos")
        y = np.log(y)
    segment = y[peak:floor + 1]
    total = segment[0] - segment[-1]
    if total <= 0:
        return 0.0, None
    steps = segment[:-1] - segment[1:]
    largest = int(np.argmax(steps))
    return float(steps[largest] / total), int(idx[peak + 1 + largest])


def collapse_profile(
    values: ArrayLike,
    layers: ArrayLike | None = None,
    drop: float = 0.1,
    abrupt_threshold: float = 0.5,
    log: bool = False,
) -> CollapseProfile:
    """Primer episodio de caída de una curva: pico, inicio, mayor caída, concentración,
    recuperación y tipo.

    Combina ``collapse_onset`` (umbral ``drop`` relativo al máximo acumulado) y
    ``drop_concentration`` (escala logarítmica si ``log``):

        kind = "none"     si l_on no existe
               "abrupt"   si c >= abrupt_threshold
               "gradual"  en otro caso

    Con ``abrupt_threshold = 0.5`` una caída es abrupta si al menos la mitad de la caída
    del episodio ocurre en un solo bloque; una rampa lineal de k >= 3 capas es gradual. La
    concentración se devuelve aunque ``kind`` sea ``"none"`` (caída tras el máximo global).

    - ``peak_layer``: pico de referencia p del episodio (el máximo global si no hay inicio).
    - ``max_drop_layer`` = argmax_{p < l <= m} (y_{l-1} - y_l) (en la escala elegida): capa
      donde ocurre la caída que decide la concentración. Puede no coincidir con
      ``onset_layer``: una curva puede empezar a bajar poco a poco y desplomarse más tarde.
    - ``recovery`` = y_L / y_p (siempre en escala lineal): valor de la última capa relativo
      al pico. Si es >= 1 - drop, la caída fue un valle transitorio (compresión en capas
      intermedias que no persiste hasta la salida); si es pequeño, el colapso persiste.
    """
    y, idx = _curve(values, layers)
    _check_fraction("abrupt_threshold", abrupt_threshold, include_one=True)
    peak, onset, floor = _episode(y, drop)
    concentration, max_drop_layer = _largest_drop(y, idx, peak, floor, log)
    if onset is None:
        kind = "none"
    else:
        kind = "abrupt" if concentration >= abrupt_threshold else "gradual"
    return CollapseProfile(
        peak_layer=int(idx[peak]),
        onset_layer=None if onset is None else int(idx[onset]),
        max_drop_layer=max_drop_layer,
        concentration=concentration,
        recovery=float(y[-1] / y[peak]),
        kind=kind,
    )
