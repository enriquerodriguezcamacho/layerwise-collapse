"""Diagnóstico capa a capa con curvas sintéticas de solución conocida (escalón, rampa, exponencial)."""

from __future__ import annotations

import numpy as np
import pytest

from layercollapse.diagnosis import (
    best_probe_layer,
    collapse_onset,
    collapse_profile,
    compression_layer,
    drop_concentration,
)

# Misma altura inicial (10) y final (2): solo cambia cómo se reparte la caída.
STEP = [10, 10, 10, 10, 2, 2, 2]     # toda la caída en el bloque 3 -> 4
RAMP = [10, 10, 8, 6, 4, 2, 2]       # caída de 2 en cada uno de los bloques 1->2 ... 4->5


def test_step_is_abrupt_and_ramp_is_gradual():
    step = collapse_profile(STEP)
    assert (step.peak_layer, step.onset_layer, step.kind) == (0, 4, "abrupt")
    assert step.max_drop_layer == 4
    assert step.concentration == pytest.approx(1.0)
    assert step.recovery == pytest.approx(0.2)        # el colapso persiste: 2 / 10

    ramp = collapse_profile(RAMP)
    assert (ramp.peak_layer, ramp.onset_layer, ramp.kind) == (0, 2, "gradual")
    assert ramp.max_drop_layer == 2      # cuatro caídas iguales: la menos profunda
    assert ramp.concentration == pytest.approx(0.25)


def test_max_drop_layer_can_differ_from_onset():
    # Rango sin centrar de Pythia-70M (redondeado): empieza a bajar en la capa 3, pero el
    # desplome (y lo que hace la caída "abrupta") está en la 6, tras la LayerNorm final.
    profile = collapse_profile([70.8, 76.6, 79.4, 62.6, 60.4, 70.8, 16.8])
    assert (profile.peak_layer, profile.onset_layer, profile.max_drop_layer) == (2, 3, 6)
    assert profile.concentration == pytest.approx((70.8 - 16.8) / (79.4 - 16.8))
    assert profile.kind == "abrupt"


def test_valley_that_recovers_is_detected():
    # Rango centrado de Pythia-70M (redondeado): cae de golpe en la capa 3 y se recupera hasta
    # superar el pico al final. Con el máximo global (capa 6) no se vería ninguna caída.
    profile = collapse_profile([70.4, 83.5, 86.6, 66.6, 65.6, 79.5, 88.4])
    assert (profile.peak_layer, profile.onset_layer, profile.max_drop_layer) == (2, 3, 3)
    assert profile.concentration == pytest.approx(20.0 / 21.0)   # suelo en la capa 4
    assert profile.recovery == pytest.approx(88.4 / 86.6)
    assert profile.kind == "abrupt"


def test_only_the_first_episode_is_described():
    # Cae un 20 %, supera el pico (fin del episodio) y después se desploma: se describe el
    # primer episodio, y la recuperación indica que al final la curva está colapsada.
    profile = collapse_profile([10.0, 8.0, 12.0, 1.0])
    assert (profile.peak_layer, profile.onset_layer, profile.max_drop_layer) == (0, 1, 1)
    assert profile.concentration == pytest.approx(1.0)
    assert profile.recovery == pytest.approx(0.1)


@pytest.mark.parametrize("k", [1, 2, 3, 4, 6, 10])
def test_linear_ramp_of_k_layers_has_concentration_one_over_k(k):
    y = np.concatenate([[10.0, 10.0], 10.0 - 8.0 * np.arange(1, k + 1) / k])
    profile = collapse_profile(y)
    assert profile.concentration == pytest.approx(1 / k)
    # Con el umbral 0.5, una caída repartida en 1 o 2 bloques es abrupta; en 3 o más, gradual.
    assert profile.kind == ("abrupt" if k <= 2 else "gradual")


def test_threshold_is_inclusive():
    # La mitad exacta de la caída en un bloque: c = 2 / 4 = 0.5 >= 0.5.
    profile = collapse_profile([4.0, 2.0, 0.0])
    assert profile.concentration == 0.5
    assert profile.kind == "abrupt"


def test_exponential_decay_is_gradual_only_in_log_scale():
    # Gradientes que se dividen por 2 en cada bloque, capas 1..6 (k = 5 bloques).
    layers = np.arange(1, 7)
    g = 2.0 ** -(layers - 1)
    log_profile = collapse_profile(g, layers, drop=0.5, log=True)
    assert log_profile.concentration == pytest.approx(1 / 5)
    assert log_profile.kind == "gradual"

    # En escala lineal el primer bloque se lleva (1 - q) / (1 - q^k) de la caída.
    linear = collapse_profile(g, layers, drop=0.5, log=False)
    assert linear.concentration == pytest.approx(0.5 / (1 - 0.5**5))
    assert linear.kind == "abrupt"

    # El umbral de inicio es multiplicativo: no depende de la escala.
    assert log_profile.onset_layer == linear.onset_layer == 2


def test_initial_rise_is_not_a_collapse():
    # Los valores bajos antes del pico (subida inicial) no caen respecto al máximo acumulado.
    y = [2.0, 5.0, 10.0, 10.0, 9.5, 7.0, 3.0]
    assert collapse_onset(y) == 5
    assert collapse_profile(y).peak_layer == 2


@pytest.mark.parametrize("y", [[5.0] * 6, [1.0, 2.0, 3.0, 4.0], [3.0]])
def test_flat_or_rising_curves_have_no_collapse(y):
    profile = collapse_profile(y)
    assert profile.onset_layer is None and profile.max_drop_layer is None
    assert profile.concentration == 0.0
    assert profile.recovery >= 1.0
    assert profile.kind == "none"


def test_small_drop_below_threshold_is_not_a_collapse():
    # Cae un 5% de golpe: concentración 1, pero no llega al umbral del 10%.
    profile = collapse_profile([10.0, 9.5, 9.5, 9.5])
    assert profile.concentration == pytest.approx(1.0)
    assert (profile.onset_layer, profile.kind) == (None, "none")
    assert collapse_onset([10.0, 9.5, 9.5, 9.5], drop=0.05) == 1


def test_concentration_invariances():
    y = np.random.default_rng(0).uniform(1.0, 10.0, size=12)
    # El umbral de inicio es relativo: reescalar no cambia el episodio ni la concentración.
    assert drop_concentration(3.0 * y) == pytest.approx(drop_concentration(y))
    assert drop_concentration(3.0 * y, log=True) == pytest.approx(drop_concentration(y, log=True))
    # En una curva decreciente el episodio es siempre [0, L], así que también da igual sumar
    # una constante (en general no: el desplazamiento puede mover el inicio).
    decreasing = np.sort(y)[::-1]
    assert drop_concentration(3.0 * decreasing + 7.0) == pytest.approx(drop_concentration(decreasing))


def test_noisy_ramp_is_still_gradual():
    rng = np.random.default_rng(0)
    clean = np.array([10, 10, 10, 9, 8, 7, 6, 5, 4, 3, 2], dtype=float)
    noisy = clean + rng.normal(0.0, 0.02, size=clean.size)
    profile = collapse_profile(noisy, drop=0.05)
    assert profile.onset_layer == collapse_profile(clean, drop=0.05).onset_layer == 3
    assert profile.kind == "gradual"
    assert profile.concentration == pytest.approx(1 / 8, abs=0.02)


def test_layer_labels_are_preserved():
    # Los gradientes empiezan en la capa 1 (no hay embeddings).
    layers = np.arange(1, 8)
    profile = collapse_profile(STEP, layers)
    assert (profile.peak_layer, profile.onset_layer, profile.max_drop_layer) == (1, 5, 5)
    assert compression_layer([0.5, 0.2, 0.4], [3, 4, 5]) == 4
    assert best_probe_layer([0.5, 0.9, 0.7], [2, 3, 4]) == 3


def test_compression_layer_skips_embeddings_and_prefers_shallow_ties():
    entropy = [0.1, 0.5, 0.3, 0.3, 0.6]
    assert compression_layer(entropy) == 2
    assert compression_layer(entropy, skip_embeddings=False) == 0


def test_best_probe_layer_prefers_shallow_ties():
    assert best_probe_layer([0.5, 0.8, 0.8, 0.6]) == 1


@pytest.mark.parametrize("call", [
    lambda: collapse_profile([1.0, np.nan, 0.5]),
    lambda: collapse_profile([1.0, 0.5], [0, 2]),
    lambda: collapse_profile([1.0, 0.5], [1, 0]),
    lambda: collapse_profile([1.0, 0.5], [0, 1, 2]),
    lambda: collapse_profile([1.0, 0.5], [0.0, 0.5]),
    lambda: collapse_profile([]),
    lambda: collapse_profile([1.0, 0.5], drop=0.0),
    lambda: collapse_profile([1.0, 0.5], drop=1.0),
    lambda: collapse_profile([1.0, 0.5], abrupt_threshold=0.0),
    lambda: collapse_profile([0.0, -1.0]),
    lambda: drop_concentration([1.0, 0.0], log=True),
    lambda: compression_layer([0.3], [0]),
])
def test_invalid_inputs_raise(call):
    with pytest.raises(ValueError):
        call()
