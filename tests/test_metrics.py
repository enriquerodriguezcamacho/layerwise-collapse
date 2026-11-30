from __future__ import annotations

import math

import pytest
import torch

from layercollapse.metrics import (
    curvature,
    dataset_effective_rank,
    dataset_entropy,
    effective_rank,
    matrix_entropy,
    prompt_entropy,
)


def spectral_entropy(Z: torch.Tensor, alpha: float = 1.0) -> float:
    """Calcula la fórmula espectral local tras centrar y normalizar las filas."""
    Z = Z.double()
    Z = Z - Z.mean(dim=0)
    Z = Z / torch.norm(Z, p=2, dim=1, keepdim=True)
    N, D = Z.shape
    cov = Z.T @ Z if N > D else Z @ Z.T
    lam = torch.linalg.eigvalsh(cov / torch.trace(cov)).clamp_min(0)
    lam = lam[lam > 0]
    if alpha == 1.0:
        H = -(lam * lam.log()).sum().item()
    else:
        H = math.log((lam**alpha).sum().item()) / (1 - alpha)
    return H / min(math.log(N), math.log(D))


def test_rank_one_has_zero_entropy_and_unit_rank():
    u = torch.randn(32, 1, dtype=torch.float64)
    Z = u @ torch.randn(1, 64, dtype=torch.float64)          # todos los tokens en la misma dirección
    assert matrix_entropy(Z) < 1e-6
    assert abs(effective_rank(Z) - 1.0) < 1e-6


def test_orthogonal_tokens_have_max_entropy():
    Z = torch.eye(16, 64)               # espectro plano
    assert abs(matrix_entropy(Z) - 1.0) < 1e-6
    assert abs(effective_rank(Z) - 16.0) < 1e-6


def test_renyi_alpha2_flat_spectrum():
    Z = torch.eye(8, 32)
    assert abs(matrix_entropy(Z, alpha=2.0) - 1.0) < 1e-6


def test_straight_line_has_zero_curvature():
    t = torch.arange(10, dtype=torch.float64).unsqueeze(1)
    Z = t * torch.randn(1, 16, dtype=torch.float64)
    assert curvature(Z) < 1e-6


def test_zigzag_curvature():
    Z = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [2.0, 1.0]])
    assert abs(curvature(Z) - math.pi / 2) < 1e-6


@pytest.mark.parametrize("alpha", [1.0, 2.0])
@pytest.mark.parametrize("scale", [1e-8, 1e-3, 1.0, 1e6])
def test_matrix_entropy_is_scale_invariant(alpha, scale):
    # K = Z Z^T / tr(Z Z^T) no cambia al reescalar Z, aunque la traza sea < 1e-12.
    I3 = torch.eye(3, dtype=torch.float64)
    assert matrix_entropy(scale * I3, alpha=alpha) == pytest.approx(1.0, abs=1e-12)
    torch.manual_seed(0)
    Z = torch.randn(5, 8, dtype=torch.float64)
    assert matrix_entropy(scale * Z, alpha=alpha) == pytest.approx(
        matrix_entropy(Z, alpha=alpha), abs=1e-10)


def test_constant_trajectory_has_zero_curvature():
    # Colapso total: todos los desplazamientos son nulos -> ángulo indefinido -> 0, no pi/2.
    assert curvature(torch.zeros(3, 2)) == 0.0
    assert curvature(torch.ones(5, 4)) == 0.0


def test_repeated_token_counts_as_zero_angle():
    # v = [(1,0), (0,0), (0,1)]: los dos pares incluyen un desplazamiento nulo -> c = 0.
    Z = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    assert curvature(Z) == 0.0
    # v = [(1,0), (0,1), (0,0)]: pares (pi/2, 0) -> media pi/4.
    Z = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
    assert curvature(Z) == pytest.approx(math.pi / 4, abs=1e-12)


def _prompt_means(prompts):
    """Media sobre tokens de cada prompt: (P, D)."""
    return torch.stack([Z.mean(dim=0) for Z in prompts])


def test_identical_prompt_means_have_zero_dataset_entropy():
    torch.manual_seed(0)
    mu = torch.randint(-16, 17, (1, 16)).double()
    # Pares de desplazamientos enteros opuestos: todas las medias son exactamente mu.
    prompts = []
    for n in (4, 6, 8, 10):
        noise = torch.randint(-8, 9, (n // 2, 16)).double()
        prompts.append(mu + torch.cat((noise, -noise)))
    reps = _prompt_means(prompts)
    assert dataset_entropy(reps) < 1e-6
    assert dataset_entropy(reps, alpha=2.0) < 1e-6
    assert abs(dataset_effective_rank(reps) - 1.0) < 1e-6


def test_orthogonal_prompt_means_dataset_entropy():
    torch.manual_seed(0)
    P, D = 6, 16
    basis = 3.0 * torch.eye(P, D, dtype=torch.float64)   # medias ortogonales de igual norma
    prompts = []
    for p in range(P):
        noise = torch.randn(8, D, dtype=torch.float64)
        prompts.append(basis[p] + noise - noise.mean(dim=0, keepdim=True))
    reps = _prompt_means(prompts)
    # Sin preprocesado: espectro plano de P autovalores -> 1.
    assert abs(dataset_entropy(reps, preprocess=False) - 1.0) < 1e-6
    assert abs(dataset_entropy(reps, alpha=2.0, preprocess=False) - 1.0) < 1e-6
    # Centradas: Gram proporcional a I - J/P -> P-1 autovalores iguales y uno nulo.
    expected = math.log(P - 1) / math.log(P)
    assert abs(dataset_entropy(reps) - expected) < 1e-6
    assert abs(dataset_entropy(reps, alpha=2.0) - expected) < 1e-6
    assert abs(dataset_effective_rank(reps) - P) < 1e-6


def test_dataset_entropy_two_unequal_orthogonal_means():
    # Medias ortogonales con normas^2 en proporción 3:1 -> lambda = (3/4, 1/4).
    reps = torch.tensor([[math.sqrt(3.0), 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
    expected = -(0.75 * math.log(0.75) + 0.25 * math.log(0.25)) / math.log(2)
    assert abs(dataset_entropy(reps, preprocess=False) - expected) < 1e-9
    # Centradas, dos medias quedan opuestas (colineales): entropía 0.
    assert dataset_entropy(reps) < 1e-9


def test_dataset_entropy_ignores_common_mean_direction():
    # Una componente común enorme hace que la Gram sin centrar sea casi de rango 1.
    torch.manual_seed(0)
    reps = torch.randn(10, 32, dtype=torch.float64)
    shifted = reps + 1e3 * torch.randn(1, 32, dtype=torch.float64)
    assert dataset_entropy(shifted, preprocess=False) < 0.05
    assert dataset_entropy(shifted) == pytest.approx(dataset_entropy(reps), abs=1e-9)
    assert dataset_entropy(reps) == pytest.approx(spectral_entropy(reps), abs=1e-12)


def test_prompt_entropy_orthogonal_tokens_closed_form():
    # e_1..e_N centrados: Gram proporcional a I - J/N -> log(N-1)/log(N) para todo alpha.
    N = 8
    Z = torch.eye(N, 32)
    for alpha in (1.0, 2.0):
        assert prompt_entropy(Z, alpha=alpha) == pytest.approx(math.log(N - 1) / math.log(N), abs=1e-9)


@pytest.mark.parametrize("alpha", [1.0, 2.0])
def test_prompt_entropy_matches_spectral_formula_and_ignores_common_shift(alpha):
    # Tokens diversos + componente común grande (dirección media de los residuales).
    torch.manual_seed(0)
    base = torch.randn(20, 16, dtype=torch.float64)
    Z = base + 1e3 * torch.randn(1, 16, dtype=torch.float64)
    assert matrix_entropy(Z, alpha=alpha) < 0.05         # sin preprocesado: casi rango 1
    assert prompt_entropy(Z, alpha=alpha) == pytest.approx(prompt_entropy(base, alpha), abs=1e-9)
    assert prompt_entropy(Z, alpha=alpha) > 0.5
    assert prompt_entropy(Z, alpha=alpha) == pytest.approx(spectral_entropy(Z, alpha), abs=1e-12)
    # N > D y N < D usan Gram distintas pero el mismo espectro no nulo.
    Zt = torch.randn(10, 40, dtype=torch.float64)
    assert prompt_entropy(Zt, alpha=alpha) == pytest.approx(spectral_entropy(Zt, alpha), abs=1e-12)


def test_metrics_are_invariant_to_large_common_translation() -> None:
    Z = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], dtype=torch.float64)
    shifted = Z + 2e12
    for alpha in (1.0, 2.0):
        assert prompt_entropy(shifted, alpha=alpha) == pytest.approx(
            prompt_entropy(Z, alpha=alpha), rel=0, abs=1e-12
        )
    assert effective_rank(shifted, center=True) == pytest.approx(
        effective_rank(Z, center=True), rel=0, abs=1e-12
    )
    assert curvature(Z) == pytest.approx(math.pi / 2)
    assert curvature(shifted) == pytest.approx(curvature(Z), rel=0, abs=1e-12)


def test_effective_rank_centered_removes_common_direction():
    # Dos direcciones ortogonales con igual peso + desplazamiento común: centrar recupera erank 2.
    a = torch.tensor([[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0]], dtype=torch.float64)
    Z = a + torch.tensor([0, 0, 100.0], dtype=torch.float64)
    assert effective_rank(Z) < 1.2
    assert effective_rank(Z, center=True) == pytest.approx(2.0, abs=1e-9)


@pytest.mark.parametrize("alpha", [1.0, 2.0])
def test_zero_matrix_has_zero_entropy(alpha):
    # Antes, alpha = 2 daba log(0) / (1 - 2) = inf en vez de 0.
    Z = torch.zeros(5, 8)
    assert matrix_entropy(Z, alpha=alpha) == 0.0
    assert prompt_entropy(torch.ones(5, 8), alpha=alpha) == 0.0   # tokens idénticos


def test_center_and_normalize_rows_matches_reference_normalize():
    from layercollapse.metrics import center_and_normalize_rows

    torch.manual_seed(0)
    Z = torch.randn(7, 5, dtype=torch.float64)
    C = Z - Z.mean(dim=0)
    torch.testing.assert_close(center_and_normalize_rows(Z), C / C.norm(dim=1, keepdim=True))
    # Fila igual a la media salvo redondeo -> 0, no una dirección aleatoria.
    R = torch.randn(1, 5, dtype=torch.float64).repeat(4, 1)
    assert center_and_normalize_rows(R).abs().max() == 0.0


@pytest.mark.parametrize("alpha", [1.0, 2.0])
@pytest.mark.parametrize("scale", [1e-15, 1e-8, 1.0, 1e6])
def test_prompt_and_dataset_entropy_are_scale_invariant(alpha, scale):
    # Antes, el mínimo absoluto 1e-12 en la norma de fila dejaba filas de norma < 1 y
    # prompt_entropy(1e-15 * diag(1, 2, 3)) daba 0.5119 en vez de 0.5886.
    Z = torch.diag(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))
    expected = spectral_entropy(Z, alpha=alpha)
    assert prompt_entropy(scale * Z, alpha=alpha) == pytest.approx(expected, abs=1e-10)
    assert dataset_entropy(scale * Z, alpha=alpha) == pytest.approx(expected, abs=1e-10)
    torch.manual_seed(0)
    R = torch.randn(6, 4, dtype=torch.float64) + 3.0
    assert prompt_entropy(scale * R, alpha=alpha) == pytest.approx(
        spectral_entropy(R, alpha=alpha), abs=1e-10)


@pytest.mark.parametrize("scale", [1e-15, 1e-8, 1.0, 1e6])
def test_effective_rank_flat_spectrum_is_scale_invariant(scale):
    # Espectro plano: erank = número de valores singulares, a cualquier escala.
    I3 = torch.eye(3, dtype=torch.float64)
    assert effective_rank(scale * I3) == pytest.approx(3.0, abs=1e-9)
    # Centrado: +-e1, +-e2 desplazados por un vector común -> dos valores singulares iguales.
    a = torch.tensor([[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0]], dtype=torch.float64)
    Z = a + torch.tensor([0, 0, 100.0], dtype=torch.float64)
    assert effective_rank(scale * Z, center=True) == pytest.approx(2.0, abs=1e-9)


def test_null_spectrum_conventions():
    # Espectro nulo: erank 1 (como el colapso total); entropía 0, también con N = 0.
    assert effective_rank(torch.zeros(3, 4)) == 1.0
    assert effective_rank(torch.ones(4, 3), center=True) == 1.0
    assert dataset_entropy(torch.empty(0, 3)) == 0.0
