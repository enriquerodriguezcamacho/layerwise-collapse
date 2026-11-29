"""Métricas de invarianza (InfoNCE, LiDAR, DiME) sobre casos con solución analítica."""

from __future__ import annotations

import math

import pytest
import torch

from layercollapse.metrics import center_views, dime, infonce, lidar


def _identical_orthogonal_views(P: int = 6, K: int = 2, D: int = 16) -> torch.Tensor:
    """K vistas idénticas de P prompts ortonormales: (P, K, D)."""
    return torch.eye(P, D, dtype=torch.float64)[:, None, :].expand(P, K, D).clone()


@pytest.mark.parametrize("tau", [0.1, 0.5, 1.0])
def test_infonce_identical_orthogonal_views_closed_form(tau):
    P = 6
    V = _identical_orthogonal_views(P, K=3)
    expected = math.log(1 + (P - 1) * math.exp(-1 / tau))
    assert infonce(V, temperature=tau) == pytest.approx(expected, abs=1e-10)


def test_infonce_collapsed_is_log_p():
    P = 5
    V = torch.ones(P, 2, 8, dtype=torch.float64)
    assert infonce(V, temperature=0.1) == pytest.approx(math.log(P), abs=1e-10)


def test_infonce_minimal_for_identical_separated_views():
    torch.manual_seed(0)
    P, D, tau = 8, 32, 0.1
    base = _identical_orthogonal_views(P, K=2, D=D)
    best = infonce(base, temperature=tau)
    # Para vectores unitarios, pos = 1 es el máximo y neg = 0 está cerca del óptimo; perturbar
    # las vistas (rompe la invarianza) o mezclar prompts (rompe la separación) empeora la pérdida.
    noisy = base + 0.3 * torch.randn_like(base)
    mixed = base + 0.5 * base.mean(dim=0, keepdim=True)
    assert best < infonce(noisy, temperature=tau)
    assert best < infonce(mixed, temperature=tau)
    assert best < 1e-2


def test_lidar_collapsed_is_rank_one():
    V = torch.full((6, 3, 16), 0.1, dtype=torch.float64)
    assert lidar(V) == pytest.approx(1.0)


def test_lidar_single_discriminant_direction_is_rank_one():
    torch.manual_seed(0)
    P, K, D = 6, 4, 8
    direction = torch.randn(D, dtype=torch.float64)
    means = torch.arange(P, dtype=torch.float64)[:, None] * direction    # medias en una recta
    V = means[:, None, :] + 0.1 * torch.randn(P, K, D, dtype=torch.float64)
    V = V - V.mean(dim=1, keepdim=True) + means[:, None, :]              # medias exactas
    assert lidar(V) == pytest.approx(1.0, abs=1e-6)


def test_lidar_orthogonal_classes_isotropic_within():
    # Vistas mu_i ± s e_j para todo j (K = 2D): Sigma_w = 2 s^2/K I es isotrópica exacta,
    # así que LiDAR = rango efectivo de Sigma_b. Con P medias ortogonales de igual norma,
    # Sigma_b centrada tiene P-1 autovalores iguales y uno nulo -> LiDAR = P-1.
    P, D, s = 5, 5, 0.2
    mu = 3.0 * torch.eye(P, D, dtype=torch.float64)
    E = torch.eye(D, dtype=torch.float64)
    offsets = torch.cat([s * E, -s * E])                                 # (2D, D), media 0
    V = mu[:, None, :] + offsets[None]
    assert lidar(V, delta=1e-12) == pytest.approx(P - 1, abs=1e-6)


def test_lidar_invariant_to_invertible_linear_map():
    torch.manual_seed(0)
    P, K, D = 10, 6, 4
    V = torch.randn(P, 1, D, dtype=torch.float64) + 0.5 * torch.randn(P, K, D, dtype=torch.float64)
    A = torch.randn(D, D, dtype=torch.float64) + 3 * torch.eye(D, dtype=torch.float64)
    assert lidar(V @ A, delta=1e-12) == pytest.approx(lidar(V, delta=1e-12), rel=1e-6)


def test_lidar_anisotropic_within_uses_pk_divisor():
    # 4 clases con medias (±1, 0), (0, ±1) y K = 2 vistas mu_i ± d_i, con d_i = (1, 0) en las
    # dos primeras clases y d_i = 0 en las otras dos. Sigma_b = (2/3) I. La suma de
    # dispersiones internas es diag(4, 0); con divisor P K = 8 (ec. 2 de Thilak et al.):
    # Sigma_w = diag(1/2, 0) + delta I. Con delta = 1/2: Sigma_w = diag(1, 1/2), autovalores
    # de Sigma_lidar proporcionales a (1, 2) -> p = (1/3, 2/3).
    # (Con el divisor P(K-1) = 4 saldría Sigma_w = diag(3/2, 1/2) -> p = (1/4, 3/4).)
    mu = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=torch.float64)
    d = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=torch.float64)
    V = torch.stack([mu + d, mu - d], dim=1)                            # (4, 2, 2)
    p = torch.tensor([1 / 3, 2 / 3], dtype=torch.float64)
    expected = math.exp(-(p * p.log()).sum().item())
    wrong = math.exp(-(0.25 * math.log(0.25) + 0.75 * math.log(0.75)))
    assert lidar(V, delta=0.5) == pytest.approx(expected, abs=1e-10)
    assert abs(expected - wrong) > 1e-2


@pytest.mark.parametrize("scale", [1.0, 1e-8, 1e8])
def test_lidar_is_scale_invariant_for_small_signals(scale):
    # 4 prompts ortonormales, 2 vistas idénticas: Sigma_w = delta I y Sigma_b centrada tiene
    # 3 autovalores iguales -> LiDAR = 3, también si las vistas se reescalan (p. ej. 1e-8).
    V = _identical_orthogonal_views(4, K=2, D=8)
    assert lidar(scale * V) == pytest.approx(3.0, abs=1e-6)


def test_lidar_collapsed_with_rounding_noise_is_one():
    # Medias de clase iguales salvo redondeo en float64: sigue siendo dispersión nula.
    V = torch.full((7, 3, 5), 0.1, dtype=torch.float64) * 1e-9
    assert lidar(V) == pytest.approx(1.0)
    assert lidar(torch.zeros(4, 2, 3)) == pytest.approx(1.0)


def test_dime_collapsed_is_zero():
    V = torch.ones(6, 2, 8, dtype=torch.float64)
    assert dime(V) == pytest.approx(0.0, abs=1e-10)


def test_dime_zero_vectors_are_finite_zero():
    # Colapso total a 0: con la convención k(x, x) = 1, K^a = K^b = I y DiME = 0.
    assert dime(torch.zeros(4, 2, 3)) == pytest.approx(0.0, abs=1e-10)
    # Filas no nulas disjuntas entre vistas: K^a ⊙ K^b = I, finito.
    V = torch.zeros(4, 2, 3, dtype=torch.float64)
    V[:2, 0] = torch.tensor([1.0, 0.0, 0.0])
    V[2:, 1] = torch.tensor([0.0, 1.0, 0.0])
    assert math.isfinite(dime(V))


def test_dime_orthogonal_prompts_is_zero():
    # K^a = K^b = I: la permutación no cambia nada y la diferencia es 0.
    assert dime(_identical_orthogonal_views(6, K=2)) == pytest.approx(0.0, abs=1e-10)


def test_dime_paired_views_beat_independent_views():
    torch.manual_seed(0)
    P, D = 32, 8
    Z = torch.randn(P, 1, D, dtype=torch.float64)
    identical = Z.expand(P, 2, D)
    independent = torch.randn(P, 2, D, dtype=torch.float64)
    shared = dime(identical, num_permutations=20)
    unrelated = dime(independent, num_permutations=20)
    assert shared > 0.1
    assert abs(unrelated) < 0.25 * shared
    for alpha in (1.0, 2.0):
        assert dime(identical, alpha=alpha) > dime(identical + 0.5 * torch.randn(P, 2, D,
                                                   dtype=torch.float64), alpha=alpha)


def test_dime_is_deterministic_given_seed():
    torch.manual_seed(0)
    V = torch.randn(10, 3, 4, dtype=torch.float64)
    assert dime(V, seed=1) == dime(V, seed=1)


@pytest.mark.parametrize("fn", [infonce, lidar, dime])
def test_invariance_metrics_reject_bad_shapes(fn):
    with pytest.raises(ValueError):
        fn(torch.randn(4, 8))
    with pytest.raises(ValueError):
        fn(torch.randn(4, 1, 8))


def test_center_views_removes_common_component_and_normalizes():
    torch.manual_seed(0)
    V = torch.randn(5, 2, 4, dtype=torch.float64)
    c = torch.randn(1, 2, 4, dtype=torch.float64) * 100.0                     # vector común por vista
    out = center_views(V + c)
    torch.testing.assert_close(out, center_views(V))
    assert out.dtype == torch.float64
    torch.testing.assert_close(out.norm(dim=-1), torch.ones(5, 2, dtype=torch.float64))
    # Antes de normalizar, las filas de cada vista suman cero: la dirección media es nula.
    ref = (V - V.mean(dim=0, keepdim=True)).double()
    torch.testing.assert_close(out * ref.norm(dim=-1, keepdim=True), ref)
