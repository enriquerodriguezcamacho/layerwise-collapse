import math

import torch

from layercollapse.metrics import (
    curvature,
    dataset_effective_rank,
    dataset_entropy,
    effective_rank,
    matrix_entropy,
)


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


def _prompt_means(prompts):
    """Media sobre tokens de cada prompt: (P, D)."""
    return torch.stack([Z.mean(dim=0) for Z in prompts])


def test_identical_prompt_means_have_zero_dataset_entropy():
    torch.manual_seed(0)
    mu = torch.randn(1, 16, dtype=torch.float64)
    # Cada prompt tiene tokens distintos pero la misma media mu (ruido de media cero).
    prompts = []
    for n in (5, 7, 9, 4):
        noise = torch.randn(n, 16, dtype=torch.float64)
        prompts.append(mu + noise - noise.mean(dim=0, keepdim=True))
    reps = _prompt_means(prompts)
    assert dataset_entropy(reps) < 1e-6
    assert dataset_entropy(reps, alpha=2.0) < 1e-6
    assert abs(dataset_effective_rank(reps) - 1.0) < 1e-6


def test_orthogonal_prompt_means_have_unit_dataset_entropy():
    torch.manual_seed(0)
    P, D = 6, 16
    basis = 3.0 * torch.eye(P, D, dtype=torch.float64)   # medias ortogonales de igual norma
    prompts = []
    for p in range(P):
        noise = torch.randn(8, D, dtype=torch.float64)
        prompts.append(basis[p] + noise - noise.mean(dim=0, keepdim=True))
    reps = _prompt_means(prompts)
    assert abs(dataset_entropy(reps) - 1.0) < 1e-6
    assert abs(dataset_entropy(reps, alpha=2.0) - 1.0) < 1e-6
    assert abs(dataset_effective_rank(reps) - P) < 1e-6


def test_dataset_entropy_two_unequal_orthogonal_means():
    # Medias ortogonales con normas^2 en proporción 3:1 -> lambda = (3/4, 1/4).
    reps = torch.tensor([[math.sqrt(3.0), 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
    expected = -(0.75 * math.log(0.75) + 0.25 * math.log(0.25)) / math.log(2)
    assert abs(dataset_entropy(reps) - expected) < 1e-9


def test_centered_effective_rank_ignores_a_common_offset():
    # Desviaciones: columnas 2-4 de una Hadamard 4x4 (ortogonales, media 0, norma 2) y una
    # componente común c = 1000 en otra dimensión, como el bias de una LayerNorm.
    H = torch.tensor([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]],
                     dtype=torch.float64)
    Z = torch.cat([H[:, 1:], 1000.0 * torch.ones(4, 1, dtype=torch.float64)], dim=1)
    assert abs(effective_rank(Z, center=True) - 3.0) < 1e-9
    # Sin centrar, sigma = (2000, 2, 2, 2): la componente común domina el espectro.
    p = torch.tensor([2000.0, 2.0, 2.0, 2.0], dtype=torch.float64) / 2006.0
    assert abs(effective_rank(Z) - math.exp(-(p * p.log()).sum().item())) < 1e-9
    assert effective_rank(Z) < 1.05
