"""Probing lineal por capa: regresión logística multinomial sobre representaciones medias.

Para cada capa ``l`` se entrena un clasificador lineal sobre ``R_l`` de forma ``(P, D)``
(media de los tokens reales de cada uno de los ``P`` prompts) y se mide su accuracy en un
conjunto de test fijo. Es la evaluación downstream por capa de Skean et al. (2025),
*Layer by layer*, §4 (capas intermedias frente a finales), y de Alain & Bengio (2016),
*Understanding intermediate layers using linear classifier probes*.

Se implementa en PyTorch (L-BFGS a lote completo, ``float64``) para no añadir scikit-learn.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

DEFAULT_L2_GRID: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


@dataclass(frozen=True)
class Split:
    """Índices de un split fijo train / validación / test."""

    train: torch.Tensor
    val: torch.Tensor
    test: torch.Tensor


@dataclass(frozen=True)
class LinearProbe:
    """Clasificador lineal ya entrenado, con la estandarización del train incluida."""

    mean: torch.Tensor   # (D,)
    std: torch.Tensor    # (D,)
    weight: torch.Tensor  # (D, C)
    bias: torch.Tensor   # (C,)

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        """Clase de máxima puntuación, ``argmax_c ((X - mu) / sigma) W + b``."""
        X = (X.to(torch.float64) - self.mean) / self.std
        return (X @ self.weight + self.bias).argmax(dim=1)


def split_indices(
    n: int, test_fraction: float = 0.2, val_fraction: float = 0.2, seed: int = 0,
) -> Split:
    """Permutación determinista de ``range(n)`` partida en train / val / test.

    ``val_fraction`` es la fracción del total (no del train) reservada para elegir la
    regularización. Cada parte tiene al menos un elemento.
    """
    n_test = max(1, round(n * test_fraction))
    n_val = max(1, round(n * val_fraction))
    if n - n_test - n_val < 1:
        raise ValueError(f"demasiados pocos ejemplos ({n}) para train/val/test")
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    return Split(train=perm[n_test + n_val:], val=perm[n_test:n_test + n_val], test=perm[:n_test])


def fit_logistic_regression(
    X: torch.Tensor, y: torch.Tensor, num_classes: int, l2: float = 1e-2, max_iter: int = 200,
) -> LinearProbe:
    """Regresión logística multinomial con penalización L2 sobre los pesos (no el sesgo).

    Con ``X`` estandarizado con la media y desviación del propio train, minimiza

        J(W, b) = (1/P) sum_i -log softmax(x_i W + b)_{y_i} + l2 * ||W||_F^2

    que es estrictamente convexa para ``l2 > 0``; se resuelve con L-BFGS en ``float64``.
    """
    X = X.to(torch.float64)
    y = y.to(torch.long)
    mean = X.mean(dim=0)
    std = X.std(dim=0, unbiased=False).clamp_min(1e-8)
    Xs = (X - mean) / std
    W = torch.zeros(X.shape[1], num_classes, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(num_classes, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=max_iter, tolerance_grad=1e-9,
                            tolerance_change=1e-12, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Xs @ W + b, y) + l2 * W.pow(2).sum()
        loss.backward()
        return loss

    with torch.enable_grad():
        opt.step(closure)
    return LinearProbe(mean=mean, std=std, weight=W.detach(), bias=b.detach())


def accuracy(probe: LinearProbe, X: torch.Tensor, y: torch.Tensor) -> float:
    """Fracción de aciertos ``(1/P) sum_i [hat y_i = y_i]``."""
    return (probe.predict(X) == y.to(torch.long)).double().mean().item()


def probe_layer(
    X: torch.Tensor,
    y: torch.Tensor,
    split: Split,
    num_classes: int | None = None,
    l2_grid: Sequence[float] = DEFAULT_L2_GRID,
    max_iter: int = 200,
) -> dict[str, float]:
    """Elige ``l2`` por accuracy de validación, reentrena en train+val y evalúa en test.

    En caso de empate en validación se queda la regularización más fuerte (más simple).
    Devuelve ``{"accuracy", "val_accuracy", "l2"}``.
    """
    y = y.to(torch.long)
    if num_classes is None:
        num_classes = int(y.max()) + 1
    best_l2, best_val = None, -1.0
    for l2 in sorted(l2_grid, reverse=True):
        probe = fit_logistic_regression(X[split.train], y[split.train], num_classes, l2, max_iter)
        val = accuracy(probe, X[split.val], y[split.val])
        if val > best_val:
            best_l2, best_val = l2, val
    fit_idx = torch.cat([split.train, split.val])
    probe = fit_logistic_regression(X[fit_idx], y[fit_idx], num_classes, best_l2, max_iter)
    return {"accuracy": accuracy(probe, X[split.test], y[split.test]),
            "val_accuracy": best_val, "l2": best_l2}


def probe_per_layer(
    reps: torch.Tensor,
    labels: torch.Tensor,
    test_fraction: float = 0.2,
    val_fraction: float = 0.2,
    seed: int = 0,
    l2_grid: Sequence[float] = DEFAULT_L2_GRID,
    max_iter: int = 200,
) -> list[dict[str, float]]:
    """Probe lineal en cada capa de ``reps`` con forma ``(L+1, P, D)``.

    Todas las capas usan el mismo split fijo, de modo que las accuracies son comparables.
    Devuelve una fila por capa con ``layer``, ``depth = layer / L``, ``accuracy``,
    ``val_accuracy`` y la ``l2`` elegida.
    """
    if reps.dim() != 3 or reps.shape[1] != labels.shape[0]:
        raise ValueError(f"reps (L+1, P, D) y labels (P,) incompatibles: "
                         f"{tuple(reps.shape)} y {tuple(labels.shape)}")
    split = split_indices(reps.shape[1], test_fraction, val_fraction, seed)
    num_classes = int(labels.max()) + 1
    num_layers = max(reps.shape[0] - 1, 1)
    return [
        {"layer": layer, "depth": layer / num_layers,
         **probe_layer(R, labels, split, num_classes, l2_grid, max_iter)}
        for layer, R in enumerate(reps)
    ]
