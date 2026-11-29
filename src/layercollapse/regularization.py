"""Regularizador de entropía por capa en el cuello de botella de compresión (fase 3).

Mitigación de la sobre-compresión (``docs/plan.md``): se penaliza la caída de la entropía
matricial de prompt en las capas cuello de botella ``L_b``,

    loss = loss_LM - lambda * sum_{l in L_b} S_alpha(Z_l),

con S_alpha la entropía de Rényi de la Gram normalizada (Skean et al., 2025, *Layer by
layer*, sec. 3; misma definición que ``metrics.matrix_entropy``) promediada sobre los
prompts del lote. Aquí se calcula como tensor diferenciable (``metrics.matrix_entropy``
devuelve un ``float`` y no propaga gradientes).

La idea es actuar sobre las capas intermedias y no sobre la final, pero nada lo impone:
una lista explícita en ``layers`` puede incluir la capa L, y con ``layers: auto`` la capa
de máxima compresión detectada en el paso 0 también puede ser la final. Si el experimento
exige dejarla libre, conviene fijar ``layers`` a mano.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

SUPPORTED_ALPHAS = (1.0, 2.0)


def differentiable_matrix_entropy(
    Z: torch.Tensor, alpha: float = 2.0, normalize: bool = True, eps: float = 1e-12,
) -> torch.Tensor:
    """Entropía matricial de Rényi diferenciable de ``Z`` (N, D), en float64.

    Con K = Z Z^T / tr(Z Z^T) y lambda_i sus autovalores (suman 1):

        S_2(K) = -log tr(K^2) = -log sum_i lambda_i^2             (alpha = 2)
        S_1(K) = -sum_i lambda_i log lambda_i                     (alpha = 1)

    Para alpha = 2 se usa la forma cerrada, sin autovalores: tr(K^2) = ||Z^T Z||_F^2 /
    tr(Z^T Z)^2 (la traza de (Z Z^T)^2 coincide con la de (Z^T Z)^2 y se usa la Gram más
    pequeña). Es una función racional de Z, suave salvo en Z = 0, barata (un producto de
    matrices) y su gradiente no depende de la separación entre autovalores; por eso es la
    opción por defecto del regularizador.

    Para alpha = 1 hacen falta los autovalores (``torch.linalg.eigvalsh``). El backward de
    ``eigvalsh`` es dlambda_i = v_i^T dG v_i, es decir grad_G = V diag(dS/dlambda) V^T, sin
    los términos 1/(lambda_i - lambda_j) que aparecen al derivar autovectores (``eigh``):
    para una función simétrica de los autovalores como S_1, el resultado es correcto y finito
    aunque haya autovalores degenerados (p. ej. espectro plano). El otro punto singular es
    dS_1/dlambda_i = -(log lambda_i + 1), que diverge en lambda_i = 0 (Z de rango bajo); se
    evita acotando lambda_i >= ``eps`` dentro del logaritmo.

    K se forma como Zn Zn^T con Zn = Z / ||Z||_F (equivalente a dividir por la traza, pero
    sin acotar la traza ni ||Z^T Z||_F^2, lo que rompería la invariancia a escala para
    activaciones pequeñas). Para Z = 0 se define S = 0 con gradiente nulo.

    Con ``normalize=True`` se divide por log(min(N, D)) para que el valor esté en [0, 1],
    igual que ``metrics.matrix_entropy`` (y así lambda no depende de la longitud de secuencia).
    """
    if Z.ndim != 2:
        raise ValueError("differentiable_matrix_entropy espera Z de forma (N, D)")
    if not any(math.isclose(alpha, a) for a in SUPPORTED_ALPHAS):
        raise ValueError(f"alpha debe ser uno de {SUPPORTED_ALPHAS}: {alpha}")
    Z = Z.double()
    if Z.numel() == 0:
        return Z.sum()
    # El máximo mantiene la norma en un rango representable. Su derivada se cancela
    # en Z / ||Z||_F, así que se puede tratar como constante.
    scale = Z.detach().abs().amax()
    nonzero = scale != 0
    Z = Z / torch.where(nonzero, scale, torch.ones_like(scale))
    norm = torch.linalg.matrix_norm(Z)
    Zn = Z / torch.where(nonzero, norm, torch.ones_like(norm))
    K = Zn @ Zn.T if Z.shape[0] <= Z.shape[1] else Zn.T @ Zn
    if math.isclose(alpha, 2.0):
        purity = (K * K).sum()             # tr(K^2) in [1/r, 1] si Z != 0
        H = -torch.log(torch.where(nonzero, purity, torch.ones_like(purity)))
    else:
        lam = torch.linalg.eigvalsh(K).clamp_min(0.0)
        H = -(lam * torch.log(lam.clamp_min(eps))).sum()
    if normalize:
        r = min(Z.shape)
        H = H / math.log(r) if r > 1 else H * 0
    return H


def layer_entropy(
    hidden: torch.Tensor, alpha: float = 2.0, attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Entropía media sobre prompts de una capa: (1/B) sum_b S_alpha(Z_b).

    ``hidden`` tiene forma (B, S, D). Con ``attention_mask`` (B, S) se descartan las
    posiciones de padding antes de formar Z_b (N_b, D). Los prompts vacíos se
    excluyen de la media. Un lote sin tokens aporta cero con gradiente nulo.
    """
    if attention_mask is None:
        values = [differentiable_matrix_entropy(h, alpha) for h in hidden]
    else:
        if attention_mask.shape != hidden.shape[:2]:
            raise ValueError("attention_mask debe tener la forma (B, S) de hidden")
        prompts = [h[m] for h, m in zip(hidden, attention_mask.bool())]
        values = [differentiable_matrix_entropy(h, alpha) for h in prompts if len(h)]
        if not values:
            return hidden[attention_mask.bool()].double().sum()
    return torch.stack(values).mean()


def bottleneck_entropy(
    hidden_states: Sequence[torch.Tensor], layers: Sequence[int], alpha: float = 2.0,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """sum_{l in L_b} S_alpha(Z_l), con ``hidden_states`` de L+1 elementos (índice 0 =
    embeddings) y ``layers`` índices desde 1."""
    if not layers or max(layers) >= len(hidden_states) or min(layers) < 1:
        raise ValueError("entropy_regularization.layers contiene índices fuera del modelo")
    return torch.stack([
        layer_entropy(hidden_states[layer], alpha, attention_mask) for layer in layers
    ]).sum()


@dataclass(frozen=True)
class EntropyRegConfig:
    """Sección ``training.entropy_regularization`` de la config.

    ``layers`` es una lista de índices desde 1 (sin embeddings) o ``"auto"``: en ese caso se
    usa la capa de máxima compresión (``diagnosis.compression_layer``) de la entropía de
    prompt medida en la evaluación del paso 0, como hace ``scripts/diagnose.py``.
    """

    weight: float                      # lambda
    layers: tuple[int, ...] | str = "auto"
    alpha: float = 2.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError("entropy_regularization.lambda debe ser finita y >= 0")
        if not any(math.isclose(self.alpha, a) for a in SUPPORTED_ALPHAS):
            raise ValueError(f"entropy_regularization.alpha debe ser uno de {SUPPORTED_ALPHAS}")
        if self.layers == "auto":
            return
        if isinstance(self.layers, str):
            raise ValueError("entropy_regularization.layers debe ser 'auto' o una lista")
        layers = tuple(self.layers)
        if not layers or any(type(layer) is not int or layer < 1 for layer in layers):
            raise ValueError("entropy_regularization.layers debe contener índices positivos")
        if len(set(layers)) != len(layers):
            raise ValueError("entropy_regularization.layers no admite capas repetidas")
        object.__setattr__(self, "layers", layers)

    @classmethod
    def from_dict(cls, d: dict) -> EntropyRegConfig:
        """Admite la clave ``lambda`` (palabra reservada en Python) como alias de ``weight``."""
        d = dict(d)
        if "lambda" in d:
            d["weight"] = d.pop("lambda")
        return cls(**d)
