"""Métricas de calidad de representación por capa.

Convención: ``Z`` es la matriz de representaciones de un prompt en una capa,
de forma (N, D): N tokens, D dimensión oculta.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _normalized_gram_eigvals(Z: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Autovalores de K = Z Z^T / tr(Z Z^T), que suman 1.

    Los autovalores no nulos de Z Z^T coinciden con los de Z^T Z, así que se usa
    la matriz más pequeña de las dos.
    """
    Z = Z.double()
    G = Z @ Z.T if Z.shape[0] <= Z.shape[1] else Z.T @ Z
    lam = torch.linalg.eigvalsh(G).clamp_min(0.0)
    return lam / lam.sum().clamp_min(eps)


def matrix_entropy(Z: torch.Tensor, alpha: float = 1.0, normalize: bool = True) -> float:
    """Entropía matricial de Rényi de orden alpha sobre la Gram normalizada.

    S_alpha(K) = 1/(1-alpha) * log sum_i lambda_i^alpha   (alpha != 1)
    S_1(K)     = -sum_i lambda_i log lambda_i              (límite alpha -> 1)

    Con ``normalize=True`` se divide por log(rango máximo) para obtener un valor en [0, 1].
    Aplicada a los tokens de un prompt es la "prompt entropy" del paper; aplicada a las
    representaciones promedio de muchos prompts es la "dataset entropy".
    """
    lam = _normalized_gram_eigvals(Z)
    lam = lam[lam > 0]
    if abs(alpha - 1.0) < 1e-8:
        H = -(lam * lam.log()).sum()
    else:
        H = torch.log((lam**alpha).sum()) / (1.0 - alpha)
    if normalize:
        r = min(Z.shape)
        H = H / torch.log(torch.tensor(float(r), dtype=H.dtype)) if r > 1 else H * 0
    return H.item()


def effective_rank(Z: torch.Tensor, center: bool = False) -> float:
    """Rango efectivo (Roy & Vetterli, 2007): exp(entropía de Shannon de los
    valores singulares normalizados). Vale 1 si hay colapso total y min(N, D) si el
    espectro es plano.

        erank(Z) = exp(-sum_i p_i log p_i),   p_i = sigma_i(Z) / sum_j sigma_j(Z)

    Con ``center=True`` se aplica a Z - 1 z̄^T, con z̄ = (1/N) sum_t z_t: el rango de las
    desviaciones respecto a la media de los tokens. Corresponde al colapso de rango de Dong et
    al. (2021), *Attention is not all you need: pure attention loses rank doubly exponentially
    with depth*: el residuo res(X) = X - 1 x^T tiende a 0 cuando todos los tokens convergen al
    mismo vector, y en norma de Frobenius el x óptimo es z̄. Sin centrar, una componente común
    grande (p. ej. el bias de una LayerNorm) reduce el rango aunque los tokens sigan siendo
    diversos.
    """
    Z = Z.double()
    if center:
        Z = Z - Z.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(Z)
    p = s / s.sum().clamp_min(1e-12)
    p = p[p > 0]
    return torch.exp(-(p * p.log()).sum()).item()


def dataset_entropy(reps: torch.Tensor, alpha: float = 1.0, normalize: bool = True) -> float:
    """Entropía de dataset (Skean et al., 2025, *Layer by layer*, sec. 3: "dataset entropy").

    ``reps`` tiene forma (P, D): fila p = media sobre los tokens (sin padding) del prompt p,
    z̄_p = (1/N_p) sum_t z_{p,t}. Con R = [z̄_1; ...; z̄_P] se toma la Gram
    K = R R^T / tr(R R^T) y se aplica la entropía matricial de Rényi:

    S_alpha(K) = 1/(1-alpha) * log sum_i lambda_i(K)^alpha   (S_1 = -sum_i lambda_i log lambda_i)

    normalizada por log(min(P, D)). Vale 0 si todas las medias son colineales (el modelo
    no distingue prompts) y 1 si son ortogonales con la misma norma.
    """
    if reps.ndim != 2:
        raise ValueError("dataset_entropy espera reps de forma (P, D)")
    return matrix_entropy(reps, alpha=alpha, normalize=normalize)


def dataset_effective_rank(reps: torch.Tensor) -> float:
    """Rango efectivo (Roy & Vetterli, 2007) de las representaciones medias por prompt.

    erank(R) = exp(-sum_i p_i log p_i),  p_i = sigma_i(R) / sum_j sigma_j(R),  R de forma (P, D).
    Vale 1 si todas las medias son colineales y P si son ortogonales con la misma norma.
    """
    if reps.ndim != 2:
        raise ValueError("dataset_effective_rank espera reps de forma (P, D)")
    return effective_rank(reps)


def curvature(Z: torch.Tensor, eps: float = 1e-12) -> float:
    """Curvatura media de la trayectoria de tokens (en radianes).

    v_k = z_{k+1} - z_k ;  c_k = arccos( <v_k, v_{k+1}> / (||v_k|| ||v_{k+1}||) )
    Devuelve la media de c_k. Requiere N >= 3.
    """
    if Z.shape[0] < 3:
        raise ValueError("curvature necesita al menos 3 tokens")
    V = (Z[1:] - Z[:-1]).double()
    num = (V[:-1] * V[1:]).sum(dim=1)
    den = V[:-1].norm(dim=1) * V[1:].norm(dim=1)
    cos = (num / den.clamp_min(eps)).clamp(-1.0, 1.0)
    return torch.arccos(cos).mean().item()


# Tolerancia relativa (respecto a max |z|) para considerar nula la dispersión entre clases.
_NULL_REL_TOL = 1e-12


def _check_views(views: torch.Tensor, name: str, min_views: int = 2) -> torch.Tensor:
    """Valida ``views`` de forma (P, K, D) y lo pasa a float64."""
    if views.ndim != 3:
        raise ValueError(f"{name} espera views de forma (P, K, D)")
    if views.shape[0] < 2 or views.shape[1] < min_views:
        raise ValueError(f"{name} necesita al menos 2 prompts y {min_views} vistas por prompt")
    return views.double()


def center_views(views: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Preprocesado previo a las métricas de invarianza (Skean et al., 2025, *Layer by layer*,
    sec. 3.3.3; implementación de referencia ``experiments/utils/metrics/metric_calling.py``
    del repositorio OFSkean/information_flow).

    ``views`` tiene forma (P, K, D). Para cada vista a, se centran las medias de los P prompts
    sobre el lote y después se normaliza cada fila en L2:

        z~^a_i = z^a_i - (1/P) sum_j z^a_j,     z^a_i <- z~^a_i / ||z~^a_i||

    Así una componente común a todos los prompts de una vista (z^a_i + c_a) no altera el
    resultado. Devuelve un tensor float64 de la misma forma.
    """
    V = _check_views(views, "center_views")
    V = V - V.mean(dim=0, keepdim=True)
    return F.normalize(V, dim=-1, eps=eps)


def _renyi_entropy(lam: torch.Tensor, alpha: float) -> float:
    """Entropía de Rényi de orden alpha (log natural) de una distribución ``lam`` que suma 1."""
    lam = lam[lam > 0]
    if abs(alpha - 1.0) < 1e-8:
        return -(lam * lam.log()).sum().item()
    return (torch.log((lam**alpha).sum()) / (1.0 - alpha)).item()


def _kernel_entropy(K: torch.Tensor, alpha: float) -> float:
    """Entropía matricial de Rényi S_alpha(K / tr K) de una matriz de kernel (P, P) semidefinida.

    Convención: un kernel de traza nula (o sin autovalores positivos) no contiene información
    y su entropía es 0.
    """
    tr = K.trace()
    if tr <= 0:
        return 0.0
    lam = torch.linalg.eigvalsh(K / tr).clamp_min(0.0)
    if lam.sum() <= 0:
        return 0.0
    return _renyi_entropy(lam / lam.sum(), alpha)


def _cosine_kernel(Z: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Kernel coseno (P, P) de las filas de ``Z`` con diagonal fijada a 1.

    Convención para vectores nulos: su similitud coseno con cualquier otra fila es 0 y
    consigo mismos 1 (k(x, x) = 1 para todo x, como un kernel normalizado). Así tr K = P > 0
    siempre y la entropía está bien definida aunque haya filas nulas.
    """
    U = F.normalize(Z, dim=-1, eps=eps)
    K = U @ U.T
    K.fill_diagonal_(1.0)
    return K


def infonce(views: torch.Tensor, temperature: float = 0.1) -> float:
    """Pérdida InfoNCE entre vistas aumentadas (Oord et al., 2018, ec. 4; Skean et al., 2025,
    *Layer by layer*, sec. 3.3.3 "Augmentation Invariance Metrics").

    ``views`` tiene forma (P, K, D): K vistas (K >= 2) de cada uno de P prompts, cada una
    reducida a un vector (media de tokens). Con z^a_i = vista a del prompt i normalizada en L2
    y s(u, v) = <u, v> (similitud coseno), para cada par ordenado de vistas a != b:

        L_ab = -1/P sum_i log( exp(s(z^a_i, z^b_i)/tau) / sum_j exp(s(z^a_i, z^b_j)/tau) )

    y se devuelve la media de L_ab sobre los K(K-1) pares. El positivo de i es su otra vista;
    los negativos, las vistas de los demás prompts. Valores bajos = más invarianza y más
    separación entre prompts. Casos de referencia: vistas idénticas y prompts ortogonales dan
    log(1 + (P-1) e^{-1/tau}); representaciones colapsadas (todas iguales) dan log P.
    """
    if temperature <= 0:
        raise ValueError("temperature debe ser positiva")
    V = F.normalize(_check_views(views, "infonce"), dim=-1)
    P, K, _ = V.shape
    target = torch.arange(P)
    losses = [
        F.cross_entropy(V[:, a] @ V[:, b].T / temperature, target)
        for a in range(K) for b in range(K) if a != b
    ]
    return torch.stack(losses).mean().item()


def lidar(views: torch.Tensor, delta: float = 1e-4, tol: float = 1e-10) -> float:
    """LiDAR (Thilak et al., 2024, *LiDAR: Sensing linear probing performance in joint
    embedding SSL architectures*, ICLR 2024, sec. 3, ecs. 1-4; su uso por capa se describe en
    Skean et al., 2025, *Layer by layer*, sec. 3.3.3 "Augmentation Invariance Metrics").

    Análisis discriminante lineal con clases = prompts y muestras = vistas. Con ``views`` de
    forma (P, K, D), mu_i = (1/K) sum_j z_ij y mu = (1/P) sum_i mu_i:

        Sigma_b = 1/(P-1)     sum_i (mu_i - mu)(mu_i - mu)^T                         (ec. 1)
        Sigma_w = 1/(P K)     sum_i sum_j (z_ij - mu_i)(z_ij - mu_i)^T + delta I_D   (ec. 2)
        Sigma_lidar = Sigma_w^{-1/2} Sigma_b Sigma_w^{-1/2}                          (ec. 3)
        LiDAR = exp( -sum_k p_k log p_k ),   p_k = lambda_k / sum_l lambda_l         (ec. 4)

    con lambda_k los autovalores de Sigma_lidar (rango efectivo, Roy & Vetterli, 2007).
    Los divisores siguen literalmente las ecs. 1-2 de Thilak et al.: P-1 entre clases y P K
    (media sobre todas las vistas, no el estimador insesgado P(K-1)) dentro de cada clase; con
    delta > 0 y dispersión interna anisótropa el divisor cambia el espectro discriminante.
    Thilak et al. suman además un epsilon a cada p_k (ec. 4); aquí, en su lugar, se descartan
    los autovalores <= tol * lambda_max (umbral relativo al espectro, así el filtrado de
    autovalores no depende de la escala). LiDAR en conjunto sí puede variar al reescalar las
    vistas, porque Sigma_w escala con el cuadrado del factor mientras delta I queda fijo; solo
    es invariante a escala cuando Sigma_w = 0 (vistas idénticas). Si la dispersión entre clases es nula (todas las medias de clase
    iguales salvo redondeo, |mu_i - mu| <= 1e-12 max|z|) se devuelve 1, la misma convención
    que ``effective_rank``.
    Vale 1 si las medias de clase varían en una sola dirección y crece con el número de
    direcciones discriminantes (como máximo min(P-1, D)).
    """
    V = _check_views(views, "lidar")
    P, K, D = V.shape
    mu_c = V.mean(dim=1)                                   # (P, D)
    Cb = mu_c - mu_c.mean(dim=0, keepdim=True)
    S_b = Cb.T @ Cb / (P - 1)
    Cw = (V - mu_c[:, None, :]).reshape(P * K, D)
    S_w = Cw.T @ Cw / (P * K) + delta * torch.eye(D, dtype=V.dtype)
    w, U = torch.linalg.eigh(S_w)
    W = U @ torch.diag(w.clamp_min(delta).rsqrt()) @ U.T   # Sigma_w^{-1/2}
    # Dispersión entre clases nula (todas las medias iguales salvo redondeo): LiDAR = 1.
    scale = V.abs().max().item()
    if scale == 0.0 or Cb.abs().max().item() <= _NULL_REL_TOL * scale:
        return 1.0
    M = W @ S_b @ W
    lam = torch.linalg.eigvalsh((M + M.T) / 2)
    lam = lam[lam > tol * lam.max().item()]
    if lam.numel() == 0:
        return 1.0
    p = lam / lam.sum()
    return math.exp(-(p * p.log()).sum().item())


def dime(views: torch.Tensor, alpha: float = 1.0, num_permutations: int = 10, seed: int = 0) -> float:
    """DiME (Skean et al., 2023, *DiME: Maximizing mutual information by a difference of
    matrix-based entropies*, sec. 3, ec. 8; entropía de Rényi matricial en sec. 2.1, ec. 1, y
    entropía conjunta por producto de Hadamard en sec. 2.2; su uso por capa se describe en
    Skean et al., 2025, *Layer by layer*, sec. 3.3.3 "Augmentation Invariance Metrics").

    Para dos vistas a, b con kernels coseno K^a_ij = <z^a_i, z^a_j> / (||z^a_i|| ||z^a_j||)
    (matrices (P, P) entre prompts, diagonal 1) y la entropía matricial de Rényi
    S_alpha(A) = S_alpha de los autovalores de A / tr A:

        DiME_ab = E_pi[ S_alpha(K^a ⊙ Pi K^b Pi^T) ] - S_alpha(K^a ⊙ K^b)          (ec. 8)

    Convención para vectores nulos: k(x, x) = 1 y k(0, y) = 0 para y != x, de modo que
    tr K = P siempre; un colapso total a 0 da K^a = K^b = I y DiME = 0. Un kernel de traza
    nula tendría entropía 0.

    donde ⊙ es el producto de Hadamard (entropía conjunta) y Pi una permutación aleatoria
    de los prompts (vistas desemparejadas). Se aproxima la esperanza con ``num_permutations``
    permutaciones (semilla ``seed``) y se promedia sobre los K(K-1)/2 pares de vistas.
    Valores altos = las vistas emparejadas comparten más información que las desemparejadas.
    Vale 0 si las representaciones colapsan (K = matriz de unos) y ~0 si las vistas son
    independientes entre sí.
    """
    if num_permutations < 1:
        raise ValueError("num_permutations debe ser >= 1")
    V = _check_views(views, "dime")
    P, K, _ = V.shape
    kernels = [_cosine_kernel(V[:, a]) for a in range(K)]
    g = torch.Generator().manual_seed(seed)
    perms = [torch.randperm(P, generator=g) for _ in range(num_permutations)]
    values = []
    for a in range(K):
        for b in range(a + 1, K):
            Ka, Kb = kernels[a], kernels[b]
            joint = _kernel_entropy(Ka * Kb, alpha)
            unpaired = sum(_kernel_entropy(Ka * Kb[pi][:, pi], alpha) for pi in perms) / len(perms)
            values.append(unpaired - joint)
    return sum(values) / len(values)
