"""Entrenamiento continuado de un LM causal con monitorización de métricas por capa.

Baseline de la fase 3 (``docs/plan.md``): preentrenamiento continuado / fine-tuning de un
modelo pequeño (Pythia-70M/160M) en wikitext. El bucle usa AdamW, warmup lineal + decaimiento
coseno, recorte de la norma del gradiente, acumulación de gradiente y AMP opcional. Cada
``eval_every`` pasos se evalúa la perplejidad en un conjunto fijo de bloques de validación y
las métricas por capa (``layercollapse.metrics``) sobre un conjunto fijo de prompts.

Las funciones de este módulo no leen configs ni escriben CSV; la E/S está en
``scripts/train.py``. La única excepción son los checkpoints, que ``train`` guarda en
``checkpoint_dir/step<N>/`` con ``save_pretrained`` (cargables con ``load_model``).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch

from layercollapse.diagnosis import compression_layer
from layercollapse.metrics import (
    curvature,
    dataset_effective_rank,
    dataset_entropy,
    effective_rank,
    matrix_entropy,
)
from layercollapse.models import batched_hidden_states, forward_with_hidden_states
from layercollapse.regularization import EntropyRegConfig, bottleneck_entropy

# Métricas por prompt: se promedian sobre los prompts en cada capa.
# Durante el entrenamiento, "prompt_entropy" y "dataset_entropy" son la entropía matricial
# *sin* centrar ni normalizar filas (la misma cantidad que optimiza el regularizador de
# ``regularization.py``), no ``metrics.prompt_entropy``: esa señal decide ``entropy_threshold``,
# el mejor checkpoint y la capa con ``entropy_regularization.layers=auto``. Cambiarla queda
# pendiente de decidir junto con el regularizador (docs/auditoria.md, P1).
PROMPT_METRICS: dict[str, Callable[[torch.Tensor, float], float]] = {
    "prompt_entropy": lambda Z, alpha: matrix_entropy(Z, alpha=alpha),
    "effective_rank": lambda Z, alpha: effective_rank(Z),
    "curvature": lambda Z, alpha: curvature(Z),
}
# Métricas de dataset: una por capa sobre las medias de tokens de cada prompt, forma (P, D).
DATASET_METRICS: dict[str, Callable[[torch.Tensor, float], float]] = {
    "dataset_entropy": lambda R, alpha: dataset_entropy(R, alpha=alpha, preprocess=False),
    "dataset_effective_rank": lambda R, alpha: dataset_effective_rank(R),
}
SUPPORTED_METRICS = tuple(PROMPT_METRICS) + tuple(DATASET_METRICS)

AMP_DTYPES = {"none": None, "bf16": torch.bfloat16, "fp16": torch.float16}


@dataclass(frozen=True)
class EarlyStoppingConfig:
    """Capas (índices desde 1 o «auto» en el paso 0), límite de perplejidad y parada."""

    layers: tuple[int, ...] | str
    max_perplexity: float
    patience: int = 3
    entropy_threshold: float | None = None

    def __post_init__(self) -> None:
        if self.layers != "auto":
            layers = tuple(self.layers)
            if not layers or any(type(layer) is not int or layer < 1 for layer in layers):
                raise ValueError("early_stopping.layers debe ser 'auto' o índices positivos")
            if len(set(layers)) != len(layers):
                raise ValueError("early_stopping.layers no admite capas repetidas")
            object.__setattr__(self, "layers", layers)
        if type(self.patience) is not int or self.patience < 1:
            raise ValueError("early_stopping.patience debe ser un entero positivo")
        if not math.isfinite(self.max_perplexity) or self.max_perplexity < 1:
            raise ValueError("early_stopping.max_perplexity debe ser finita y >= 1")
        if self.entropy_threshold is not None and (
            not math.isfinite(self.entropy_threshold) or self.entropy_threshold < 0
        ):
            raise ValueError("early_stopping.entropy_threshold debe ser finita y >= 0")


@dataclass
class EarlyStopping:
    """Maximiza la entropía media entre las evaluaciones que cumplen el límite."""

    config: EarlyStoppingConfig
    best_entropy: float = -math.inf
    best_step: int | None = None
    evaluations_without_improvement: int = 0

    def update(self, step: int, entropy: float, perplexity: float) -> tuple[bool, bool, str | None]:
        """Devuelve si cumple el límite, si mejora y el motivo de parada (si procede)."""
        eligible = math.isfinite(perplexity) and perplexity <= self.config.max_perplexity
        finite_entropy = math.isfinite(entropy)
        improved = eligible and finite_entropy and entropy > self.best_entropy
        if improved:
            self.best_entropy = entropy
            self.best_step = step
            self.evaluations_without_improvement = 0
        else:
            self.evaluations_without_improvement += 1

        threshold = self.config.entropy_threshold
        if finite_entropy and threshold is not None and entropy < threshold:
            return eligible, improved, "entropy_threshold"
        if self.evaluations_without_improvement >= self.config.patience:
            return eligible, improved, "patience"
        return eligible, improved, None


@dataclass
class TrainConfig:
    """Hiperparámetros del bucle de entrenamiento (sección ``training`` de la config YAML)."""

    max_steps: int = 1000
    batch_size: int = 8
    grad_accum_steps: int = 1
    lr: float = 1e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.95)
    max_grad_norm: float = 1.0
    amp: str = "none"                 # none | bf16 | fp16
    log_every: int = 10
    eval_every: int = 100
    save_every: int = 0               # 0 = solo el checkpoint final
    eval_batch_size: int = 8
    seed: int = 0
    early_stopping: EarlyStoppingConfig | None = None
    entropy_regularization: EntropyRegConfig | None = None

    def __post_init__(self) -> None:
        if self.amp not in AMP_DTYPES:
            raise ValueError(f"training.amp debe ser uno de {list(AMP_DTYPES)}: {self.amp!r}")
        for name in ("max_steps", "batch_size", "grad_accum_steps", "log_every", "eval_every"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"training.{name} debe ser un entero positivo")
        if self.warmup_steps < 0 or self.save_every < 0:
            raise ValueError("training.warmup_steps y training.save_every deben ser >= 0")
        if not 0.0 <= self.min_lr_ratio <= 1.0:
            raise ValueError("training.min_lr_ratio debe estar en [0, 1]")
        self.betas = tuple(self.betas)


def lr_factor(step: int, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.0) -> float:
    """Factor multiplicativo del learning rate en el paso ``step`` (0-indexado).

    Warmup lineal seguido de decaimiento coseno hasta ``min_lr_ratio`` (Loshchilov & Hutter,
    2017, *SGDR*, ec. 5, sin reinicios), con W = ``warmup_steps`` y T = ``total_steps``:

        f(s) = s / W                                               si s < W
        f(s) = r + (1 - r) * (1 + cos(pi * p)) / 2,  p = (s - W) / (T - W)   si s >= W

    con ``p`` acotado a [0, 1] y r = ``min_lr_ratio``. f(0) = 0 si W > 0, f(W) = 1, f(T) = r.
    """
    if step < warmup_steps:
        return step / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def pack_texts(tok, texts: list[str], seq_len: int, max_blocks: int | None = None) -> torch.Tensor:
    """Tokeniza, concatena los textos separados por EOS y corta en bloques de ``seq_len``.

    Devuelve un tensor ``(B, seq_len)`` de ``input_ids``. Se descarta el resto final que no
    llena un bloque, así que no hay padding y la ``attention_mask`` es toda unos.
    Con ``max_blocks`` se recortan los primeros ``max_blocks`` bloques.
    """
    if seq_len < 2:
        raise ValueError("seq_len debe ser >= 2 para tener al menos un token objetivo")
    eos = [tok.eos_token_id] if tok.eos_token_id is not None else []
    pieces = [
        torch.tensor(ids + eos, dtype=torch.long)
        for ids in tok(texts, add_special_tokens=False)["input_ids"]
    ]
    stream = torch.cat(pieces) if pieces else torch.empty(0, dtype=torch.long)
    num_blocks = stream.numel() // seq_len
    if max_blocks is not None:
        num_blocks = min(num_blocks, max_blocks)
    if num_blocks == 0:
        raise ValueError(f"No hay tokens suficientes para un bloque de {seq_len} tokens")
    return stream[: num_blocks * seq_len].view(num_blocks, seq_len)


def _autocast(device: torch.device, amp: str):
    dtype = AMP_DTYPES[amp]
    if dtype is None:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def _grad_scaler(enabled: bool):
    """``GradScaler`` compatible con PyTorch ≥ 2.2.

    ``torch.amp.GradScaler`` solo existe desde PyTorch 2.3; en versiones anteriores se usa
    ``torch.cuda.amp.GradScaler``. Solo se activa con fp16 en CUDA; desactivado, ``scale``,
    ``step`` y ``update`` se reducen a la ruta normal del optimizador.
    """
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


@torch.no_grad()
def evaluate_loss(model, blocks: torch.Tensor, batch_size: int, device, amp: str = "none") -> float:
    """Pérdida media de entropía cruzada (nats/token) sobre ``blocks`` ``(B, S)``.

    Todos los bloques tienen la misma longitud y no hay padding, así que la media de las
    pérdidas por bloque, ponderada por el número de bloques del lote, es la media por token:
    loss = -(1 / (B (S-1))) sum_b sum_t log p(x_{b,t+1} | x_{b,<=t}).
    La perplejidad es exp(loss).
    """
    was_training = model.training
    model.eval()
    device = torch.device(device)
    total = 0.0
    for start in range(0, len(blocks), batch_size):
        batch = blocks[start:start + batch_size].to(device)
        with _autocast(device, amp):
            loss = model(input_ids=batch, labels=batch, use_cache=False).loss
        total += loss.float().item() * len(batch)
    model.train(was_training)
    return total / len(blocks)


@torch.no_grad()
def layer_metrics(
    model, tok, prompts: list[str], names: list[str], alpha: float = 1.0,
    max_length: int = 128, batch_size: int = 8, device=None,
) -> pd.DataFrame:
    """Métricas por capa sobre un conjunto fijo de prompts (mismas definiciones que
    ``scripts/extract_metrics.py``).

    Las métricas de ``PROMPT_METRICS`` se calculan sobre cada ``Z`` (N, D) sin padding y se
    promedian sobre prompts; las de ``DATASET_METRICS`` se calculan sobre R (P, D), con
    R_p = media de los tokens reales del prompt p. Devuelve un DataFrame con columnas
    ``(layer, depth, métricas...)``, ``depth = layer / L``.
    """
    unknown = [n for n in names if n not in SUPPORTED_METRICS]
    if unknown:
        raise ValueError(f"Métricas no soportadas durante el entrenamiento: {unknown}")
    was_training = model.training
    model.eval()
    per_prompt: list[list[dict[str, float]]] = []
    means: list[torch.Tensor] = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start:start + batch_size]
        for layers in batched_hidden_states(model, tok, batch, device, max_length):
            per_prompt.append([
                {n: PROMPT_METRICS[n](Z, alpha) for n in names if n in PROMPT_METRICS}
                for Z in layers
            ])
            means.append(torch.stack([Z.mean(dim=0) for Z in layers]))
    model.train(was_training)

    reps = torch.stack(means, dim=1)  # (L+1, P, D)
    num_layers = reps.shape[0] - 1
    rows = []
    for layer, R in enumerate(reps):
        row: dict[str, float] = {"layer": layer, "depth": layer / num_layers}
        for n in names:
            if n in PROMPT_METRICS:
                row[n] = sum(p[layer][n] for p in per_prompt) / len(per_prompt)
            else:
                row[n] = DATASET_METRICS[n](R, alpha)
        rows.append(row)
    return pd.DataFrame(rows)


def save_checkpoint(model, tok, optimizer, scheduler, step: int, checkpoint_dir: Path) -> Path:
    """Guarda modelo y tokenizer (``save_pretrained``) y el estado del optimizador en
    ``checkpoint_dir/step<N>/``. El nombre sigue la convención ``step<N>`` de Pythia, así que
    el directorio se puede pasar como ``model.name`` a ``extract_metrics``."""
    path = Path(checkpoint_dir) / f"step{step}"
    model.save_pretrained(path)
    if tok is not None:
        tok.save_pretrained(path)
    torch.save({"step": step, "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict()}, path / "trainer_state.pt")
    return path


@dataclass
class TrainResult:
    """Historiales del entrenamiento en formato largo."""

    log: pd.DataFrame       # step, lr, loss, grad_norm [, reg_entropy] (medias del intervalo)
    eval: pd.DataFrame      # step, eval_loss, perplexity
    layers: pd.DataFrame    # step, layer, depth, métricas...


def _batches(num_blocks: int, batch_size: int, generator: torch.Generator):
    """Índices de lotes infinitos: permutación nueva de los bloques en cada época."""
    while True:
        order = torch.randperm(num_blocks, generator=generator)
        for start in range(0, num_blocks - batch_size + 1, batch_size):
            yield order[start:start + batch_size]
        if num_blocks < batch_size:
            yield order


def train(
    model, tok, train_blocks: torch.Tensor, eval_blocks: torch.Tensor, prompts: list[str],
    cfg: TrainConfig, metric_names: list[str], *, alpha: float = 1.0, max_length: int = 128,
    device=None, checkpoint_dir: Path | None = None,
    on_eval: Callable[[TrainResult], None] | None = None,
) -> TrainResult:
    """Entrena ``model`` hasta ``cfg.max_steps`` pasos de optimización.

    Cada paso acumula ``grad_accum_steps`` micro-lotes de ``batch_size`` bloques. Se evalúa
    (perplejidad + métricas por capa) en el paso 0, cada ``eval_every`` pasos y al final;
    tras cada evaluación se llama a ``on_eval`` con los historiales acumulados (para que el
    script vaya escribiendo los CSV). Los checkpoints se guardan cada ``save_every`` pasos y
    al completar el presupuesto si ``checkpoint_dir`` no es ``None``. Con parada
    temprana se guarda también cada nuevo mejor checkpoint admisible.

    Con ``cfg.entropy_regularization`` (lambda, capas L_b, alpha) la pérdida optimizada es
    loss_LM - lambda * sum_{l in L_b} S_alpha(Z_l) (``layercollapse.regularization``); la
    columna ``loss`` del log sigue siendo loss_LM y ``reg_entropy`` registra la suma de
    entropías. Con ``layers: auto`` L_b = {capa de máxima compresión en el paso 0}.
    """
    stopping = EarlyStopping(cfg.early_stopping) if cfg.early_stopping is not None else None
    stopping_layers = cfg.early_stopping.layers if cfg.early_stopping is not None else ()
    reg = cfg.entropy_regularization
    reg_layers: list[int] = [] if reg is None or reg.layers == "auto" else list(reg.layers)
    needs_entropy = stopping is not None or (reg is not None and reg.layers == "auto")
    if needs_entropy:
        if not prompts:
            raise ValueError("early_stopping y entropy_regularization.layers=auto requieren "
                             "prompts para medir la entropía")
        if "prompt_entropy" not in metric_names:
            metric_names = [*metric_names, "prompt_entropy"]

    device = torch.device(device) if device is not None else next(model.parameters()).device
    torch.manual_seed(cfg.seed)
    generator = torch.Generator().manual_seed(cfg.seed)
    model.to(device).train()

    decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.lr, betas=cfg.betas,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_factor(s, cfg.warmup_steps, cfg.max_steps, cfg.min_lr_ratio),
    )
    use_scaler = cfg.amp == "fp16" and device.type == "cuda"
    scaler = _grad_scaler(use_scaler)

    log_columns = ["step", "lr", "loss", "grad_norm"] + (["reg_entropy"] if reg else [])
    log_rows: list[dict] = []
    eval_rows: list[dict] = []
    layer_frames: list[pd.DataFrame] = []

    def result() -> TrainResult:
        layers = pd.concat(layer_frames, ignore_index=True) if layer_frames else pd.DataFrame()
        log = pd.DataFrame(log_rows, columns=log_columns)
        return TrainResult(log, pd.DataFrame(eval_rows), layers)

    def run_eval(step: int) -> bool:
        nonlocal stopping_layers
        loss = evaluate_loss(model, eval_blocks, cfg.eval_batch_size, device, cfg.amp)
        try:
            perplexity = math.exp(loss)
        except OverflowError:
            perplexity = math.inf
        row = {"step": step, "eval_loss": loss, "perplexity": perplexity}
        stop_reason = None
        if metric_names:
            frame = layer_metrics(model, tok, prompts, metric_names, alpha, max_length,
                                  cfg.eval_batch_size, device)
            frame.insert(0, "step", step)
            layer_frames.append(frame)
        if stopping_layers == "auto" or (reg is not None and not reg_layers):
            bottleneck = compression_layer(frame["prompt_entropy"], frame["layer"])
            if stopping_layers == "auto":
                stopping_layers = (bottleneck,)
            if reg is not None and not reg_layers:
                reg_layers.append(bottleneck)
        if stopping is not None:
            if max(stopping_layers) > frame["layer"].max():
                raise ValueError("early_stopping.layers contiene índices fuera del modelo")
            entropies = frame.set_index("layer").loc[list(stopping_layers), "prompt_entropy"]
            entropy = float(entropies.mean(skipna=False))
            eligible, improved, stop_reason = stopping.update(step, entropy, perplexity)
            row.update(
                bottleneck_entropy=entropy,
                early_stopping_layers=" ".join(map(str, stopping_layers)),
                perplexity_ok=eligible,
                best_step=stopping.best_step,
                evaluations_without_improvement=stopping.evaluations_without_improvement,
                stop_reason=stop_reason,
            )
            if improved and checkpoint_dir is not None:
                save_checkpoint(model, tok, optimizer, scheduler, step, checkpoint_dir)
        if reg is not None:
            row["reg_layers"] = " ".join(map(str, reg_layers))
        eval_rows.append(row)
        return stop_reason is not None

    should_stop = run_eval(0)
    if on_eval is not None:
        on_eval(result())
    if should_stop:
        model.eval()
        return result()
    batches = _batches(len(train_blocks), cfg.batch_size, generator)
    running_loss, running_reg, running_count = 0.0, 0.0, 0
    for step in range(1, cfg.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss, step_reg = 0.0, 0.0
        for _ in range(cfg.grad_accum_steps):
            batch = train_blocks[next(batches)].to(device)
            with _autocast(device, cfg.amp):
                if reg is None:
                    out = model(input_ids=batch, labels=batch, use_cache=False,
                                output_hidden_states=False)
                else:
                    out = forward_with_hidden_states(
                        model, input_ids=batch, labels=batch, use_cache=False,
                    )
            loss = out.loss
            total = loss
            if reg is not None:
                # Fuera de autocast: la entropía se calcula en float64. Los bloques de
                # pack_texts no tienen padding, así que no hace falta attention_mask.
                entropy = bottleneck_entropy(out.hidden_states, reg_layers, reg.alpha)
                total = loss - reg.weight * entropy.to(loss.dtype)
                step_reg += entropy.detach().item() / cfg.grad_accum_steps
            scaler.scale(total / cfg.grad_accum_steps).backward()
            step_loss += loss.detach().float().item() / cfg.grad_accum_steps
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg.max_grad_norm, error_if_nonfinite=not use_scaler,
        )
        lr = optimizer.param_groups[0]["lr"]
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        # Si GradScaler detecta gradientes no finitos, omite optimizer.step() y reduce la
        # escala: en ese caso no se avanza el scheduler para no gastar un paso de warmup.
        if scaler.get_scale() >= scale_before:
            scheduler.step()

        running_loss += step_loss
        running_reg += step_reg
        running_count += 1
        should_eval = step % cfg.eval_every == 0 or step == cfg.max_steps
        should_stop = should_eval and run_eval(step)
        if step % cfg.log_every == 0 or step == cfg.max_steps or should_stop:
            log_row = {"step": step, "lr": lr, "loss": running_loss / running_count,
                       "grad_norm": float(grad_norm)}
            if reg is not None:
                log_row["reg_entropy"] = running_reg / running_count
            log_rows.append(log_row)
            running_loss, running_reg, running_count = 0.0, 0.0, 0
        if checkpoint_dir is not None and (
            (cfg.save_every and step % cfg.save_every == 0) or step == cfg.max_steps
        ) and (stopping is None or stopping.best_step != step):
            save_checkpoint(model, tok, optimizer, scheduler, step, checkpoint_dir)
        if should_eval and on_eval is not None:
            on_eval(result())
        if should_stop:
            break

    model.eval()
    return result()
