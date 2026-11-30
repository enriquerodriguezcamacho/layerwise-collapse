# Layer-Wise Information Compression and Signal Preservation as a Collapse Diagnostic

Proyecto de la asignatura *Métodos Diferenciales* (Máster en IA, ICAI).

## Hipótesis

La pérdida progresiva de preservación de señal en las capas profundas, y no un único
colapso de rango abrupto, constituye un **colapso representacional gradual** que explica
por qué las capas intermedias suelen superar a las finales en tareas downstream.

## Objetivos

1. **Replicar** las métricas de calidad de representación por capa (entropía de prompt,
   entropía de dataset, curvatura, rango efectivo, métricas de invarianza a augmentations)
   en transformers (Pythia, Llama) y state-space models (Mamba).
2. **Contrastar** si las capas que sobre-comprimen coinciden con el inicio del colapso de
   rango y con gradientes evanescentes en las proyecciones query/key.
3. **Mitigar**: explorar early stopping o regularización por capa en el cuello de botella
   de compresión sin sacrificar el rendimiento de la capa final.

## Estado del proyecto

Informe completo en [`docs/report.md`](docs/report.md); plan y avance en
[`docs/plan.md`](docs/plan.md).

| Fase | Código | Ejecución |
|---|---|---|
| 1. Replicación: métricas por capa, invarianza, probing, checkpoints de Pythia | Hecho (#2–#11) | Pythia-70M en CPU ([`docs/resultados/pythia-70m/`](docs/resultados/pythia-70m/), #42). Modelos grandes y checkpoints: pendiente (#17, DGX) |
| 2. Diagnóstico: gradientes en W_Q / W_K, capa de máxima compresión, colapso de rango | Hecho (#12, #13); ampliación en curso (#37) | Pythia-70M en CPU (#42) |
| 3. Mitigación: baseline, regularizador de entropía, early stopping | Hecho (#14–#16) | Pendiente (#17, DGX) |
| Auditoría frente a la implementación de referencia | Hecho (#36, #40, #41, #46, [`docs/auditoria.md`](docs/auditoria.md)) | — |

Resultado preliminar (Pythia-70M, un modelo y una semilla): la mayor caída de rango y entropía
está en el último bloque y es abrupta y no hay desvanecimiento de gradientes Q/K. La mejor capa
de probing supera a la final en 1,5 puntos, una estimación descriptiva: su significación queda
pendiente de un análisis pareado. Detalles y limitaciones en el informe.

## Estructura

```
configs/              Configuraciones YAML (default, models/, preliminary/, training_dynamics/, train_*)
src/layercollapse/    Paquete principal
  models.py           Carga de modelos y extracción de hidden states por capa (sin padding)
  metrics.py          Entropía matricial, de prompt y de dataset, rango efectivo, curvatura,
                      InfoNCE, LiDAR y DiME
  augment.py          Vistas aumentadas a nivel de token para las métricas de invarianza
  probing.py          Probing lineal por capa (regresión logística con L2)
  gradients.py        Normas de gradiente en W_Q / W_K por capa
  diagnosis.py        Capa de máxima compresión, inicio y tipo de colapso, mejor capa de probing
  regularization.py   Entropía diferenciable y regularizador por capa
  train.py            Entrenamiento continuado, monitorización y early stopping
  checkpoints.py      Revisiones intermedias de Pythia
  data.py, config.py, plots.py
scripts/              Puntos de entrada CLI (leen configs YAML)
  slurm/              Jobs para la DGX
results/              Salidas (no se versionan)
tests/                Tests unitarios (CPU, modelos tiny, sin red)
docs/                 Plan, informe, auditoría, guía de la DGX y resultados exportados
```

## Instalación

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Scripts disponibles

| Script | Qué hace | Salida principal |
|---|---|---|
| `scripts/extract_metrics.py --config CFG` | Métricas por capa de un modelo (por prompt, de dataset y de invarianza) | `metrics_per_prompt.csv`, `metrics_per_layer.csv` |
| `scripts/sweep.py CFG... --output CSV` | Ejecuta `extract_metrics` para varios modelos y concatena (columna `model`) | `metrics_all.csv` |
| `scripts/probe.py --config CFG` | Probing lineal por capa | `probe/probe_per_layer.csv` |
| `scripts/training_dynamics.py --config CFG` | Métricas por capa en checkpoints intermedios de Pythia | `training_dynamics.csv` |
| `scripts/grad_norms.py --config CFG` | Normas de Frobenius de los gradientes en W_Q / W_K | `qk_grads_per_layer.csv` |
| `scripts/diagnose.py --sweep CSV --grads M CSV --probe M CSV` | Tabla de diagnóstico por modelo | `diagnosis.csv`, `diagnosis.md` |
| `scripts/make_figures.py --sweep CSV ...` | Figuras de métricas frente a la profundidad normalizada | PNG por métrica |
| `scripts/export_results.py --run DIR ...` | Exporta tablas markdown y figuras a `docs/resultados/` | `*.md`, `figuras/*.png` |
| `scripts/train.py --config CFG` | Entrenamiento continuado (baseline, regularizador o early stopping) | `train_log.csv`, `eval.csv`, `layer_metrics.csv`, checkpoints |

## Cómo reproducir cada fase

La capa L se mide en el residual antes de la norma final (`model.final_layer: pre_norm`, #36);
`post_norm` reproduce la convención de Hugging Face. Los CSV generados antes de #36 no son
comparables.

**Fase 1 — Replicación.** En CPU con Pythia-70M (≈ 10 min; comandos completos, incluidos
diagnóstico, figuras y exportación, en
[`docs/resultados/pythia-70m/README.md`](docs/resultados/pythia-70m/README.md)):

```bash
python scripts/sweep.py configs/preliminary/pythia-70m.yaml \
    --output results/preliminary/sweep/metrics_all.csv
python scripts/probe.py --config configs/preliminary/pythia-70m-probe.yaml
```

Otros modelos: `configs/models/*.yaml` (Pythia-70M a 2.8B, Mamba-130M/370M, Llama 3 8B). Los
grandes se lanzan en la DGX con `scripts/slurm/sweep.sh` (ver [`docs/dgx.md`](docs/dgx.md)).
Evolución durante el preentrenamiento:

```bash
python scripts/training_dynamics.py --config configs/training_dynamics/pythia-160m.yaml
```

**Fase 2 — Diagnóstico.**

```bash
python scripts/grad_norms.py --config configs/preliminary/pythia-70m.yaml
python scripts/diagnose.py --sweep results/preliminary/sweep/metrics_all.csv \
    --grads EleutherAI/pythia-70m results/preliminary/pythia-70m/qk_grads_per_layer.csv \
    --probe EleutherAI/pythia-70m results/preliminary/pythia-70m/probe/probe_per_layer.csv \
    --output results/preliminary/diagnosis
```

**Fase 3 — Mitigación** (GPU; configs para Pythia-70M y, con sufijo `_160m`, Pythia-160M):

```bash
sbatch scripts/slurm/train_baseline.sh configs/train_baseline.yaml
sbatch scripts/slurm/train_baseline.sh configs/train_entropy_reg.yaml
sbatch scripts/slurm/train_baseline.sh configs/train_early_stopping.yaml
```

**Tests** (CPU, sin red, < 2 min):

```bash
python -m pytest -q
```

## Paper

El documento principal del proyecto es el paper [`docs/paper/paper.pdf`](docs/paper/paper.pdf), con
los resultados de Pythia-70M y Pythia-160M y la fase de mitigación. [`docs/report.md`](docs/report.md)
es el informe técnico intermedio, con el detalle de la implementación.

## Uso de herramientas de IA

En este trabajo se han utilizado asistentes de inteligencia artificial para programar y revisar el
código, ejecutar parte de los experimentos y redactar el texto. La definición del plan de trabajo,
las decisiones de diseño, la interpretación de los resultados y la revisión final corresponden a los
autores.

## Referencia

Skean, O., Arefin, M. R., Zhao, D., Patel, N., Naghiyev, J., LeCun, Y., & Shwartz-Ziv, R. (2025).
*Layer by layer: Uncovering hidden representations in language models.* ICML 2025.
