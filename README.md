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

Resultados finales en el paper, [`docs/paper/paper.pdf`](docs/paper/paper.pdf); tablas y comandos
para reproducirlos en [`docs/resultados/`](docs/resultados/). Detalle de la implementación en el
informe técnico [`docs/report.md`](docs/report.md); plan en [`docs/plan.md`](docs/plan.md).

| Fase | Ejecutado | Resultados |
|---|---|---|
| 1. Replicación: métricas por capa, invarianza y probing | Pythia-70M y Pythia-160M en CPU | [`pythia-70m/`](docs/resultados/pythia-70m/), [`pythia-160m/`](docs/resultados/pythia-160m/) |
| 2. Diagnóstico: gradientes en W_Q / W_K, compresión y colapso de rango (centrado y sin centrar) | Pythia-70M y Pythia-160M en CPU | [`pythia-70m-centrado/`](docs/resultados/pythia-70m-centrado/), [`pythia-160m/`](docs/resultados/pythia-160m/) |
| 3. Mitigación: línea base, regularizador de entropía y early stopping | Pythia-70M, versión reducida en CPU | [`mitigacion-pythia-70m-cpu/`](docs/resultados/mitigacion-pythia-70m-cpu/) |
| Auditoría frente a la implementación de referencia | Hecha | [`docs/auditoria.md`](docs/auditoria.md) |

**Resultados.** En los dos modelos, el rango efectivo centrado tiene un valle en las capas
intermedias que se recupera hacia la salida; en Pythia-160M la mejor capa de probing (83,6 %,
capa 5) cae dentro del valle y supera en 3,4 puntos a la final. La entrada en el valle es abrupta y
no hay desvanecimiento de gradientes en W_Q / W_K. La caída de la última capa en el rango sin
centrar es una dirección común a todos los tokens, no una pérdida de dimensiones. En la versión
reducida de la mitigación, regularizar la entropía de la capa más comprimida solo surte efecto con
un peso grande, y entonces empeora la perplejidad y el probing de la capa final y desplaza la
compresión a las capas intermedias.

**Trabajo futuro.** Modelos mayores (Pythia-410M a 2.8B, Mamba, Llama 3 8B), evolución durante el
preentrenamiento y la mitigación a escala completa en GPU: el código y las configs están listos
(`configs/models/`, `configs/training_dynamics/`, `configs/train_*.yaml`, `scripts/slurm/`).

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

**Pythia-160M y rango centrado** (CPU, ≈ 15 min): comandos en
[`docs/resultados/pythia-160m/README.md`](docs/resultados/pythia-160m/README.md) y
[`docs/resultados/pythia-70m-centrado/README.md`](docs/resultados/pythia-70m-centrado/README.md).

**Fase 3 — Mitigación.** Versión reducida en CPU (≈ 45 min; comandos en
[`docs/resultados/mitigacion-pythia-70m-cpu/README.md`](docs/resultados/mitigacion-pythia-70m-cpu/README.md)):

```bash
for v in baseline entropy_reg entropy_reg_l10 early_stopping; do
  python scripts/train.py --config configs/today/train_${v}_cpu.yaml
done
```

Diseño completo en GPU (configs para Pythia-70M y, con sufijo `_160m`, Pythia-160M):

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
