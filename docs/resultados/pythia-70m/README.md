# Resultados preliminares en CPU: Pythia-70M (issue #42)

Primera versión con números reales de las fases 1 y 2 de `docs/plan.md`, con un modelo
pequeño (6 capas) en CPU. Los experimentos grandes en GPU van en #17. **Son resultados
preliminares**: un modelo, una semilla y una tarea de probing.

## Archivos

| Archivo | Contenido |
|---|---|
| `metricas_por_capa.md` | Métricas por capa: entropía de prompt, rango efectivo, curvatura (media sobre prompts), entropía y rango de dataset, InfoNCE, LiDAR y DiME |
| `dispersion_por_capa.md` | Media, desviación típica y error estándar entre prompts de las métricas por prompt |
| `probing_por_capa.md` | Accuracy de test y de validación del probe lineal por capa (SST-2) |
| `gradientes_por_capa.md` | `‖∂L/∂W_Q‖_F` y `‖∂L/∂W_K‖_F` por capa (media sobre lotes) |
| `diagnostico.md` | Salida de `scripts/diagnose.py` |
| `figuras/*.png` | Métricas frente a la profundidad normalizada (banda = ±1 desviación típica entre prompts; línea discontinua = accuracy de probing) |

Los CSV completos (`metrics_per_prompt.csv`, etc.) se quedan en `results/preliminary/`, que no
se versiona.

## Cómo reproducirlo

Desde la raíz del repo, con el paquete instalado (`pip install -e .`). La primera ejecución
descarga `EleutherAI/pythia-70m`, `Salesforce/wikitext` y `nyu-mll/glue` (sst2).

```bash
# Fase 1: métricas por capa (incluida la invarianza). sweep.py llama a extract_metrics y
# añade la columna model que necesitan diagnose y make_figures.
python scripts/sweep.py configs/preliminary/pythia-70m.yaml \
    --output results/preliminary/sweep/metrics_all.csv
# Fase 1: probing lineal por capa.
python scripts/probe.py --config configs/preliminary/pythia-70m-probe.yaml
# Fase 2: normas de gradiente en W_Q / W_K.
python scripts/grad_norms.py --config configs/preliminary/pythia-70m.yaml
# Fase 2: diagnóstico.
python scripts/diagnose.py --sweep results/preliminary/sweep/metrics_all.csv \
    --grads EleutherAI/pythia-70m results/preliminary/pythia-70m/qk_grads_per_layer.csv \
    --probe EleutherAI/pythia-70m results/preliminary/pythia-70m/probe/probe_per_layer.csv \
    --output results/preliminary/diagnosis
# Figuras.
python scripts/make_figures.py --sweep results/preliminary/sweep/metrics_all.csv \
    --probe EleutherAI/pythia-70m results/preliminary/pythia-70m/probe/probe_per_layer.csv \
    --prompts EleutherAI/pythia-70m results/preliminary/pythia-70m/metrics_per_prompt.csv \
    --output results/preliminary/figures
# Exportar los resúmenes a este directorio (tablas markdown y 6 PNG de < 300 KB).
python scripts/export_results.py --run results/preliminary/pythia-70m \
    --diagnosis results/preliminary/diagnosis/diagnosis.md \
    --figures results/preliminary/figures --output docs/resultados/pythia-70m
```

## Configuración usada

- **Modelo**: `EleutherAI/pythia-70m`, revisión `main` (checkpoint final), `float32`, CPU.
  6 capas, D = 512. Última capa medida **antes** de la norma final (`final_layer: pre_norm`, #36).
- **Métricas y gradientes** (`configs/preliminary/pythia-70m.yaml`): los 512 primeros párrafos
  de al menos 200 caracteres de `Salesforce/wikitext` (`wikitext-103-raw-v1`, split
  `validation`), truncados a 128 tokens, lotes de 8. Entropía de Rényi con α = 1. Invarianza:
  2 vistas por prompt con `replace` (p = 0.1), temperatura de InfoNCE 0.1. Con P = 512 = D,
  el rango de dataset no queda acotado por el número de prompts.
- **Probing** (`configs/preliminary/pythia-70m-probe.yaml`): 8000 ejemplos de SST-2 (`train`,
  barajado con la semilla), partidos en 60 % train / 20 % validación / 20 % test (1600
  ejemplos de test). Media de tokens sin padding, regresión logística con L2 elegida en
  validación entre `{1e-4, 1e-3, 1e-2, 0.1, 1}`.
- **Semilla**: `runtime.seed = 0` en todos los pasos.
- **Entorno**: WSL2, 8 núcleos, ~4 GB de RAM; Python 3.14, torch 2.15.0+cpu,
  transformers 5.24.1, datasets 5.2.0.
- **Tiempos** (pared, con modelo y datasets ya en la caché de Hugging Face):

  | Paso | Tiempo |
  |---|---|
  | `sweep.py` (extract_metrics) | 3 min 12 s |
  | `probe.py` | 3 min 29 s |
  | `grad_norms.py` | 2 min 38 s |
  | `diagnose.py` | 1,4 s |
  | `make_figures.py` | 3,0 s |
  | **Total** | **≈ 9 min 24 s** |

## Lectura preliminar

**¿La pérdida de preservación de señal es gradual o abrupta?** El resultado es mixto, y en
este modelo **no apoya con claridad la versión gradual** de la hipótesis.

- Entre las capas 0 y 5 hay una pérdida moderada y no monótona de diversidad: el rango efectivo
  sube hasta la capa 2 (80,3), baja en la 3–4 (64,2 y 61,8) y se recupera en la 5 (71,8);
  LiDAR baja casi monótonamente (168,6 → 105,5) y la pérdida InfoNCE sube (0,22 → 0,70).
  La entropía de dataset cae sobre todo en el primer bloque (0,77 → 0,64) y después se mueve
  entre 0,60 y 0,66.
- La caída más grande con diferencia ocurre en el **último bloque** (capa 5 → 6): el rango
  efectivo pasa de 71,8 a 28,6, la entropía de prompt de 0,81 a 0,66 y el rango de dataset de
  151 a 34. `diagnose` la clasifica como **abrupta** (concentración 0,84: el 84 % de la caída
  desde el pico ocurre en un solo bloque), con inicio por umbral en la capa 3 (profundidad 0,5).
  La capa de máxima compresión es también la última (profundidad 1,0), y no una intermedia.
- No se ve desvanecimiento de los gradientes de Q/K con la profundidad: `‖∂L/∂W_K‖` crece de
  0,65 (capa 3) a 25,3 (capa 6) y `‖∂L/∂W_Q‖` oscila entre 0,35 y 0,74 sin tendencia, así que
  la norma conjunta es máxima en la última capa (`grad_kind = none`). Es lo esperable en un
  transformer pre-LN, donde las capas próximas a la salida reciben los gradientes más grandes.

**¿La mejor capa de probing es intermedia?** La estimación puntual apunta a una capa temprana
o intermedia (capa 1 en test, 78,8 %; capa 2 en validación, 78,9 %) frente al 77,3 % de la
última capa, pero **la curva es prácticamente plana**: todas las capas están entre 77,3 % y
78,8 %, un rango de 1,5 puntos, y el error estándar de una accuracy con 1600 ejemplos de test
es de ≈ 1 punto. Además, los embeddings (capa 0) ya dan 77,3 %: en SST-2 con media de tokens
gran parte de la señal es léxica, de modo que esta tarea discrimina poco entre capas.

**Lo que con este tamaño de muestra no se puede concluir**

- Que la mejor capa sea intermedia: la diferencia mejor-capa vs. última capa (1,5 puntos) no
  supera el ruido de muestreo del test; haría falta una prueba pareada (p. ej. McNemar), más
  ejemplos o varias semillas de partición.
- La forma de la caída: con 6 bloques la distinción gradual/abrupta depende mucho del umbral
  (`abrupt_threshold = 0.5`) y de un único bloque. La caída abrupta final puede estar ligada a
  la última capa de Pythia antes de la norma final (p. ej. activaciones de gran magnitud en
  pocas dimensiones, que concentran el espectro); no lo hemos comprobado aquí.
- Generalidad: un solo modelo (el más pequeño), un solo checkpoint, una semilla, un dataset
  de prompts y una tarea de probing. Las métricas de dataset e invarianza dan un único valor
  por capa, sin barra de error; la dispersión entre prompts (`dispersion_por_capa.md`) solo
  cubre las métricas por prompt.
- La comparación con Skean et al. (2025), que observan la compresión máxima en capas
  intermedias, requiere los modelos mayores de #17.
