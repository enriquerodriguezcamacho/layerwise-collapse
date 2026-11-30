# Auditoría del pipeline

Revisión previa a los experimentos reales y al informe. Referencia externa usada para
comparar: implementación de Skean et al. (2025), repositorio `OFSkean/information_flow`,
`experiments/utils/metrics/metric_functions.py` y `metric_calling.py`. El seguimiento #46
verificó la rama de entropía de orden 2 de `repitl`.

## Extracción y métricas

Issue #40. Resultado: **OK** (correcto tal cual, a veces con un test de verificación nuevo),
**corregido** (había un fallo; se arregla con un test que fallaba antes) o **pendiente**
(problema real pero grande o dudoso; no se cambia y se explica abajo).

| Componente | Qué se comprobó | Resultado | Referencia |
|---|---|---|---|
| Forma y número de capas | `L+1` matrices `(N, D)` en CPU y `float32`; capa L antes de la norma final (#36) | OK | `models.py` `hidden_states`, `forward_with_hidden_states`; `test_models.py` |
| Padding, camino por prompt | Se quitan las posiciones con `attention_mask == 0`, a la derecha **y a la izquierda**, en GPT-NeoX, Llama y Mamba | OK (test nuevo para padding a la izquierda) | `models.py` `hidden_states`; `test_left_padding_is_removed_in_single_prompt_path` |
| Padding, camino por lotes | Lado del tokenizer: `position_ids` desde la máscara con padding a la izquierda; Mamba se reordena a padding a la derecha; resultados idénticos a los de prompts sueltos | OK | `models.py` `batched_hidden_states`; `test_batched_metrics_match_individual` |
| Truncado | `truncation=True, max_length` (se conserva el principio del texto) igual en `encode`, en los lotes y en las vistas aumentadas | OK (ver pendiente P4) | `models.py` `encode`; `extract_metrics.py` `view_means` |
| Token de padding | `pad_token = eos_token` si falta (Pythia, Llama 3); no afecta porque el padding se enmascara y se elimina | OK | `models.py` `load_model` |
| Semillas | `torch.manual_seed(runtime.seed)`; aumentos con un `Random(seed)` local; permutaciones de DiME con un `Generator` local; la muestra etiquetada se baraja con la semilla | OK | `extract_metrics.py`, `augment.py`, `metrics.py` `dime`, `data.py` `load_labeled_texts` |
| Carga de prompts | Primeros `num_prompts` textos con ≥ 200 caracteres (deterministas; así `curvature` tiene N ≥ 3) | OK (ver pendiente P5) | `data.py` `load_prompts` |
| Entropía matricial α=1 y α=2 | Fórmula de Rényi sobre la Gram normalizada por la traza, autovalores en `float64`, divisor `log(min(N, D))` (= `maxEntropy` de la referencia) | **corregido**: con `Z = 0` y α≠1 devolvía `inf` (log de una suma vacía); con traza positiva < 1e-12 el mínimo absoluto del denominador dejaba un espectro que no sumaba 1 (`1e-8·I₃`, α=2 daba ≈ 15.8 en vez de 1). Ahora la traza nula se trata aparte y no hay mínimo | `metrics.py` `matrix_entropy`, `_normalized_gram_eigvals`; `test_zero_matrix_has_zero_entropy`, `test_matrix_entropy_is_scale_invariant` |
| Entropía de prompt | La referencia centra los tokens de cada prompt y normaliza cada fila en L2 (`normalize`) antes de la Gram; aquí se usaba `Z` sin preprocesar, y la dirección media común dominaba el espectro (entropía ≈ 0) | **corregido**: nueva `prompt_entropy` (con `center_and_normalize_rows`, que divide cada fila no nula por su norma real, sin mínimo absoluto: invariante a escala, `test_prompt_and_dataset_entropy_are_scale_invariant`) usada en `extract_metrics`. La monitorización de `train` mantiene la entropía sin preprocesar porque controla el umbral, el mejor checkpoint y la capa `auto` del regularizador (ver P1) | `metrics.py` `prompt_entropy`, `center_and_normalize_rows`; `test_prompt_entropy_*`, `test_cli_writes_dataset_metrics_and_depth` |
| Entropía de dataset | Media de los tokens reales de cada prompt (igual que la referencia); faltaba el mismo centrado y normalizado sobre los prompts | **corregido**: `dataset_entropy(preprocess=True)` por defecto; el centrado es global, no por lote (diferencia documentada) | `metrics.py` `dataset_entropy`; `test_dataset_entropy_ignores_common_mean_direction` |
| `clamp(cov, min=0)` de la referencia | La referencia trunca a 0 los elementos negativos de la Gram **elemento a elemento** (eso rompe la semidefinición positiva y depende de si se forma `ZZᵀ` o `ZᵀZ`) | Diferencia deliberada: no se replica (docstring) | `metrics.py` `prompt_entropy` (docstring); `tests/test_metrics.py` `spectral_entropy` |
| Entropía matricial, α = 2 | Para una misma Gram K de traza 1, `compute_entropy` llama a `repitl` y `frobeniusGIP` devuelve ‖K‖²_F/m² con m = min(N, D). La entropía de referencia suma así 2·log(m) antes de normalizar y 2 unidades con `maxEntropy` (m > 1) | Se conserva S₂(K) = −log(‖K‖²_F), ec. 1 del artículo aplicada a α = 2 | `metrics.py` `matrix_entropy` y fuentes debajo de la tabla |
| Invariancia a traslaciones (#46) | La norma de las coordenadas originales podía hacer que una traslación común ocultara variación real | **corregido**: centrado relativo a la primera fila para entropía de prompt y rango efectivo centrado. En curvatura, el umbral usa las normas de los desplazamientos | `test_metrics_are_invariant_to_large_common_translation` |
| Rango efectivo (sin centrar y centrado) | Roy & Vetterli con valores singulares en `float64`. El [artículo](https://arxiv.org/html/2502.02013v2) incluye el rango efectivo (§3.3.1 y teorema 1). El código público estima la dimensión intrínseca mediante TwoNN. Sin centrar por defecto para detectar el colapso hacia una dirección común; `center=True` recupera el rango de la parte variable | **corregido**: el mínimo absoluto 1e-12 en la suma de valores singulares rompía la invariancia a escala (`1e-15·I₃` daba 1.02 en vez de 3). Ahora el espectro nulo se trata aparte y vale 1 | `metrics.py` `effective_rank`; `test_effective_rank_centered_removes_common_direction`, `test_effective_rank_flat_spectrum_is_scale_invariant` |
| Curvatura | arccos del coseno con signo entre diferencias consecutivas (Hosseini & Fedorenko). La referencia usa `|cos|` y filas normalizadas | **corregido**: un desplazamiento nulo daba π/2 (denominador truncado), así que una trayectoria constante parecía un giro recto; ahora ese par vale 0, como en la referencia. Resto de diferencias documentadas en el docstring (ver P6) | `metrics.py` `curvature`; `test_constant_trajectory_has_zero_curvature`, `test_repeated_token_counts_as_zero_angle` |
| InfoNCE | Coseno, τ = 0.1 y centrado de vistas como en la referencia; aquí es simétrica (media de L₁₂ y L₂₁) y la referencia solo calcula L₁₂ | OK; diferencia documentada | `metrics.py` `infonce`, `center_views` |
| LiDAR | δ = 1e-4 y divisor P·K de Σ_w como en la referencia; la referencia divide Σ_b por P (aquí P−1), lo que no cambia LiDAR. La referencia devuelve la entropía de Rényi S_α de Σ_lidar con α configurable (1 por defecto) y la divide por min(log P, log D) (`maxEntropy`); aquí se devuelve exp(S_1) sin normalizar (Thilak et al.). Con α=1, referencia = log(LiDAR)/min(log P, log D) | OK; diferencias documentadas (valores absolutos no comparables) | `metrics.py` `lidar` |
| DiME | Kernel coseno = Gram lineal tras `center_views` (con P ≤ D); 10 permutaciones con semilla. Tres diferencias con la referencia: (1) exige exactamente 2 vistas, aquí K ≥ 2 promediando pares; (2) con P > D usa la Gram de características D×D (la permutación reordena características), aquí siempre la Gram P×P de prompts (ec. 8); (3) divide por min(log P, log D), aquí sin normalizar | OK; diferencias deliberadas documentadas; la equivalencia con `repitl.doe` no se ha verificado (paquete externo) | `metrics.py` `dime` |
| Aumentos | Determinismo por semilla, probabilidad 0 = identidad, IDs dentro del vocabulario | OK (ver P7) | `augment.py` `augment_batch`; `test_augment.py` |
| Probing: fugas | Estandarización con la media y la desviación del train; λ elegida solo en validación; reentrenamiento en train+val; el test solo se usa al final | OK (test nuevo: cambiar las etiquetas de test no cambia la λ elegida) | `probing.py` `probe_layer`; `test_l2_selection_does_not_see_test_set` |
| Probing: datos | SST-2 de GLUE, split `train`, partido al azar | **pendiente** (P2) | `configs/probe.yaml` |
| Configs Pythia-70M/160M/410M | `float32`, `batch_size 8`, `max_length 128`, `num_prompts 64`, `num_views 2`, `final_layer pre_norm` | OK para smoke y para ejecución local; ver P3/P4 para las ejecuciones definitivas | `configs/default.yaml`, `configs/models/pythia-*.yaml` |

Para α = 2 se inspeccionó `representation_itl` 1.0.7 en la revisión
`e5d8a125ca5adb76b1d148a567ceefbb81372c28`. La referencia publica una dependencia Git
sin versión ni revisión fijada, por lo que la instalación depende del estado del repositorio
en ese momento. El incremento anterior compara ambas fórmulas sobre la misma Gram y es
independiente del truncado elemento a elemento que aplica `compute_entropy`.
[Dependencia de la referencia](https://github.com/OFSkean/information_flow/blob/dde387a70254e21c95a6fdda2ab7db93fb5c2a00/requirements.txt),
[código de métricas de la referencia](https://github.com/OFSkean/information_flow/blob/dde387a70254e21c95a6fdda2ab7db93fb5c2a00/experiments/utils/metrics/metric_functions.py),
[versión de repitl](https://github.com/uk-cliplab/representation-itl/blob/e5d8a125ca5adb76b1d148a567ceefbb81372c28/setup.cfg),
[implementación de repitl](https://github.com/uk-cliplab/representation-itl/blob/e5d8a125ca5adb76b1d148a567ceefbb81372c28/src/repitl/matrix_itl.py).

### Pendientes (no se cambian en este issue)

- **P1. Regularizador de entropía (#15) sin preprocesar.** `regularization.differentiable_matrix_entropy`
  sigue la fórmula de `matrix_entropy` sobre `Z` tal cual. Para no desacoplar objetivo y
  controles, la monitorización de `train` (columnas `prompt_entropy` y `dataset_entropy`, que
  usan `entropy_threshold`, la selección del mejor checkpoint de #16 y
  `entropy_regularization.layers=auto`) **sigue sin preprocesar**, a diferencia de
  `extract_metrics`. Hay que decidir si regularizador y controles pasan a la entropía centrada
  y normalizada (es diferenciable); el cambio exige recalibrar `entropy_threshold`. Necesita un
  issue propio.
- **P2. Posible fuga en el probing con SST-2.** El split `train` de GLUE/SST-2 contiene frases y
  subfrases de los mismos árboles sintácticos, así que un reparto al azar puede poner fragmentos
  de una misma oración en train y en test. Opciones: `fancyzhx/ag_news`, o usar `validation`
  de SST-2 (872 oraciones completas) como test. No se puede comprobar sin red; es una decisión
  de diseño experimental.
- **P3. `num_prompts: 64` es poco para las métricas de dataset e invarianza.** Con P = 64 la
  entropía de dataset se normaliza por log 64, y en LiDAR Σ_w (128 muestras en D = 512–1024)
  queda dominada por δ·I. Para las ejecuciones definitivas conviene usar P ≥ 512, como en la
  referencia, que usa todo el dataset.
- **P4. `max_length: 128` frente a 2048 en la referencia.** Muchos párrafos de wikitext quedan
  truncados y las entropías normalizadas dependen de N. Vale para CPU; en la DGX conviene usar 512
  o más.
- **P5. `load_prompts` coge párrafos consecutivos** (pocos artículos), lo que reduce la
  diversidad de la entropía de dataset. Valorar barajar con `runtime.seed`, como en
  `load_labeled_texts`.
- **P6. Curvatura.** Si se quiere comparar los valores absolutos con las figuras del paper,
  añadir una variante con `|cos|` y filas normalizadas (las de la referencia). La tendencia por
  capa debería ser parecida.
- **P7. Aumentos a nivel de token.** `replace` puede muestrear tokens especiales (EOS/padding
  de Pythia) y sustituir el BOS de Llama 3; la referencia aumenta el texto con NLPAug. Es una
  diferencia de método que ya estaba documentada en `augment.py`.
- **Tokens sumidero.** Centrar no neutraliza un token de norma enorme (el BOS de Llama 3 o el
  primer token): arrastra la media y todos los demás tokens quedan casi colineales. La
  referencia hace lo mismo, así que para replicar se mantiene. Si las curvas de Llama salen
  planas, probar a excluir el primer token.

## Gradientes y entrenamiento

| Componente | Qué se comprobó | Resultado | Referencia |
| --- | --- | --- | --- |
| Gradientes de GPT-NeoX, Llama y Mamba | Normas de Frobenius de Q y K en GPT-NeoX, reconstruidas desde el gradiente de la salida fusionada con bloques Q/K/V por cabeza. Pesos `q_proj` y `k_proj` de Llama. Filas B y C de `x_proj` en Mamba, después de las filas de Δ. | Las referencias independientes coinciden. El diagnóstico limpia los gradientes en `finally`. | #12 · [gradients.py](../src/layercollapse/gradients.py) · [test_gradients.py](../tests/test_gradients.py) |
| Padding en el diagnóstico | Se excluyen de la pérdida las transiciones causales que tocan padding. | La máscara booleana del llamador se conserva y llega intacta al forward. Regresión con padding izquierdo en GPT-NeoX. | [gradients.py](../src/layercollapse/gradients.py) · [test_gradients.py](../tests/test_gradients.py) |
| Pérdida de entrenamiento | Se retropropaga la pérdida LM menos λ por la suma de entropías de las capas elegidas. Se usa la representación de la última capa configurada en #36. | El log conserva la pérdida LM. El entrenamiento usa bloques completos y la monitorización excluye el padding. | #15, #36 · [train.py](../src/layercollapse/train.py) · [test_regularization.py](../tests/test_regularization.py) |
| Entropía diferenciable | Gram normalizada en float64, gradientes con espectro degenerado y rango bajo, escala y prompts vacíos. | Se reescala antes de calcular la norma. Valor y gradiente coinciden para escalas extremas. Los prompts sin tokens se excluyen de la media y un lote completamente enmascarado aporta cero. | [regularization.py](../src/layercollapse/regularization.py) · [test_regularization.py](../tests/test_regularization.py) |
| Parada temprana | Entropía media de capas fijas, mejora estricta con perplejidad admisible, paciencia y umbral estricto opcional. | El modo `auto` fija la capa de máxima compresión del paso 0 y registra su índice en el CSV. Se conserva el mejor checkpoint admisible. | #16 · [train.py](../src/layercollapse/train.py) · [test_train.py](../tests/test_train.py) |
| Scheduler, clipping y checkpoints | Warmup lineal y coseno. Clipping después de acumular micro-lotes y desescalar. El scheduler avanza tras pasos aceptados por GradScaler. | Un gradiente no finito sin GradScaler aborta antes de actualizar pesos. Los checkpoints programados están disponibles al publicar la evaluación y guardan estados coherentes de AdamW y del scheduler. | #14, #16 · [train.py](../src/layercollapse/train.py) · [test_train.py](../tests/test_train.py) |
| Configs DGX | Baseline, regularizador y parada temprana para Pythia-70M y Pythia-160M. | Seis configs CUDA/BF16 con 16 bloques efectivos por paso, rutas independientes y estimaciones de tiempo y VRAM. Carga validada en CPU. | #17 · [configs](../configs/) · [lanzador Slurm](../scripts/slurm/train_baseline.sh) · [test_train.py](../tests/test_train.py) |

Queda por medir en la DGX el consumo real y si el límite absoluto de perplejidad de 100
admite checkpoints de ambos modelos. Si ninguna evaluación cumple el límite, el mejor
paso queda vacío. En FP16, una actualización omitida agota un intento del presupuesto
aunque el scheduler conserve su posición. Un contrato de reanudación exacta requeriría
guardar también el estado del escalador, los generadores y el cursor de datos.

La equivalencia con secuencias sin padding se verificó con padding derecho en las tres
arquitecturas. El padding izquierdo de Mamba puede alterar su estado recurrente antes del
primer token real, aunque las transiciones con padding queden fuera de la pérdida.
