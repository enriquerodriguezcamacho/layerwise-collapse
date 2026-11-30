# Compresión de información capa a capa y preservación de señal como diagnóstico de colapso

Proyecto de *Métodos Diferenciales* (Máster en IA, ICAI). Autores: Enrique Rodríguez Camacho y
Bernardo Ordás Cernadas.

> **Estado del informe.** Este documento recoge los métodos implementados y los resultados
> preliminares en CPU con Pythia-70M (#42). Los resultados de los modelos grandes y de la fase
> de mitigación (baseline, regularizador y early stopping) los lanza Bernardo en la DGX (#17) y
> aparecen como huecos marcados con `> PENDIENTE (#17, GPU)`.

Convenciones de citas de código: `archivo.py::función` indica dónde está implementada cada
fórmula. Todos los números de las secciones 5–8 salen de `docs/resultados/pythia-70m/`; las tablas
se contrastan celda a celda con esos archivos en `tests/test_report.py`, y las cifras de la prosa
solo por pertenencia (ver el docstring de ese test).

## 1. Introducción e hipótesis

Skean et al. (2025) muestran que, en muchos LLMs, las representaciones de las capas intermedias
superan a las de la última capa en tareas downstream, y proponen un marco común de métricas de
calidad de representación (entropía matricial, curvatura, métricas de invarianza) que se evalúan
capa a capa.

**Hipótesis del proyecto.** La pérdida *gradual* de preservación de señal en las capas profundas,
y no un colapso de rango abrupto, es un colapso representacional progresivo que explica por qué
las capas intermedias superan a las finales.

Objetivos (ver `docs/plan.md`):

1. **Replicar** las métricas por capa en transformers (Pythia, Llama) y modelos de espacio de
   estados (Mamba).
2. **Diagnosticar** si la capa de máxima compresión coincide con el inicio del colapso de rango y
   con el desvanecimiento de los gradientes en las proyecciones *query*/*key*.
3. **Mitigar** la sobre-compresión con un regularizador de entropía por capa o con early stopping
   guiado por la métrica de compresión, sin empeorar la capa final.

## 2. Trabajo relacionado

- **Skean et al. (2025), *Layer by layer*.** Referencia principal. Define la entropía de prompt y
  de dataset como entropía matricial de Rényi de la Gram de las representaciones, la curvatura de
  la trayectoria de tokens y las métricas de invarianza a *augmentations* (InfoNCE, LiDAR, DiME).
  Observa que las capas intermedias comprimen más y rinden mejor en MTEB que las finales. Su
  implementación pública (`OFSkean/information_flow`) se usó como referencia en la auditoría
  (`docs/auditoria.md`).
- **Entropía matricial y rango efectivo.** Rango efectivo de Roy & Vetterli (2007), relacionado
  con la entropía matricial en el teorema 1 de Skean et al. (2025).
- **Curvatura.** Hosseini & Fedorenko (2023): las trayectorias de tokens se "enderezan" en capas
  intermedias.
- **Invarianza.** InfoNCE (Oord et al., 2018), LiDAR (Thilak et al., 2024) y DiME (Skean et al.,
  2023).
- **Colapso de rango y gradientes.** Dong et al. (2021) prueban que la atención pura pierde rango
  doblemente exponencialmente con la profundidad; Noci et al. (2022) relacionan ese colapso con el
  desvanecimiento de los gradientes de W_Q y W_K. El desvanecimiento de gradientes es
  multiplicativo con la profundidad (Bengio et al., 1994; Pascanu et al., 2013).
- **Probing lineal.** Alain & Bengio (2016).
- **Modelos.** Pythia y sus checkpoints intermedios (Biderman et al., 2023), Mamba (Gu & Dao,
  2023) y Llama 3 (Grattafiori et al., 2024).

## 3. Métodos

### 3.1 Notación y extracción

Para un prompt de N tokens, `Z_l ∈ R^{N×D}` es la matriz de representaciones de la capa `l`
(`l = 0` embeddings, `l = 1..L` bloques). La profundidad normalizada es `l / L ∈ [0, 1]`.
Se extraen las `L+1` matrices eliminando las posiciones de padding con la `attention_mask`
(`src/layercollapse/models.py::hidden_states`, `src/layercollapse/models.py::batched_hidden_states`).

**Capa L antes de la norma final (#36).** Hugging Face devuelve en `hidden_states[-1]` la salida
de la norma final (LayerNorm en Pythia, RMSNorm en Llama y Mamba), mientras que las capas
`1..L-1` son el residual sin normalizar. Para que la capa L sea comparable con las demás, por
defecto se captura con un *pre-hook* la entrada de la norma final
(`src/layercollapse/models.py::forward_with_hidden_states`, `model.final_layer: pre_norm`);
`post_norm` reproduce la convención antigua.

Todos los espectros se calculan en `float64`.

### 3.2 Entropía matricial de Rényi

`src/layercollapse/metrics.py::matrix_entropy` (autovalores en
`src/layercollapse/metrics.py::_normalized_gram_eigvals`). Con
`K = Z Zᵀ / tr(Z Zᵀ)` y sus autovalores `λ_i` (suman 1):

$$
S_\alpha(K) = \frac{1}{1-\alpha}\log\sum_i \lambda_i^\alpha \quad (\alpha \neq 1), \qquad
S_1(K) = -\sum_i \lambda_i \log \lambda_i ,
$$

normalizada por `log min(N, D)` para que esté en `[0, 1]`. Se usa la Gram más pequeña (`Z Zᵀ` o
`Zᵀ Z`), que tiene el mismo espectro no nulo. Para `α = 2` se conserva la ecuación 1 del
artículo, `S_2(K) = −log ‖K‖²_F`; la librería `repitl` que usa la referencia divide `‖K‖²_F`
por `m²` (`m = min(N, D)`), lo que suma `2 log m` antes de normalizar (#46). Los resultados de la
sección 5 usan `α = 1`, donde no hay diferencia.

### 3.3 Entropía de prompt

`src/layercollapse/metrics.py::prompt_entropy`, con el preprocesado de la referencia en
`src/layercollapse/metrics.py::center_and_normalize_rows`:

$$
\tilde z_i = z_i - \frac1N\sum_j z_j, \qquad \hat z_i = \frac{\tilde z_i}{\|\tilde z_i\|}, \qquad
H_{\text{prompt}}(Z) = \frac{S_\alpha\!\left(\hat Z \hat Z^\top / \operatorname{tr}(\hat Z \hat Z^\top)\right)}{\log \min(N, D)} .
$$

Sin centrar, la dirección media común de los residuales domina el espectro y la entropía sale
≈ 0 aunque los tokens sean distintos (#40). El centrado se calcula en coordenadas relativas a la
primera fila, que es matemáticamente igual pero preserva la invarianza a traslaciones grandes
(#46). Una fila nula tras centrar se deja a 0.

### 3.4 Rango efectivo, sin centrar y centrado

`src/layercollapse/metrics.py::effective_rank` (Roy & Vetterli, 2007). Con `σ_i` los valores
singulares de `Z`:

$$
\operatorname{erank}(Z) = \exp\!\Big(-\sum_i p_i \log p_i\Big), \qquad p_i = \frac{\sigma_i}{\sum_j \sigma_j} .
$$

- **Sin centrar** (`center=False`, por defecto y el que aparece en los resultados): detecta el
  colapso hacia una dirección común, pero una componente común grande lo reduce aunque los tokens
  sigan siendo diversos.
- **Centrado** (`center=True`): `erank(Z − 1 z̄ᵀ)` con `z̄ = (1/N) Σ_t z_t`, el rango de las
  desviaciones respecto a la media. Es la noción de colapso de rango de Dong et al. (2021)
  (el residuo `X − 1 xᵀ → 0`).

Vale 1 con colapso total y `min(N, D)` con espectro plano; un espectro nulo vale 1 por convención.

### 3.5 Curvatura

`src/layercollapse/metrics.py::curvature` (Hosseini & Fedorenko, 2023; Skean et al., 2025,
§3.2). Con `v_k = z_{k+1} − z_k`:

$$
c_k = \arccos\frac{\langle v_k, v_{k+1}\rangle}{\|v_k\|\,\|v_{k+1}\|}, \qquad
C(Z) = \frac{1}{N-2}\sum_{k=1}^{N-2} c_k \in [0, \pi] .
$$

Se usa el coseno con signo (la referencia usa `|cos|`) sobre la trayectoria sin normalizar; un
desplazamiento nulo cuenta como ángulo 0. Requiere `N ≥ 3`.

### 3.6 Entropía y rango de dataset

`src/layercollapse/metrics.py::dataset_entropy` y
`src/layercollapse/metrics.py::dataset_effective_rank`, llamadas por capa desde
`scripts/extract_metrics.py::dataset_metrics_per_layer`. Cada prompt se resume en la media de sus
tokens reales, `z̄_p = (1/N_p) Σ_t z_{p,t}`, y `R = [z̄_1; …; z̄_P] ∈ R^{P×D}`:

$$
H_{\text{dataset}} = \frac{S_\alpha\!\left(\hat R \hat R^\top/\operatorname{tr}(\hat R \hat R^\top)\right)}{\log\min(P, D)}, \qquad
\operatorname{erank}_{\text{dataset}} = \operatorname{erank}(R),
$$

con `R̂` = `R` centrada sobre los prompts y con filas normalizadas en L2 (el centrado es global,
no por lote como en la referencia). El rango de dataset se calcula sobre `R` sin centrar.

### 3.7 Métricas de invarianza

Cada prompt se perturba en `K` vistas a nivel de token (`src/layercollapse/augment.py::augment_batch`;
la referencia usa NLPAug sobre el texto), cada vista se resume en su media de tokens y, por vista,
se centran las medias sobre los prompts y se normalizan en L2
(`src/layercollapse/metrics.py::center_views`, aplicado en
`scripts/extract_metrics.py::augmentation_metrics_per_layer`). `views ∈ R^{P×K×D}`.

**InfoNCE** (`src/layercollapse/metrics.py::infonce`; Oord et al., 2018, ec. 4). Con
`s(u, v) = ⟨u, v⟩` entre vistas normalizadas y temperatura `τ`:

$$
\mathcal L_{ab} = -\frac1P\sum_i \log\frac{\exp(s(z_i^a, z_i^b)/\tau)}{\sum_j \exp(s(z_i^a, z_j^b)/\tau)},
$$

promediada sobre los `K(K−1)` pares ordenados `a ≠ b` (la referencia solo usa `L_12`). Menor
valor = más invarianza y más separación entre prompts; el colapso total da `log P`.

**LiDAR** (`src/layercollapse/metrics.py::lidar`; Thilak et al., 2024, ecs. 1–4). Clases =
prompts, muestras = vistas; `μ_i = (1/K) Σ_j z_ij`, `μ = (1/P) Σ_i μ_i`:

$$
\Sigma_b = \frac{1}{P-1}\sum_i (\mu_i-\mu)(\mu_i-\mu)^\top, \quad
\Sigma_w = \frac{1}{PK}\sum_{i,j}(z_{ij}-\mu_i)(z_{ij}-\mu_i)^\top + \delta I, \quad
\Sigma_{\text{lidar}} = \Sigma_w^{-1/2}\Sigma_b\Sigma_w^{-1/2},
$$

$$
\text{LiDAR} = \exp\!\Big(-\sum_k p_k\log p_k\Big), \qquad p_k = \frac{\lambda_k(\Sigma_{\text{lidar}})}{\sum_l \lambda_l},
$$

con `δ = 10⁻⁴`. Se descartan los autovalores `≤ 10⁻¹⁰ λ_max`. La referencia devuelve
`log(LiDAR)/min(log P, log D)`, así que los valores absolutos no son comparables.

**DiME** (`src/layercollapse/metrics.py::dime`; Skean et al., 2023, ec. 8). Con kernels coseno
`K^a` (P×P, diagonal 1) de cada vista, `S_α(A) = S_α(A / tr A)` y `Π` una permutación aleatoria
de prompts:

$$
\text{DiME}_{ab} = \mathbb E_\Pi\!\left[S_\alpha\!\left(K^a \odot \Pi K^b \Pi^\top\right)\right] - S_\alpha\!\left(K^a \odot K^b\right),
$$

con la esperanza estimada con 10 permutaciones de semilla fija y la media sobre los pares de
vistas. Mayor valor = las vistas emparejadas comparten más información. Se devuelve en nats, sin
normalizar.

### 3.8 Normas de gradiente en W_Q / W_K

`src/layercollapse/gradients.py::qk_grad_norms`, promediadas sobre lotes en
`scripts/grad_norms.py::run_grad_norms`. Con `L` la entropía cruzada causal del lote (las
transiciones que tocan padding se excluyen con etiqueta −100):

$$
\left\|\frac{\partial \mathcal L}{\partial W}\right\|_F = \Big(\sum_{ij}\Big(\frac{\partial \mathcal L}{\partial W_{ij}}\Big)^2\Big)^{1/2}, \qquad W \in \{W_Q^{(l)}, W_K^{(l)}\}, \ l = 1..L .
$$

En GPT-NeoX (Pythia) se separan los bloques Q y K de la proyección fusionada `query_key_value`
(agrupada por cabeza; `src/layercollapse/gradients.py::_projection_gradients`); en Llama se usan
`q_proj` y `k_proj`; en Mamba, por analogía, las filas `W_B` y `W_C` de `x_proj`.

### 3.9 Probing lineal

`src/layercollapse/probing.py::fit_logistic_regression` y
`src/layercollapse/probing.py::probe_layer`. Sobre la media de tokens de cada ejemplo,
estandarizada con la media y desviación del train, se ajusta una regresión logística multinomial:

$$
J(W, b) = \frac1P\sum_i -\log \operatorname{softmax}(x_i W + b)_{y_i} + \lambda_{L2}\|W\|_F^2 ,
$$

con L-BFGS en `float64`. `λ_L2` se elige por accuracy de validación en la rejilla
`{1e-4, 1e-3, 1e-2, 0.1, 1}`, se reentrena en train+validación y se mide la accuracy en test.
Todas las capas comparten la misma partición.

### 3.10 Definiciones del diagnóstico

`src/layercollapse/diagnosis.py`, combinadas por modelo en `scripts/diagnose.py::diagnose_model`.

- **Capa de máxima compresión** (`src/layercollapse/diagnosis.py::compression_layer`):
  `l_c = argmin_{l ∈ 1..L} H_prompt(Z_l)` (media sobre prompts; empate → la menos profunda).
- **Inicio de la caída** (`src/layercollapse/diagnosis.py::collapse_onset`): con
  `l* = argmax_l y_l`, `l_on = min{ l > l* : y_l ≤ (1 − drop) y_{l*} }` (o ninguno).
- **Concentración** (`src/layercollapse/diagnosis.py::drop_concentration`):

  $$
  c = \frac{\max_{l > l^*}(y_{l-1} - y_l)}{y_{l^*} - \min_{l \ge l^*} y_l} \in [0, 1],
  $$

  fracción de la caída total que ocurre en un solo bloque (escalón: 1; rampa de k capas: 1/k).
  Con `log=True` se aplica a `log y_l`.
- **Tipo de caída** (`src/layercollapse/diagnosis.py::collapse_profile`): `none` si no hay
  `l_on`, `abrupt` si `c ≥ 0.5` y `gradual` en otro caso.
- **Mejor capa de probing** (`src/layercollapse/diagnosis.py::best_probe_layer`):
  `l_p = argmax_l acc_l`; `probe_gap = acc_{l_p} − acc_L`.

`scripts/diagnose.py::diagnose_model` aplica el perfil al rango efectivo (escala lineal,
`drop = 0.1`) y a la norma conjunta de gradientes `g_l = sqrt(q_l² + k_l²)` (escala
logarítmica, `drop = 0.5`), ambos con umbral de abrupto 0.5.

### 3.11 Regularizador de entropía

`src/layercollapse/regularization.py::differentiable_matrix_entropy`,
`src/layercollapse/regularization.py::layer_entropy` y
`src/layercollapse/regularization.py::bottleneck_entropy`; se aplica en
`src/layercollapse/train.py::train`:

$$
\mathcal L = \mathcal L_{\text{LM}} - \lambda \sum_{l \in \mathcal L_b} \frac1B\sum_{b=1}^B \frac{S_\alpha(K_{l,b})}{\log\min(N, D)}, \qquad
K = Z_n Z_n^\top,\ Z_n = Z/\|Z\|_F ,
$$

con `S_2(K) = −log tr(K²)` en forma cerrada (por defecto) o `S_1` con `eigvalsh` (acotando
`λ_i ≥ 10⁻¹²` dentro del logaritmo). A diferencia de la entropía de prompt de la sección 3.3,
**aquí `Z` no se centra ni se normaliza por filas** (pendiente P1 de `docs/auditoria.md`).
`L_b` es una lista de capas o `auto`: la capa de máxima compresión medida en el paso 0.

### 3.12 Entrenamiento y criterio de early stopping

Entrenamiento continuado (`src/layercollapse/train.py::train`) con AdamW, recorte de la norma
del gradiente y el factor de learning rate de `src/layercollapse/train.py::lr_factor`
(W pasos de warmup, T pasos totales, `r = min_lr_ratio`):

$$
f(s) = s/W \ (s < W), \qquad f(s) = r + (1-r)\,\tfrac12\big(1 + \cos(\pi p)\big), \ p = \min\!\big(1, \tfrac{s-W}{T-W}\big)\ (s \ge W).
$$

La perplejidad de validación es `exp` de la entropía cruzada media por token
(`src/layercollapse/train.py::evaluate_loss`).

**Early stopping** (`src/layercollapse/train.py::EarlyStopping`). En cada evaluación t, con
`S̄_t` la entropía media de las capas monitorizadas (`auto` = capa de máxima compresión del paso 0;
entropía matricial sin preprocesar, como el regularizador). La monitorización, la selección
automática de capa (`auto`, tanto para el early stopping como para el regularizador) y el
early stopping usan el orden `metrics.alpha` a través de
`src/layercollapse/train.py::layer_metrics`, mientras que la pérdida regularizada usa
`entropy_regularization.alpha`: en las configuraciones de la fase 3 se monitoriza con α = 1 (valor
por defecto de `configs/default.yaml`) y se regulariza con α = 2.

- la evaluación es **admisible** si `PPL_t` es finita y `PPL_t ≤ PPL_max`;
- **mejora** si es admisible, `S̄_t` es finita y `S̄_t > S̄_best`; entonces se guarda el
  checkpoint y el contador vuelve a 0; si no, el contador aumenta en 1;
- se **para** si `S̄_t` es finita y `S̄_t < umbral` (opcional) o si el contador llega a
  `patience`.

El modelo elegido es el último checkpoint que mejoró: la máxima entropía del cuello de botella
entre los que cumplen el límite de perplejidad.

### 3.13 Verificación de las fórmulas

Que el informe cite una función no garantiza que la fórmula escrita sea la que implementa. La
correspondencia se verifica en tres sitios: (i) el docstring de cada función repite la fórmula y
su referencia (regla de `AGENTS.md`); (ii) los tests unitarios comparan la implementación con
casos de solución analítica, listados abajo; y (iii) la auditoría frente a la referencia
(`docs/auditoria.md`). `tests/test_report.py` solo comprueba que las citas de esta tabla existen;
la equivalencia entre la fórmula escrita en este informe y el código se revisó a mano.

| Fórmula | Implementación | Tests con solución analítica |
|---|---|---|
| Entropía matricial | `src/layercollapse/metrics.py::matrix_entropy` | `tests/test_metrics.py::test_rank_one_has_zero_entropy_and_unit_rank`, `tests/test_metrics.py::test_orthogonal_tokens_have_max_entropy`, `tests/test_metrics.py::test_matrix_entropy_is_scale_invariant` |
| Entropía de prompt | `src/layercollapse/metrics.py::prompt_entropy` | `tests/test_metrics.py::test_prompt_entropy_orthogonal_tokens_closed_form`, `tests/test_metrics.py::test_prompt_entropy_matches_spectral_formula_and_ignores_common_shift` |
| Rango efectivo | `src/layercollapse/metrics.py::effective_rank` | `tests/test_metrics.py::test_rank_one_has_zero_entropy_and_unit_rank`, `tests/test_metrics.py::test_effective_rank_flat_spectrum_is_scale_invariant`, `tests/test_metrics.py::test_effective_rank_centered_removes_common_direction` |
| Curvatura | `src/layercollapse/metrics.py::curvature` | `tests/test_metrics.py::test_straight_line_has_zero_curvature`, `tests/test_metrics.py::test_zigzag_curvature` |
| Entropía de dataset | `src/layercollapse/metrics.py::dataset_entropy` | `tests/test_metrics.py::test_identical_prompt_means_have_zero_dataset_entropy`, `tests/test_metrics.py::test_orthogonal_prompt_means_dataset_entropy`, `tests/test_metrics.py::test_dataset_entropy_ignores_common_mean_direction` |
| InfoNCE | `src/layercollapse/metrics.py::infonce` | `tests/test_invariance_metrics.py::test_infonce_identical_orthogonal_views_closed_form`, `tests/test_invariance_metrics.py::test_infonce_collapsed_is_log_p` |
| LiDAR | `src/layercollapse/metrics.py::lidar` | `tests/test_invariance_metrics.py::test_lidar_orthogonal_classes_isotropic_within`, `tests/test_invariance_metrics.py::test_lidar_anisotropic_within_uses_pk_divisor`, `tests/test_invariance_metrics.py::test_lidar_invariant_to_invertible_linear_map` |
| DiME | `src/layercollapse/metrics.py::dime` | `tests/test_invariance_metrics.py::test_dime_collapsed_is_zero`, `tests/test_invariance_metrics.py::test_dime_orthogonal_prompts_is_zero` |
| Gradientes Q/K | `src/layercollapse/gradients.py::qk_grad_norms` | `tests/test_gradients.py::test_gpt_neox_reconstructs_projection_gradients` |
| Diagnóstico | `src/layercollapse/diagnosis.py::drop_concentration`, `src/layercollapse/diagnosis.py::collapse_onset`, `src/layercollapse/diagnosis.py::collapse_profile`, `src/layercollapse/diagnosis.py::compression_layer` | `tests/test_diagnosis.py::test_step_is_abrupt_and_ramp_is_gradual`, `tests/test_diagnosis.py::test_linear_ramp_of_k_layers_has_concentration_one_over_k`, `tests/test_diagnosis.py::test_onset_is_searched_after_the_peak`, `tests/test_diagnosis.py::test_compression_layer_skips_embeddings_and_prefers_shallow_ties` |
| Regularizador | `src/layercollapse/regularization.py::differentiable_matrix_entropy` | `tests/test_regularization.py::test_value_matches_matrix_entropy`, `tests/test_regularization.py::test_gradient_matches_finite_differences` |
| Learning rate | `src/layercollapse/train.py::lr_factor` | `tests/test_train.py::test_lr_factor_warmup_and_cosine` |
| Early stopping | `src/layercollapse/train.py::EarlyStopping` | `tests/test_train.py::test_early_stopping_patience_and_perplexity`, `tests/test_train.py::test_early_stopping_threshold_is_strict` |

## 4. Configuración experimental

### 4.1 Resultados preliminares en CPU (#42)

Detalles completos en `docs/resultados/pythia-70m/README.md`.

- **Modelo**: `EleutherAI/pythia-70m`, revisión final, `float32`, CPU; 6 capas, D = 512; capa L
  medida antes de la norma final (`pre_norm`).
- **Métricas y gradientes** (`configs/preliminary/pythia-70m.yaml`): 512 párrafos de
  `Salesforce/wikitext` (`wikitext-103-raw-v1`, `validation`, ≥ 200 caracteres), truncados a
  128 tokens. Entropía con α = 1. Invarianza: 2 vistas por prompt con sustitución de tokens
  (p = 0.1), τ = 0.1.
- **Probing** (`configs/preliminary/pythia-70m-probe.yaml`): 8000 frases de SST-2 (GLUE, split
  `train`) en 60/20/20, 1600 ejemplos de test.
- **Semilla** 0 en todos los pasos. Tiempo total en CPU ≈ 9 min 24 s.

### 4.2 Experimentos en GPU (#17)

- **Fase 1 a escala**: Pythia-1.4B/2.8B y Llama 3 8B (`configs/models/`, `scripts/slurm/sweep.sh`,
  `docs/dgx.md`), y Pythia-160M/410M y Mamba-130M/370M.
- **Evolución durante el preentrenamiento**: checkpoints intermedios de Pythia-160M
  (`configs/training_dynamics/pythia-160m.yaml`, `scripts/training_dynamics.py`).
- **Fase 3**: entrenamiento continuado de Pythia-70M y 160M en wikitext-103 (2000 pasos de 16
  bloques de 512 tokens, BF16): baseline (`configs/train_baseline*.yaml`), regularizador con
  λ = 0.1, α = 2 y `layers: auto` (`configs/train_entropy_reg*.yaml`) y early stopping con
  `PPL_max = 100` y paciencia 3 (`configs/train_early_stopping*.yaml`).

## 5. Resultados

### 5.1 Métricas por capa en Pythia-70M

Media sobre 512 prompts (`docs/resultados/pythia-70m/metricas_por_capa.md`):

| capa | prof. | H_prompt | erank | curvatura | H_dataset | erank_dataset | InfoNCE | LiDAR | DiME |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.8364 | 71.11 | 2.102 | 0.7685 | 255.7 | 0.2241 | 168.6 | 0.09647 |
| 1 | 0.1667 | 0.8175 | 77.32 | 2.063 | 0.6407 | 123.1 | 0.5355 | 136.3 | 0.2019 |
| 2 | 0.3333 | 0.8368 | 80.25 | 2.019 | 0.6589 | 135 | 0.4593 | 122.1 | 0.1996 |
| 3 | 0.5 | 0.8189 | 64.22 | 1.958 | 0.5967 | 112.6 | 0.7285 | 107.5 | 0.2155 |
| 4 | 0.6667 | 0.7994 | 61.84 | 1.987 | 0.6261 | 132.4 | 0.685 | 109.8 | 0.2246 |
| 5 | 0.8333 | 0.8092 | 71.77 | 1.997 | 0.6431 | 151 | 0.6955 | 105.5 | 0.2607 |
| 6 | 1 | 0.6583 | 28.55 | 1.954 | 0.6261 | 34.46 | 1.111 | 122.3 | 0.2614 |

La dispersión entre prompts está en `docs/resultados/pythia-70m/dispersion_por_capa.md`; el
error estándar de la media es pequeño frente a las diferencias entre capas (p. ej., 0.6859 para
el rango efectivo de la capa 2 y 0.2617 para el de la capa 6).

| | |
|---|---|
| ![Entropía de prompt](resultados/pythia-70m/figuras/prompt_entropy.png) | ![Rango efectivo](resultados/pythia-70m/figuras/effective_rank.png) |
| ![Entropía de dataset](resultados/pythia-70m/figuras/dataset_entropy.png) | ![Curvatura](resultados/pythia-70m/figuras/curvature.png) |
| ![InfoNCE](resultados/pythia-70m/figuras/infonce.png) | ![DiME](resultados/pythia-70m/figuras/dime.png) |

*Métricas frente a la profundidad normalizada (banda = ±1 desviación típica entre prompts; línea
discontinua = accuracy de probing).*

### 5.2 Probing lineal (SST-2)

`docs/resultados/pythia-70m/probing_por_capa.md`:

| capa | prof. | acc. test | acc. val. | λ_L2 |
|---|---|---|---|---|
| 0 | 0 | 0.7725 | 0.78 | 0.1 |
| 1 | 0.1667 | 0.7875 | 0.7794 | 0.01 |
| 2 | 0.3333 | 0.7825 | 0.7894 | 0.01 |
| 3 | 0.5 | 0.7756 | 0.7844 | 0.1 |
| 4 | 0.6667 | 0.7781 | 0.7856 | 0.1 |
| 5 | 0.8333 | 0.7731 | 0.7844 | 0.1 |
| 6 | 1 | 0.7725 | 0.7675 | 0.01 |

### 5.3 Gradientes en W_Q / W_K

`docs/resultados/pythia-70m/gradientes_por_capa.md`:

| capa | prof. | ‖∂L/∂W_Q‖_F | ‖∂L/∂W_K‖_F |
|---|---|---|---|
| 1 | 0.1667 | 0.7366 | 1.15 |
| 2 | 0.3333 | 0.553 | 0.7633 |
| 3 | 0.5 | 0.4508 | 0.6489 |
| 4 | 0.6667 | 0.5932 | 5.467 |
| 5 | 0.8333 | 0.3539 | 18.9 |
| 6 | 1 | 0.6148 | 25.35 |

### 5.4 Diagnóstico

`docs/resultados/pythia-70m/diagnostico.md` (salida de `scripts/diagnose.py`):

| magnitud | Pythia-70M |
|---|---|
| capa de máxima compresión (profundidad) | 6 (1.000) |
| pico del rango efectivo | capa 2 |
| inicio del colapso de rango (profundidad) | capa 3 (0.500) |
| concentración / tipo | 0.836 / abrupt |
| pico de la norma de gradientes / tipo | capa 6 / none |
| mejor capa de probing (profundidad) | 1 (0.167) |
| accuracy mejor capa / capa final / diferencia | 0.787 / 0.772 / 0.015 |

### 5.5 Modelos grandes y evolución durante el entrenamiento

> PENDIENTE (#17, GPU): tablas y figuras de métricas por capa de Pythia-160M/410M/1.4B/2.8B,
> Mamba-130M/370M y Llama 3 8B frente a la profundidad normalizada, con su diagnóstico.

> PENDIENTE (#17, GPU): evolución de las métricas a lo largo de los checkpoints de Pythia-160M.

> PENDIENTE (#17, GPU): probing por capa en los modelos grandes.

### 5.6 Mitigación: baseline, regularizador y early stopping

> PENDIENTE (#17, GPU): perplejidad de validación y entropía del cuello de botella a lo largo
> del entrenamiento para baseline, regularizador (λ = 0.1) y early stopping, en Pythia-70M y
> Pythia-160M.

> PENDIENTE (#17, GPU): accuracy de probing de la capa final y de la mejor capa intermedia de
> cada variante frente al baseline (último objetivo de la fase 3).

## 6. Discusión

**Qué apoyan los datos preliminares.**

- Hay una pérdida moderada y no monótona de diversidad en los bloques intermedios: el rango
  efectivo sube hasta la capa 2 (80,3), baja en las capas 3–4 (64,2 y 61,8) y se recupera en la 5
  (71,8); LiDAR baja de 168,6 a 105,5 entre las capas 0 y 5, y la pérdida InfoNCE sube de 0,22 a
  0,70. Las métricas de invarianza se degradan, por tanto, de forma bastante continua con la
  profundidad.
- La entropía de dataset cae sobre todo en el primer bloque (0,77 → 0,64) y después se mueve entre
  0,60 y 0,66, sin una tendencia clara.

**Qué no apoyan.**

- *Caída gradual frente a abrupta.* La caída más grande con diferencia está en el último bloque
  (capa 5 → 6): el rango efectivo pasa de 71,8 a 28,6, la entropía de prompt de 0,81 a 0,66 y el
  rango de dataset de 151 a 34. El diagnóstico la clasifica como abrupta (concentración 0,84) y
  sitúa la máxima compresión en la última capa (profundidad 1,0), no en una intermedia como en
  Skean et al. (2025). En este modelo los datos **no apoyan con claridad la versión gradual** de
  la hipótesis.
- *Gradientes de Q/K.* No hay desvanecimiento con la profundidad: `‖∂L/∂W_K‖` crece de 0,65
  (capa 3) a 25,3 (capa 6) y `‖∂L/∂W_Q‖` oscila entre 0,35 y 0,74 sin tendencia, de modo que la
  norma conjunta es máxima en la última capa (`grad_kind = none`). Es lo esperable en un
  transformer pre-LN, donde las capas cercanas a la salida reciben los gradientes mayores. La
  norma conjunta está dominada por K, así que puede ocultar una tendencia de Q (ver #37 abajo).
- *Mejor capa intermedia.* La mejor capa en test es la 1 (78,8 %) y en validación la 2 (78,9 %),
  frente al 77,3 % de la última: una diferencia de 1,5 puntos, que aquí se da solo como estimación
  descriptiva. Su significación no se puede evaluar con estos datos: las dos capas se miden sobre
  los mismos 1600 ejemplos de test, así que el error de la diferencia depende de cuántos ejemplos
  acierta solo una de ellas, y las tablas solo guardan accuracies marginales. Además, la "mejor
  capa" se elige mirando el test, lo que sesga la diferencia al alza. Hace falta un análisis
  pareado (p. ej., McNemar o bootstrap pareado sobre las predicciones por ejemplo) que tenga en
  cuenta esa selección. Los embeddings ya dan 77,3 %: SST-2 con media de tokens es casi léxica.

**Efecto de la norma final en la capa L (#36).** Medir la capa L después de la norma final, como
hace por defecto Hugging Face, mezcla dos operaciones distintas: la LayerNorm re-centra y
re-escala cada token y su sesgo β suma el mismo vector a todos los tokens. Ese vector común es
una dirección dominante para el rango efectivo sin centrar, que puede "colapsar" en la capa L por
un artefacto de la normalización y no por la dinámica del residual. Por eso los resultados se
miden antes de la norma (`pre_norm`). Aun así, la caída en el último bloque persiste: rango
efectivo 71,8 → 28,6 y entropía de prompt (que ya centra los tokens) 0,81 → 0,66. Una explicación
posible, no comprobada aquí, son las activaciones de gran magnitud en pocas dimensiones del
residual final de Pythia (Sun et al., 2024), que concentran el espectro.

> PENDIENTE (#17, GPU): comparación cuantitativa `pre_norm` frente a `post_norm` en la capa L
> (no está en `docs/resultados/`).

**Efecto del centrado en el rango (#37, otro experimento).** El rango efectivo de los resultados
es el *sin centrar*, medido sobre el residual de la capa L **antes** de la norma final
(`pre_norm`, #36). La ampliación del diagnóstico de Bernardo (#37, rama
`bernardo/issue-13-followup`, aún no integrada en `main`) añade el rango centrado
`erank(Z − 1 z̄ᵀ)` como métrica por defecto del diagnóstico, analiza Q y K por separado y mide el
inicio respecto al máximo acumulado para detectar valles que se recuperan. Pero su análisis de
Pythia-70M es un experimento **distinto** del de la sección 5: extrae `out.hidden_states`
directamente, así que su capa L es la salida de la LayerNorm final (`post_norm`), y atribuye la
caída final del rango sin centrar al sesgo de esa norma, que suma el mismo vector a todos los
tokens. En esa extracción, el rango centrado no cae en la última capa, su mínimo está en un
bloque intermedio y `‖∂L/∂W_Q‖` y `‖∂L/∂W_K‖` evolucionan en sentidos opuestos. Ese resultado
muestra el efecto de centrar en la convención `post_norm`; **no** dice si el rango centrado cae
en la capa L con las activaciones `pre_norm` de la sección 5, donde el sesgo de la norma ya no
interviene y el rango sin centrar sigue cayendo de 71,8 a 28,6. El contraste centrado/sin centrar
sobre las mismas activaciones `pre_norm` de #42 está pendiente.

> PENDIENTE (#37): rango centrado por capa y diagnóstico con Q y K por separado sobre las
> activaciones `pre_norm` de #42, exportados a `docs/resultados/`.

**Entropía de prompt y rango efectivo miden cosas distintas.** La entropía de prompt usa los
valores singulares al cuadrado de `Z` *centrada y normalizada por filas*; el rango efectivo de la
sección 5 usa los valores singulares de la `Z` *original*. Sumar el mismo vector a todos los
tokens deja fija la entropía de prompt y puede llevar el rango sin centrar hacia 1, así que sus
mínimos no tienen por qué coincidir. En Pythia-70M, de hecho, la capa de máxima compresión (6) no
coincide con el inicio del colapso de rango (3), aunque ambas métricas tienen su mayor caída en
el último bloque.

## 7. Limitaciones

- **Un solo modelo pequeño** (6 capas), un checkpoint, una semilla, un dataset de prompts y una
  tarea de probing. Con 6 bloques la clasificación gradual/abrupta depende de un único bloque y de
  los umbrales (`drop`, `abrupt_threshold`).
- **Sin barras de error** para las métricas de dataset e invarianza (un valor por capa) ni prueba
  pareada para el probing (p. ej., McNemar): `probe_per_layer.csv` no guarda las predicciones por
  ejemplo, que serían necesarias para comparar dos capas.
- **Probing con SST-2**: el split `train` de GLUE contiene subfrases de los mismos árboles, así que
  una partición al azar puede filtrar fragmentos entre train y test (P2 de `docs/auditoria.md`).
- **Diferencias con la referencia** (documentadas en los docstrings y en `docs/auditoria.md`):
  aumentos a nivel de token, curvatura con coseno con signo, InfoNCE simétrica, LiDAR y DiME sin
  normalizar, centrado global en la entropía de dataset y `max_length` de 128 tokens frente a 2048.
  Las tendencias son comparables con Skean et al. (2025); los valores absolutos, no siempre.
- **Regularizador y early stopping sobre la entropía sin centrar** (P1 de `docs/auditoria.md`),
  distinta de la entropía de prompt de la fase 1.
- **Tokens sumidero**: centrar no neutraliza un token de norma enorme (BOS de Llama 3); puede
  aplanar las curvas de Llama.

## 8. Conclusiones

- Está implementado y probado (con casos de solución analítica) todo el pipeline de las tres
  fases: métricas por capa, invarianza, probing, gradientes Q/K, diagnóstico, regularizador y
  early stopping, con una auditoría frente a la implementación de referencia.
- En Pythia-70M, la diversidad de las representaciones se reduce de forma moderada en los bloques
  intermedios, pero la mayor caída de rango y entropía ocurre en el último bloque y es abrupta
  (concentración 0,84). No hay desvanecimiento de gradientes en W_Q/W_K con la profundidad. La
  mejor capa de probing supera a la final en 1,5 puntos, una estimación descriptiva cuya
  significación queda pendiente de un análisis pareado que tenga en cuenta la selección de la
  mejor capa.
- Con estos datos, la hipótesis de colapso gradual **ni se confirma ni se descarta**: depende de
  cómo se comporte el rango centrado sobre las mismas activaciones `pre_norm` (#37) y de si el
  patrón se mantiene en modelos más profundos.

> PENDIENTE (#17, GPU): conclusiones sobre los modelos grandes y sobre si el regularizador o el
> early stopping mejoran la capa final frente al baseline.

## 9. Uso de herramientas de IA

La asignatura exige declarar el uso de herramientas de IA. Este proyecto se ha desarrollado con
dos agentes de programación, **Claude Code** (Anthropic) y **Codex** (OpenAI), de esta forma:

- **Planificación y decisiones (humanos).** Enrique Rodríguez Camacho y Bernardo Ordás Cernadas
  definieron el plan (`docs/plan.md`) y los issues, decidieron las opciones
  de diseño (p. ej., medir la capa L antes de la norma final, el preprocesado de la referencia,
  los umbrales del diagnóstico) y revisaron los resultados.
- **Implementación por turnos (agentes).** La mayoría de issues los implementaron Claude Code y
  Codex por turnos, coordinados por el orquestador de `.agents/` (`.agents/orchestrator.py`): en
  cada turno un agente implementa un issue en su rama y el otro revisa el PR (hasta 3 rondas de
  revisión) antes del merge. Las reglas comunes están en `AGENTS.md`. El orquestador lo escribió
  Enrique con ayuda de Claude Code.
- **Trabajo de Bernardo con Claude Code.** El diagnóstico (#13), su ampliación (#37), el análisis
  del problema de la norma final (#36) y los experimentos en GPU (#17).

**Fuentes del reparto por issue.** Para los issues que pasaron por el orquestador, la tabla se ha
contrastado con cuatro registros locales independientes, que coinciden en todas las filas:

1. la línea `=== Issue #N «…»: implementa X, revisa Y` y el `PR #M abierto` del registro del
   orquestador (`.agents/runs/noche.log`). Es la misma variable `agent` con la que el orquestador,
   en ese mismo paso, pone la etiqueta `agent:X` al issue y al PR y escribe «Implementado por X,
   revisado por Y» en la descripción del PR (`.agents/orchestrator.py`, función que procesa un
   issue);
2. el agente que de verdad se ejecutó en cada fase, según el fichero que dejó en
   `.agents/runs/issue-N/`: `1-implement/claude.json` o `codex.log` para la implementación, y lo
   mismo en `3-review-*/` para la revisión;
3. las líneas `Implementado-por` / `Revisado-por` del commit de `main` (o del de la rama, en #18);
4. el nombre de la rama `agent/<agente>/issue-N`.

**Contraste con GitHub.** El 30 de noviembre de 2026 se contrastó la tabla con los metadatos
de GitHub obtenidos por su API (`gh api`): para cada issue, sus etiquetas `agent:*` y sus
asignados; para cada PR, sus etiquetas `agent:*`, la línea «Implementado por X, revisado por Y»
de su descripción, la rama de origen, el `Closes #N` y su autor. Coinciden en todas las filas,
sin discrepancias:

- Los 20 issues que pasaron por el orquestador tienen la etiqueta `agent:<implementador>`, igual
  que su PR, cuya descripción y rama (`agent/<implementador>/issue-N`) nombran al mismo agente.
- #13 y #17 están asignados a Bernardo (`berordas`), y los PRs #34, #35 y #37 son suyos.
- Los PRs del orquestador (#1, #26, #29, #38, #47) no tienen etiqueta `agent:*` ni cierran
  ningún issue. Aparecen con Enrique como autor porque se abrieron con su cuenta.

Las filas «Bernardo + Claude Code» no pasaron por el orquestador: que se usara Claude Code
consta en las descripciones de esos PRs y en las líneas `Co-Authored-By` de sus commits.

**#18 y el PR #50.** Los cuatro registros coinciden: implementa Claude Code y revisa Codex
(`implementa claude, revisa codex` y `PR #50 abierto` en el registro; `1-implement/claude.json` y
`3-review-{1,2}/codex.log`; commit `5640ae7`; rama `agent/claude/issue-18`). La aparente
inversión de papeles viene de la plantilla de revisión del orquestador. `prompts/review.md`
empieza con «Eres `$agent` y en este turno revisas el trabajo de `$partner`», pero se rellena con
`agent` = implementador y `partner` = revisor. Por eso, en **todas** las revisiones (no solo en
#18), el texto del encargo nombra al revisor con el nombre del implementador, aunque quien se
ejecuta es el revisor correcto: en #18, el encargo de revisión dice «Eres claude», pero el
fichero de la ronda es `codex.log`. Es una errata del texto del encargo, corregida después en el orquestador, y no cambia quién
hizo cada cosa.

«—» indica que el issue no pasó por la revisión cruzada de agentes del orquestador:

| Issue | Tema | PR | Implementa | Revisa |
|---|---|---|---|---|
| #2 | Fixtures de modelos tiny y tests de extracción | #19 | Claude Code | Codex |
| #3 | Extracción por lotes con padding enmascarado | #20 | Codex | Claude Code |
| #4 | Entropía de dataset y profundidad normalizada | #21 | Claude Code | Codex |
| #5 | Augmentations de texto | #22 | Codex | Claude Code |
| #6 | InfoNCE, LiDAR y DiME por capa | #23 | Claude Code | Codex |
| #7 | Configs por modelo y barrido multi-modelo | #24 | Codex | Claude Code |
| #8 | Preparación de la DGX (Pythia-1.4B/2.8B, Llama 3 8B) | #27 | Codex | Claude Code |
| #9 | Evolución con los checkpoints de Pythia | #28 | Claude Code | Codex |
| #10 | Probing lineal por capa | #25 | Claude Code | Codex |
| #11 | Figuras frente a la profundidad normalizada | #30 | Codex | Claude Code |
| #12 | Normas de gradiente en W_Q / W_K | #31 | Codex | Claude Code |
| #13 | Diagnóstico | #34 | Bernardo + Claude Code | — |
| #14 | Baseline de entrenamiento continuado | #32 | Claude Code | Codex |
| #15 | Regularizador de entropía | #39 | Claude Code | Codex |
| #16 | Early stopping guiado por la compresión | #33 | Codex | Claude Code |
| #35 | Ids de datasets con organización | — | Bernardo + Claude Code | — |
| #36 | Capa L antes de la norma final (análisis de Bernardo) | #43 | Codex | Claude Code |
| #37 | Ampliación del diagnóstico (en curso) | — | Bernardo + Claude Code | — |
| #40 | Auditoría: extracción, datos y métricas | #44 | Claude Code | Codex |
| #41 | Auditoría: gradientes, entrenamiento, regularizador | #45 | Codex | Claude Code |
| #42 | Resultados preliminares en CPU (Pythia-70M) | #48 | Claude Code | Codex |
| #46 | Auditoría (seguimiento): repitl en α = 2, traslaciones | #49 | Codex | Claude Code |
| #18 | Este informe y el README | #50 | Claude Code | Codex |
| #17 | Experimentos en GPU (DGX) | — | Bernardo + Claude Code | pendiente |

Los cambios del orquestador (#1, #26, #29, #38, #47) los hizo Enrique con Claude Code. Los
agentes no lanzaron experimentos largos: los resultados de #42 se obtuvieron en CPU con el
pipeline del repositorio y los de #17 los ejecuta un humano en la DGX. El texto de este informe lo
redactó Claude Code a partir del código y de `docs/resultados/`, y lo revisan Codex y los autores.

## 10. Referencias

- Alain, G., & Bengio, Y. (2016). *Understanding intermediate layers using linear classifier probes.* arXiv:1610.01644.
- Bengio, Y., Simard, P., & Frasconi, P. (1994). *Learning long-term dependencies with gradient descent is difficult.* IEEE Transactions on Neural Networks, 5(2).
- Biderman, S., et al. (2023). *Pythia: A suite for analyzing large language models across training and scaling.* ICML 2023.
- Dong, Y., Cordonnier, J.-B., & Loukas, A. (2021). *Attention is not all you need: Pure attention loses rank doubly exponentially with depth.* ICML 2021.
- Grattafiori, A., et al. (2024). *The Llama 3 herd of models.* arXiv:2407.21783.
- Gu, A., & Dao, T. (2023). *Mamba: Linear-time sequence modeling with selective state spaces.* arXiv:2312.00752.
- Hosseini, E. A., & Fedorenko, E. (2023). *Large language models implicitly learn to straighten neural sentence trajectories to construct a predictive representation of natural language.* NeurIPS 2023.
- Loshchilov, I., & Hutter, F. (2017). *SGDR: Stochastic gradient descent with warm restarts.* ICLR 2017.
- Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2017). *Pointer sentinel mixture models.* ICLR 2017 (wikitext).
- Noci, L., et al. (2022). *Signal propagation in transformers: Theoretical perspectives and the role of rank collapse.* NeurIPS 2022.
- Oord, A. van den, Li, Y., & Vinyals, O. (2018). *Representation learning with contrastive predictive coding.* arXiv:1807.03748.
- Pascanu, R., Mikolov, T., & Bengio, Y. (2013). *On the difficulty of training recurrent neural networks.* ICML 2013.
- Roy, O., & Vetterli, M. (2007). *The effective rank: A measure of effective dimensionality.* EUSIPCO 2007.
- Skean, O., Osorio, J. K. H., Brockmeier, A. J., & Sanchez Giraldo, L. G. (2023). *DiME: Maximizing mutual information by a difference of matrix-based entropies.* arXiv:2301.08164.
- Skean, O., Arefin, M. R., Zhao, D., Patel, N., Naghiyev, J., LeCun, Y., & Shwartz-Ziv, R. (2025). *Layer by layer: Uncovering hidden representations in language models.* ICML 2025.
- Socher, R., et al. (2013). *Recursive deep models for semantic compositionality over a sentiment treebank.* EMNLP 2013 (SST-2); Wang, A., et al. (2019). *GLUE.* ICLR 2019.
- Sun, M., Chen, X., Kolter, J. Z., & Liu, Z. (2024). *Massive activations in large language models.* COLM 2024.
- Thilak, V., et al. (2024). *LiDAR: Sensing linear probing performance in joint embedding SSL architectures.* ICLR 2024.
