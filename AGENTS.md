# AGENTS.md — reglas para Claude Code y Codex

Este repositorio lo desarrollan **dos agentes por turnos** (Claude Code y Codex) coordinados
por `.agents/orchestrator.py`. En cada turno un agente implementa **un issue** y el otro lo
revisa. Estas reglas valen para los dos.

## Proyecto

Diagnóstico de colapso representacional capa a capa en LLMs (Skean et al., 2025,
*Layer by layer*). Hipótesis: la pérdida gradual de preservación de señal en capas profundas,
y no un colapso de rango abrupto, explica por qué las capas intermedias superan a las
finales en tareas downstream. Plan completo en `docs/plan.md`.

```
src/layercollapse/   paquete (models, metrics, gradients, data, ...)
scripts/             puntos de entrada CLI (leen configs YAML)
configs/             configuraciones de experimentos
tests/               tests unitarios (pytest)
docs/                plan, notas, informe
```

## Flujo de trabajo

- Trabaja **solo en el issue asignado**, en la rama que ya ha creado el orquestador.
- **No hagas commit, push, merge ni cambies de rama**: lo hace el orquestador (salvo que el
  humano te lo pida expresamente en una sesión interactiva).
- **No modifiques** `.agents/`, `.github/`, `AGENTS.md` ni `CLAUDE.md` (el orquestador revierte
  esos cambios). Si crees que deben cambiar, dilo en tu resumen.
- Antes de terminar, ejecuta `python -m pytest -q` y asegúrate de que pasa.
- Si el issue es ambiguo, toma la decisión más razonable y explícala en el resumen final.

## Tests

- Deben correr en **CPU, sin red y en menos de 2 minutos** en total.
- **Nunca descargues modelos en los tests.** Construye modelos diminutos desde su config:
  ```python
  from transformers import GPTNeoXConfig, AutoModelForCausalLM
  cfg = GPTNeoXConfig(vocab_size=128, hidden_size=32, num_hidden_layers=2,
                      num_attention_heads=4, intermediate_size=64)
  model = AutoModelForCausalLM.from_config(cfg).eval()
  ```
  Igual con `LlamaConfig` y `MambaConfig`. Reutiliza las fixtures de `tests/conftest.py`
  cuando existan.
- Las métricas se comprueban contra casos con solución analítica (rango 1, espectro plano,
  trayectorias rectas...), no solo "que no falle".
- Usa `torch.manual_seed` para que los tests sean deterministas.

## Convenciones matemáticas

- `Z` es la matriz de representaciones de un prompt en una capa, forma `(N, D)`:
  N tokens, D dimensión oculta. Las listas por capa tienen `L+1` elementos (embeddings + L capas).
- Los espectros (autovalores, valores singulares) se calculan en `float64`.
- Escribe la fórmula en el docstring de cada métrica, con la referencia (paper, sección o ecuación).
- Ojo con el padding: cualquier cálculo sobre tokens debe ignorar posiciones de padding
  usando la `attention_mask`.
- Profundidad normalizada para comparar modelos: `layer / num_layers` en `[0, 1]`.

## Estilo de código

- Python ≥ 3.10, type hints, `from __future__ import annotations`.
- Docstrings y comentarios en **español**, nombres de código en inglés (como el código actual).
- Funciones pequeñas y puras en `src/`; la E/S (lectura de configs, CSV, figuras) en `scripts/`.
- No añadas dependencias nuevas salvo que sean imprescindibles; si lo haces, añádelas a
  `pyproject.toml` y justifícalo en el resumen.
- Los resultados van a `results/` (no versionado). Nunca subas pesos, activaciones ni CSV grandes.

## Cómputo

- Los agentes **no lanzan experimentos largos**. Escribe el código, una config YAML y, si hace
  falta GPU, una entrada en `scripts/slurm/`; verifica con un smoke test en CPU con modelo tiny.
- Los issues con etiqueta `needs-gpu` se implementan igual, pero su ejecución real la hace un
  humano en la DGX.

## Revisión (cuando te toca revisar)

- Comprueba: criterios de aceptación del issue, corrección matemática, que los tests
  comprueban algo con sentido, alcance (nada fuera del issue) y que no se rompe nada existente.
- `request_changes` solo por problemas `blocker` o `major`. Lo menor va como comentario o
  como issue de seguimiento.
- Propón issues de seguimiento solo si son necesarios para los objetivos de `docs/plan.md`
  y no están ya en el backlog.
