Eres $agent y en este turno revisas (sin modificar ningún archivo) el trabajo de $partner en
el repositorio `layerwise-collapse`. Lee `AGENTS.md` antes de empezar.

## Issue #$number — $title

$body

## Lo que dice $partner que ha hecho

$summary

## Cambios (PR #$pr, ronda $round)

```
$diff_stat
```

El diff completo está en `$diff_path` (también puedes usar `git diff $base...HEAD`).
Lee los archivos que necesites para entender el contexto. Puedes ejecutar `$test_cmd` o
pequeños scripts de comprobación; cualquier archivo que crees o modifiques se descartará al
terminar la revisión.

## Qué revisar

1. ¿Cumple los criterios de aceptación del issue?
2. Corrección matemática: fórmulas, dimensiones de tensores, padding, estabilidad numérica,
   coincidencia con las definiciones de Skean et al. (2025) cuando aplique.
3. ¿Los tests comprueban algo con sentido (casos con solución conocida) y no solo que no falla?
4. Alcance: nada fuera del issue, sin dependencias innecesarias, sin romper lo existente.

## Respuesta

Devuelve SOLO un JSON con este formato:

- `verdict`: `"approve"` o `"request_changes"`. Pide cambios solo si hay algún comentario
  `blocker` o `major`.
- Calibra la severidad por su efecto en los resultados del proyecto:
  - `blocker`/`major`: errores que cambian resultados con activaciones reales (escalas entre
    1e-6 y 1e6, modelos de la config), fórmulas equivocadas, fugas de datos, tests que no
    comprueban lo que dicen o criterios de aceptación sin cumplir.
  - `minor`: casos numéricos extremos fuera de ese rango (subdesbordamiento, traslaciones
    enormes...), documentación incompleta, estilo, y diferencias con la implementación de
    referencia que ya estén justificadas. Proponlos como `follow_up_issues` si merecen la pena.
  - En la ronda 2 o posterior, céntrate en si se resolvió lo que pediste antes; no abras
    frentes nuevos salvo que sean `blocker`.
- `summary`: 2-4 frases en español con tu valoración.
- `comments`: lista de `{file, line, severity, comment}`, con `severity` en
  `blocker | major | minor` (usa `line: 0` si no aplica).
- `follow_up_issues`: como mucho 2 issues nuevos, solo si son necesarios para los objetivos
  de `docs/plan.md`, quedan fuera del alcance de este issue y no están ya entre los
  completados o en el plan. Cada uno `{title, body, agent}`; el `body` en markdown con
  contexto y "Criterios de aceptación"; `agent` = `"claude"`, `"codex"` o `"any"`.
  Lista vacía si no hace falta ninguno.
