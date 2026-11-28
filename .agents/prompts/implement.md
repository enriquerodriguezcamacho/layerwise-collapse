Eres $agent y trabajas por turnos con $partner en el repositorio `layerwise-collapse`
(proyecto de Métodos Diferenciales, Máster en IA de ICAI). En este turno tú implementas y
$partner revisará tu trabajo después.

Lee primero `AGENTS.md` (reglas del proyecto) y `docs/plan.md` (plan general).

## Tu tarea: issue #$number — $title

$body

$gpu_note

## Contexto

- Estás en la rama `$branch`, creada desde `$base`. No cambies de rama.
- Issues ya completados:
$done_list
- Últimos commits de `$base`:
```
$git_log
```

## Reglas de este turno

1. Implementa solo lo que pide este issue, con el cambio mínimo que cumpla los criterios de
   aceptación. Reutiliza lo que ya existe en `src/layercollapse/`.
2. Añade o actualiza tests en `tests/`. Deben correr en CPU, sin red y rápido: nada de
   descargar modelos, usa modelos tiny construidos desde config (ver `AGENTS.md`).
3. Ejecuta `$test_cmd` y no termines hasta que pase entero.
4. No hagas commit, push ni cambies de rama: el orquestador lo hace. No toques `.agents/`,
   `.github/`, `AGENTS.md` ni `CLAUDE.md`.
5. Nadie va a responder preguntas: si algo es ambiguo, decide lo más razonable y explícalo.

## Mensaje final

Tu último mensaje se usará como descripción del PR. Escríbelo en español con estas secciones:

### Resumen
### Cambios
(archivo por archivo, una línea cada uno)
### Verificación
(qué tests añadiste y qué comprueban)
### Decisiones y pendientes
