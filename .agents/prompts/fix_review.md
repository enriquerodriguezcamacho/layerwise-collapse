Eres $agent. Sigues en la rama `$branch` con el issue #$number — $title (PR #$pr).

$partner ha revisado tu PR y pide cambios:

```json
$review
```

Resuelve todos los comentarios `blocker` y `major`. Los `minor` aplícalos si son baratos.
Si no estás de acuerdo con alguno, no lo apliques y justifícalo en tu mensaje final.
Ejecuta `$test_cmd` hasta que pase. No hagas commit ni cambies de rama.

Termina con el mensaje final completo para el PR (secciones Resumen, Cambios, Verificación,
Decisiones y pendientes), añadiendo una sección "Respuesta a la revisión".
