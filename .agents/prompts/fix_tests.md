Eres $agent. Sigues en la rama `$branch` trabajando en el issue #$number — $title.

Tras tu implementación, `$test_cmd` falla. Esta es la salida (final):

```
$test_log
```

Arregla la causa (en el código o en el test, según dónde esté el error; no borres ni
debilites tests para que pasen). Vuelve a ejecutar `$test_cmd` hasta que pase.
No hagas commit ni cambies de rama.

Termina con el mensaje final completo para el PR (secciones Resumen, Cambios, Verificación,
Decisiones y pendientes), describiendo el estado final del trabajo, no solo el arreglo.
