# Plan de trabajo

`[x]` = implementado y ejecutado; `[ ]` = pendiente, con el estado entre paréntesis.
Resultados en [`docs/report.md`](report.md).

## Fase 1 — Replicación (sin entrenamiento, solo inferencia)
- [ ] Métricas por capa en Pythia-70M/160M/410M y Mamba-130M/370M (en local)
  (código hecho en #2–#7 y #11; ejecutado Pythia-70M en #42; faltan 160M/410M y Mamba)
- [ ] Escalar a Pythia-1.4B/2.8B y Llama 3 8B (DGX) (preparado en #8; ejecución en #17)
- [ ] Evolución durante el entrenamiento usando los checkpoints intermedios de Pythia
  (código hecho en #9; ejecución en #17)
- [x] Rendimiento downstream por capa (probing lineal / tareas tipo MTEB)
  (probing lineal en #10; ejecutado con SST-2 en Pythia-70M en #42; modelos grandes en #17)

## Fase 2 — Diagnóstico (forward + backward, sin actualizar pesos)
- [x] Normas de gradiente en W_Q / W_K por capa (#12; ejecutado en Pythia-70M en #42)
- [x] Localizar la capa de máxima compresión y comparar con el inicio del colapso de rango
  (#13; ejecutado en Pythia-70M en #42; ampliación con rango centrado y Q/K por separado en #37)

## Fase 3 — Mitigación (requiere entrenar)
- [ ] Baseline: fine-tuning / preentrenamiento continuado de un modelo pequeño
  (código hecho en #14; ejecución en #17)
- [ ] Regularizador de entropía por capa en el cuello de botella (código hecho en #15; ejecución en #17)
- [ ] Early stopping guiado por la métrica de compresión (código hecho en #16; ejecución en #17)
- [ ] Comparar rendimiento de la capa final frente al baseline (#17)

## Transversal
- [x] Capa L medida antes de la norma final (#36)
- [x] Auditoría frente a la implementación de referencia (#40, #41, #46; `docs/auditoria.md`)
- [x] Informe y README con los resultados disponibles (#18; huecos de #17 marcados como pendientes)

## Notas
