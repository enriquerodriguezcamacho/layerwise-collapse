# Plan de trabajo

`[x]` = implementado y ejecutado; `[ ]` = implementado, ejecución como trabajo futuro.
Resultados finales en el paper, [`docs/paper/paper.pdf`](paper/paper.pdf).

## Fase 1 — Replicación (sin entrenamiento, solo inferencia)
- [x] Métricas por capa en Pythia-70M y Pythia-160M en CPU (#2–#7, #11; resultados en #42 y #52)
- [ ] Pythia-410M y Mamba-130M/370M (configs listas en `configs/models/`)
- [ ] Escalar a Pythia-1.4B/2.8B y Llama 3 8B en GPU (preparado en #8)
- [ ] Evolución durante el entrenamiento usando los checkpoints intermedios de Pythia
  (código hecho en #9)
- [x] Rendimiento downstream por capa (probing lineal / tareas tipo MTEB)
  (probing lineal en #10; SST-2 en Pythia-70M y Pythia-160M)

## Fase 2 — Diagnóstico (forward + backward, sin actualizar pesos)
- [x] Normas de gradiente en W_Q / W_K por capa (#12; Pythia-70M y Pythia-160M)
- [x] Localizar la capa de máxima compresión y comparar con el inicio del colapso de rango
  (#13; Pythia-70M y Pythia-160M, con rango centrado y sin centrar)

## Fase 3 — Mitigación (requiere entrenar)
- [x] Baseline: preentrenamiento continuado de Pythia-70M (#14; versión reducida en CPU)
- [x] Regularizador de entropía por capa en el cuello de botella (#15; λ = 0,1 y λ = 10, versión reducida)
- [x] Early stopping guiado por la métrica de compresión (#16; versión reducida)
- [x] Comparar rendimiento de la capa final frente al baseline (probing en SST-2, versión reducida)
- [ ] Mitigación a escala completa en GPU (configs `configs/train_*.yaml`)

## Transversal
- [x] Capa L medida antes de la norma final (#36)
- [x] Auditoría frente a la implementación de referencia (#40, #41, #46; `docs/auditoria.md`)
- [x] Informe técnico (#18), paper y README con los resultados finales

## Notas
