# Mitigación en Pythia-70M: versión reducida en CPU

Versión reducida del diseño de `configs/train_*.yaml` para poder ejecutarla en CPU el día de la
entrega: bloques de 128 tokens (en vez de 512), lotes de 8 sin acumulación (en vez de 16) y 300 pasos
(en vez de 2000), es decir, unos 0,3M tokens de wikitext-103 frente a ~16M. Evaluación cada 50 pasos
sobre 32 bloques de validación y 64 prompts fijos. Semilla 0, CPU de 2 núcleos, unos 9 min por
variante y 2 min por probing. Los números son un indicio, no una evaluación definitiva.

Diferencias con el diseño original además del tamaño:
- `max_perplexity` del early stopping = 120 (con bloques de 128 tokens la PPL inicial es 116,9; con
  el límite de 100 el modelo de partida no sería admisible).
- Variante adicional con λ = 10: con λ = 0,1 el término de entropía vale ~1e-3 frente a una pérdida
  de ~4,2 y no mueve la entropía de la capa 6.

```bash
for v in baseline entropy_reg entropy_reg_l10 early_stopping; do
  python scripts/train.py --config configs/today/train_${v}_cpu.yaml
done
# probing del checkpoint elegido (paso 300 en las cuatro variantes; ver eval.csv)
for v in baseline entropy_reg entropy_reg_l10 early_stopping; do
  python scripts/probe.py --config configs/today/probe_${v}_cpu.yaml
done
python scripts/export_mitigation.py \
  --variant "Línea base" results/today/train_baseline_cpu \
  --variant "Regularizador (λ = 0,1)" results/today/train_entropy_reg_cpu \
  --variant "Regularizador (λ = 10)" results/today/train_entropy_reg_l10_cpu \
  --variant "Early stopping" results/today/train_early_stopping_cpu \
  --reference results/today/ref_probe_70m.csv --output docs/resultados/mitigacion-pythia-70m-cpu
```

`ref_probe_70m.csv` es la tabla de `docs/resultados/pythia-70m/probing_por_capa.md` (modelo sin
entrenar, misma partición de SST-2).

**Lectura.** La capa cuello de botella (`auto`) es la 6. Con λ = 0,1 el regularizador no tiene efecto
medible (entropía final 0,065, igual que la línea base) y la perplejidad es algo peor (69,5 frente a
67,9). Con λ = 10 la entropía de la capa 6 sube de 0,049 a 0,40, pero la perplejidad empeora (91,4),
la accuracy de probing de la capa final baja (75,4 % frente a 76,8 %) y la compresión se desplaza a las
capas 3–4 (entropía 0,21 frente a 0,34). El early stopping no llega a parar: la entropía del cuello
crece poco a poco durante el entrenamiento y el mejor modelo admisible es el del paso 300, idéntico a
la línea base. Las diferencias de probing en la capa final entre partida, línea base, λ = 0,1 y early
stopping (≤ 0,4 puntos) están dentro del error estándar (~1 punto).
