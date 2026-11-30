# Rango efectivo centrado en Pythia-70M (activaciones pre_norm)

Contraste pendiente de #36/#37: el rango efectivo **centrado** (`erank(Z − 1 z̄ᵀ)`) sobre las mismas
activaciones `pre_norm` y los mismos 512 prompts que los resultados de `docs/resultados/pythia-70m/`.
CPU (2 núcleos), semilla 0, 1 min 19 s.

```bash
python scripts/extract_metrics.py --config configs/today/pythia-70m-centrado.yaml
python scripts/diagnose.py --metrics EleutherAI/pythia-70m \
    results/today/pythia-70m-centrado/metrics_per_layer.csv \
    --rank-column effective_rank_centered --output results/today/diagnosis-70m-centered
python scripts/export_results.py --run results/today/pythia-70m-centrado \
    --diagnosis results/today/diagnosis-70m-centered/diagnosis.md \
    --output docs/resultados/pythia-70m-centrado
```

**Lectura.** El rango centrado no colapsa en la última capa (80,9 → 78,2), mientras que el rango
sin centrar cae de 71,8 a 28,6: la caída final del rango sin centrar es casi entera una dirección
común a todos los tokens. El rango centrado tiene un valle en los bloques 3–4 (87,6 → 67,4) que se
recupera después. `diagnosis.md` clasifica la caída hasta el valle como abrupta (concentración
0,95), pero no mide la recuperación posterior.
