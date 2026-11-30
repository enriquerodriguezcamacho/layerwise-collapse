# Resultados en CPU con Pythia-160M (12 bloques)

Misma configuración que `docs/resultados/pythia-70m/` (512 párrafos de wikitext-103, 128 tokens,
α = 1, 2 vistas con sustitución de tokens p = 0.1, τ = 0.1; probing en SST-2 con 8000 frases,
1600 de test), capa L medida antes de la norma final (`pre_norm`). Añade el rango centrado.
CPU (2 núcleos), semilla 0, 14 min 9 s en total.

```bash
python scripts/sweep.py configs/today/pythia-160m.yaml --output results/today/sweep/metrics_160m.csv
python scripts/probe.py --config configs/today/pythia-160m-probe.yaml
python scripts/grad_norms.py --config configs/today/pythia-160m.yaml
R=results/today/pythia-160m
for col in effective_rank effective_rank_centered; do
  python scripts/diagnose.py --metrics EleutherAI/pythia-160m $R/metrics_per_layer.csv \
      --grads EleutherAI/pythia-160m $R/qk_grads_per_layer.csv \
      --probe EleutherAI/pythia-160m $R/probe/probe_per_layer.csv \
      --rank-column $col --output results/today/diagnosis-160m-$col
done
python scripts/export_results.py --run $R \
    --diagnosis results/today/diagnosis-160m-effective_rank_centered/diagnosis.md \
    --output docs/resultados/pythia-160m
```

`diagnostico.md` usa el rango centrado; `diagnostico_rango_sin_centrar.md`, el sin centrar.

**Lectura.** El rango centrado sube hasta la capa 2 (87,4), cae entre las capas 3 y 4 (82,5 → 56,7),
se mantiene en un valle entre las capas 4 y 8 (mínimo 54,0 en la capa 6, profundidad 0,5) y se
recupera hasta 79,3 en la capa 11. La mejor capa de probing es la 5 (83,6 %, profundidad 0,42),
dentro del valle, frente al 80,2 % de la capa final (diferencia descriptiva de 3,4 puntos; falta
una prueba pareada). No hay desvanecimiento de gradientes en W_Q/W_K: ‖∂L/∂W_K‖ crece con la
profundidad y ‖∂L/∂W_Q‖ oscila entre 0,33 y 0,73. Como en Pythia-70M, el rango sin centrar y la
entropía de prompt tienen su mínimo en la última capa.
