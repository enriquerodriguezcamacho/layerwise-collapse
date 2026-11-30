# Paper

`paper.pdf` es el documento principal del proyecto; `paper.tex`, su fuente.

Regenerar las figuras y el PDF (XeLaTeX con Latin Modern y patrones de separación en español):

```bash
python docs/paper/figuras_resultados.py . docs/paper/figuras
# La figura de mitigación necesita los layer_metrics.csv de results/today/ (no versionados):
python docs/paper/figura_mitigacion.py . docs/paper/figuras/mitigacion.pdf
cd docs/paper && xelatex paper.tex && xelatex paper.tex
```

`figuras_resultados.py` lee las tablas de `docs/resultados/` y escribe
`metricas_por_capa_2modelos.pdf` y `gradientes_qk_2modelos.pdf`.
