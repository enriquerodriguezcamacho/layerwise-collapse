# Mitigación en Pythia-70M: resumen por variante

Entropía del cuello de botella: entropía matricial sin centrar (α = 1) de la capa de máxima compresión en el paso 0, sobre 64 prompts fijos. Probing: SST-2, misma partición que los resultados preliminares (1600 ejemplos de test).

| variante                |   paso elegido |   PPL val. |   capa cuello |   entropía cuello (inicio) |   entropía cuello (elegido) |   probing capa final |   mejor capa probing |   probing mejor capa |
|:------------------------|---------------:|-----------:|--------------:|---------------------------:|----------------------------:|---------------------:|---------------------:|---------------------:|
| Modelo de partida       |              0 |     116.9  |             6 |                    0.04876 |                     0.04876 |               0.7725 |                    1 |               0.7875 |
| Línea base              |            300 |      67.87 |             6 |                    0.04876 |                     0.06549 |               0.7681 |                    2 |               0.7894 |
| Regularizador (λ = 0,1) |            300 |      69.47 |             6 |                    0.04876 |                     0.06526 |               0.7712 |                    1 |               0.785  |
| Regularizador (λ = 10)  |            300 |      91.36 |             6 |                    0.04876 |                     0.4021  |               0.7544 |                    1 |               0.7875 |
| Early stopping          |            300 |      67.87 |             6 |                    0.04876 |                     0.06549 |               0.7681 |                    2 |               0.7894 |
