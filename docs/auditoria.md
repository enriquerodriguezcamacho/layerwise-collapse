# Auditoría

## Gradientes y entrenamiento

| Componente | Qué se comprobó | Resultado | Referencia |
| --- | --- | --- | --- |
| Gradientes de GPT-NeoX, Llama y Mamba | Normas de Frobenius de Q y K en GPT-NeoX, reconstruidas desde el gradiente de la salida fusionada con bloques Q/K/V por cabeza. Pesos `q_proj` y `k_proj` de Llama. Filas B y C de `x_proj` en Mamba, después de las filas de Δ. | Las referencias independientes coinciden. El diagnóstico limpia los gradientes en `finally`. | #12 · [gradients.py](../src/layercollapse/gradients.py) · [test_gradients.py](../tests/test_gradients.py) |
| Padding en el diagnóstico | Se excluyen de la pérdida las transiciones causales que tocan padding. | La máscara booleana del llamador se conserva y llega intacta al forward. Regresión con padding izquierdo en GPT-NeoX. | [gradients.py](../src/layercollapse/gradients.py) · [test_gradients.py](../tests/test_gradients.py) |
| Pérdida de entrenamiento | Se retropropaga la pérdida LM menos λ por la suma de entropías de las capas elegidas. Se usa la representación de la última capa configurada en #36. | El log conserva la pérdida LM. El entrenamiento usa bloques completos y la monitorización excluye el padding. | #15, #36 · [train.py](../src/layercollapse/train.py) · [test_regularization.py](../tests/test_regularization.py) |
| Entropía diferenciable | Gram normalizada en float64, gradientes con espectro degenerado y rango bajo, escala y prompts vacíos. | Se reescala antes de calcular la norma. Valor y gradiente coinciden para escalas extremas. Los prompts sin tokens se excluyen de la media y un lote completamente enmascarado aporta cero. | [regularization.py](../src/layercollapse/regularization.py) · [test_regularization.py](../tests/test_regularization.py) |
| Parada temprana | Entropía media de capas fijas, mejora estricta con perplejidad admisible, paciencia y umbral estricto opcional. | El modo `auto` fija la capa de máxima compresión del paso 0 y registra su índice en el CSV. Se conserva el mejor checkpoint admisible. | #16 · [train.py](../src/layercollapse/train.py) · [test_train.py](../tests/test_train.py) |
| Scheduler, clipping y checkpoints | Warmup lineal y coseno. Clipping después de acumular micro-lotes y desescalar. El scheduler avanza tras pasos aceptados por GradScaler. | Un gradiente no finito sin GradScaler aborta antes de actualizar pesos. Los checkpoints programados están disponibles al publicar la evaluación y guardan estados coherentes de AdamW y del scheduler. | #14, #16 · [train.py](../src/layercollapse/train.py) · [test_train.py](../tests/test_train.py) |
| Configs DGX | Baseline, regularizador y parada temprana para Pythia-70M y Pythia-160M. | Seis configs CUDA/BF16 con 16 bloques efectivos por paso, rutas independientes y estimaciones de tiempo y VRAM. Carga validada en CPU. | #17 · [configs](../configs/) · [lanzador Slurm](../scripts/slurm/train_baseline.sh) · [test_train.py](../tests/test_train.py) |

Queda por medir en la DGX el consumo real y si el límite absoluto de perplejidad de 100
admite checkpoints de ambos modelos. Si ninguna evaluación cumple el límite, el mejor
paso queda vacío. En FP16, una actualización omitida agota un intento del presupuesto
aunque el scheduler conserve su posición. Un contrato de reanudación exacta requeriría
guardar también el estado del escalador, los generadores y el cursor de datos.

La equivalencia con secuencias sin padding se verificó con padding derecho en las tres
arquitecturas. El padding izquierdo de Mamba puede alterar su estado recurrente antes del
primer token real, aunque las transiciones con padding queden fuera de la pérdida.
