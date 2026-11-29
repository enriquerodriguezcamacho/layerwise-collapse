# Barrido de modelos grandes en la DGX

Ejecuta los comandos desde la raíz del repositorio en un sistema de archivos
visible desde los nodos de cómputo. Usa Python 3.10 o superior y una instalación
de PyTorch con CUDA compatible con el entorno de la DGX.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
export HF_HOME="$HOME/.cache/huggingface"
mkdir -p "$HF_HOME" logs
```

Puedes apuntar `HF_HOME` a un directorio privado fuera del repositorio con
espacio para los pesos y el dataset. Usa la misma ruta al autenticarte y al
enviar los trabajos. Por defecto, Slurm hereda la variable del entorno de envío.

Solicita acceso en la página de Llama 3 8B. Una vez concedido, usa un token de
lectura de la misma cuenta con acceso al modelo. Ejecuta `hf auth login` y
pega el token en el diálogo interactivo. Comprueba la cuenta con `hf auth whoami`.
La biblioteca reutilizará el token guardado en `HF_HOME` desde el nodo de
cómputo. [Modelo y solicitud de acceso](https://huggingface.co/meta-llama/Meta-Llama-3-8B) · [Autenticación de Hugging Face](https://huggingface.co/docs/huggingface_hub/en/quick-start#authentication)

## Lanzamiento con Slurm

El array reserva una GPU con soporte de BF16 por tarea. Las tres configs usan
64 prompts y hasta 128 tokens por prompt. Los lotes son 4 para Pythia-1.4B,
2 para Pythia-2.8B y 1 para Llama 3 8B. Usa una GPU con al menos 24 GiB de
VRAM para Llama 3 8B como punto de partida. Sus pesos en BF16 ocupan
aproximadamente 15 GiB, más la memoria del forward. Cada modelo se carga
completo en una GPU, sin repartir capas con `device_map`.

Añade las opciones de cuenta, partición o tipo de GPU que indique la DGX a las
llamadas de `sbatch`. Crea `logs/` antes de enviarlas, porque Slurm abre los
archivos de salida antes de ejecutar el script.

```bash
mkdir -p logs
job=$(sbatch --parsable scripts/slurm/sweep.sh) &&
  job_id=${job%%;*} &&
  out="results/sweep/$job_id" &&
  sbatch --dependency="afterok:$job_id" --output='logs/sweep-collect-%j.out' \
    --wrap=".venv/bin/python scripts/sweep.py --collect '$out/0.csv' '$out/1.csv' '$out/2.csv' --output '$out/metrics_all.csv'"
```

Puedes lanzar un solo modelo con el script de extracción. Por ejemplo, para
Llama 3 8B:

```bash
sbatch scripts/slurm/job_template.sh configs/models/llama-3-8b.yaml
```

Si ya tienes una GPU asignada en una sesión interactiva, ejecuta
`python scripts/extract_metrics.py --config configs/models/llama-3-8b.yaml`
con la venv activa y el mismo `HF_HOME`.

## Resultados

- En `results/pythia-1.4b/`, `results/pythia-2.8b/` y
  `results/llama-3-8b/` quedan `metrics_per_prompt.csv` y
  `metrics_per_layer.csv`. Otra ejecución del mismo modelo sobrescribe sus CSV.
- El array escribe `results/sweep/<job_id>/0.csv`, `1.csv` y `2.csv`, en
  orden Pythia-1.4B, Pythia-2.8B y Llama 3 8B. El job de recogida se ejecuta
  cuando las tres tareas terminan correctamente y guarda `metrics_all.csv`
  en ese mismo directorio.
- Los logs de Slurm quedan en `logs/`.
