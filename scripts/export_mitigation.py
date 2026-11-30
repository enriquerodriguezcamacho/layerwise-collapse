"""Resume los entrenamientos de la fase de mitigación en tablas markdown.

Lee, para cada variante, ``eval.csv``, ``layer_metrics.csv`` y ``probe/probe_per_layer.csv`` del
directorio ``output.dir`` de ``scripts/train.py`` y escribe ``resumen.md`` y ``evolucion.md``.

Uso:
    python scripts/export_mitigation.py --variant "Línea base" results/today/train_baseline_cpu \
        --variant "Regularizador (λ=0,1)" results/today/train_entropy_reg_cpu \
        --reference results/preliminary/pythia-70m/probe/probe_per_layer.csv \
        --output docs/resultados/mitigacion-pythia-70m-cpu
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def summarize(name: str, run: Path) -> dict:
    ev = pd.read_csv(run / "eval.csv")
    layers = pd.read_csv(run / "layer_metrics.csv")
    probe = pd.read_csv(run / "probe" / "probe_per_layer.csv")
    if "best_step" in ev and ev["best_step"].notna().any():
        step = int(ev["best_step"].dropna().iloc[-1])
    else:
        step = int(ev["step"].max())
    if "reg_layers" in ev:
        bottleneck = int(str(ev["reg_layers"].iloc[0]).split()[0])
    elif "early_stopping_layers" in ev:
        bottleneck = int(str(ev["early_stopping_layers"].iloc[0]).split()[0])
    else:  # línea base: la capa de mínima entropía en el paso 0
        l0 = layers[(layers.step == 0) & (layers.layer > 0)]
        bottleneck = int(l0.loc[l0.prompt_entropy.idxmin(), "layer"])
    ent = layers[layers.layer == bottleneck].set_index("step")["prompt_entropy"]
    best = probe.loc[probe.accuracy.idxmax()]
    final = probe[probe.layer == probe.layer.max()].iloc[0]
    return {
        "variante": name,
        "paso elegido": step,
        "PPL val.": float(ev.loc[ev.step == step, "perplexity"].iloc[0]),
        "capa cuello": bottleneck,
        "entropía cuello (inicio)": float(ent.loc[0]),
        "entropía cuello (elegido)": float(ent.loc[step]),
        "probing capa final": float(final.accuracy),
        "mejor capa probing": int(best.layer),
        "probing mejor capa": float(best.accuracy),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", nargs=2, action="append", metavar=("NOMBRE", "RUN"), required=True)
    ap.add_argument("--reference", help="probe_per_layer.csv del modelo sin entrenar")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    rows = [summarize(n, Path(r)) for n, r in args.variant]
    if args.reference:
        ref = pd.read_csv(args.reference)
        best = ref.loc[ref.accuracy.idxmax()]
        rows.insert(0, {"variante": "Modelo de partida", "paso elegido": 0,
                        "PPL val.": float(pd.read_csv(Path(args.variant[0][1]) / "eval.csv")
                                          .query("step == 0")["perplexity"].iloc[0]),
                        "capa cuello": rows[0]["capa cuello"],
                        "entropía cuello (inicio)": rows[0]["entropía cuello (inicio)"],
                        "entropía cuello (elegido)": rows[0]["entropía cuello (inicio)"],
                        "probing capa final": float(ref[ref.layer == ref.layer.max()].accuracy.iloc[0]),
                        "mejor capa probing": int(best.layer),
                        "probing mejor capa": float(best.accuracy)})
    df = pd.DataFrame(rows)
    (out / "resumen.md").write_text(
        "# Mitigación en Pythia-70M: resumen por variante\n\n"
        "Entropía del cuello de botella: entropía matricial sin centrar (α = 1) de la capa de "
        "máxima compresión en el paso 0, sobre 64 prompts fijos. Probing: SST-2, misma partición "
        "que los resultados preliminares (1600 ejemplos de test).\n\n"
        + df.to_markdown(index=False, floatfmt=".4g") + "\n")

    parts = ["# Mitigación en Pythia-70M: evolución durante el entrenamiento\n"]
    for name, run in args.variant:
        ev = pd.read_csv(Path(run) / "eval.csv")
        layers = pd.read_csv(Path(run) / "layer_metrics.csv")
        b = summarize(name, Path(run))["capa cuello"]
        ent = layers[layers.layer == b][["step", "prompt_entropy", "effective_rank"]]
        m = ev[["step", "perplexity"]].merge(ent, on="step")
        m.columns = ["paso", "PPL val.", f"entropía capa {b}", f"erank capa {b}"]
        parts.append(f"\n## {name}\n\n" + m.to_markdown(index=False, floatfmt=".4g") + "\n")
    (out / "evolucion.md").write_text("".join(parts))
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
