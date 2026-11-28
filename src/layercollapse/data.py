"""Carga de prompts para el análisis por capa."""

from __future__ import annotations

from datasets import load_dataset


def load_prompts(dataset: str, subset: str | None, split: str, num_prompts: int,
                 min_chars: int = 200) -> list[str]:
    """Primeros ``num_prompts`` textos con al menos ``min_chars`` caracteres."""
    ds = load_dataset(dataset, subset, split=split)
    prompts = [t for t in ds["text"] if len(t.strip()) >= min_chars]
    return prompts[:num_prompts]


def load_labeled_texts(dataset: str, subset: str | None, split: str, num_examples: int,
                       text_field: str = "text", label_field: str = "label",
                       seed: int = 0) -> tuple[list[str], list[int]]:
    """Muestra determinista de ``num_examples`` pares (texto, etiqueta entera).

    Se baraja con ``seed`` antes de recortar porque algunos splits vienen ordenados por clase.
    """
    ds = load_dataset(dataset, subset, split=split).shuffle(seed=seed)
    ds = ds.select(range(min(num_examples, len(ds))))
    return list(ds[text_field]), [int(label) for label in ds[label_field]]
