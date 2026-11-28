"""Pruebas de aumentos sobre IDs de tokens, sin descargas."""

from __future__ import annotations

import pytest
import torch

from layercollapse.augment import augment_batch
from layercollapse.models import hidden_states


@pytest.mark.parametrize("method", ["delete", "swap", "replace"])
def test_seed_and_zero_probability(method):
    prompts = [[1, 2, 3, 4, 5], [6, 7, 8], []]
    options = dict(k=8, method=method, vocab_size=16, seed=42)

    views = augment_batch(prompts, p=0.5, **options)
    assert views == augment_batch(prompts, p=0.5, **options)
    assert views != augment_batch(prompts, p=0.5, **{**options, "seed": 43})
    assert [len(group) for group in views] == [8, 8, 8]

    copies = augment_batch(prompts, p=0, **options)
    assert copies == [[prompt] * 8 for prompt in prompts]
    copies[0][0].append(15)
    assert copies[0][1] == prompts[0] == [1, 2, 3, 4, 5]


def test_delete_retains_one_token_when_all_are_selected():
    prompts = [[1, 2, 3, 4], [5], []]
    first, second, third = augment_batch(
        prompts, k=8, method="delete", p=1, vocab_size=8, seed=42,
    )
    assert all(len(view) == 1 and view[0] in prompts[0] for view in first)
    assert second == [[5]] * 8
    assert third == [[]] * 8


def test_swap_uses_disjoint_adjacent_pairs():
    views = augment_batch(
        [[1, 2, 3, 4, 5], [6]], k=2, method="swap", p=1, vocab_size=8, seed=42,
    )
    assert views == [[[2, 1, 4, 3, 5]] * 2, [[6]] * 2]


def test_replace_preserves_length_and_uses_valid_ids(tiny_tokenizer, tiny_gpt_neox):
    prompts = tiny_tokenizer(["abcde", "xyz"])["input_ids"]
    vocab_size = len(tiny_tokenizer)
    views = augment_batch(prompts, k=4, method="replace", p=1, vocab_size=vocab_size, seed=42)

    for prompt, group in zip(prompts, views):
        assert any(view != prompt for view in group)
        for view in group:
            assert len(view) == len(prompt)
            assert all(0 <= token < vocab_size for token in view)

    view = views[0][0]
    layers = hidden_states(tiny_gpt_neox, input_ids=torch.tensor(view))
    assert len(layers) == tiny_gpt_neox.config.num_hidden_layers + 1
    assert all(layer.shape[0] == len(view) for layer in layers)
