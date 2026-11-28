"""Fixtures compartidas: modelos diminutos construidos desde config (sin red) y tokenizer local."""

from __future__ import annotations

import pytest
import torch
from transformers import (
    AutoModelForCausalLM,
    GPTNeoXConfig,
    LlamaConfig,
    MambaConfig,
    PreTrainedTokenizerFast,
)

VOCAB_SIZE = 128
HIDDEN_SIZE = 32
NUM_LAYERS = 2


def _gpt_neox_config():
    return GPTNeoXConfig(vocab_size=VOCAB_SIZE, hidden_size=HIDDEN_SIZE,
                         num_hidden_layers=NUM_LAYERS, num_attention_heads=4,
                         intermediate_size=64, max_position_embeddings=256)


def _llama_config():
    return LlamaConfig(vocab_size=VOCAB_SIZE, hidden_size=HIDDEN_SIZE,
                       num_hidden_layers=NUM_LAYERS, num_attention_heads=4,
                       num_key_value_heads=2, intermediate_size=64, max_position_embeddings=256)


def _mamba_config():
    return MambaConfig(vocab_size=VOCAB_SIZE, hidden_size=HIDDEN_SIZE,
                       num_hidden_layers=NUM_LAYERS, state_size=8, expand=2, conv_kernel=4)


CONFIG_BUILDERS = {"gpt_neox": _gpt_neox_config, "llama": _llama_config, "mamba": _mamba_config}


def build_tiny_model(arch: str, seed: int = 0):
    """Construye un modelo causal diminuto de la arquitectura ``arch`` con pesos deterministas."""
    torch.manual_seed(seed)
    return AutoModelForCausalLM.from_config(CONFIG_BUILDERS[arch]()).eval()


@pytest.fixture(scope="session")
def tiny_gpt_neox():
    return build_tiny_model("gpt_neox")


@pytest.fixture(scope="session")
def tiny_llama():
    return build_tiny_model("llama")


@pytest.fixture(scope="session")
def tiny_mamba():
    return build_tiny_model("mamba")


@pytest.fixture(scope="session", params=list(CONFIG_BUILDERS))
def tiny_model(request):
    """Parametrizada sobre las tres arquitecturas (Pythia/GPT-NeoX, Llama, Mamba)."""
    return build_tiny_model(request.param)


@pytest.fixture(scope="session")
def tiny_tokenizer():
    """Tokenizer a nivel de carácter (ASCII imprimible) construido en memoria, sin descargas.

    Se usa un BPE sin merges: cada carácter es un token; los desconocidos van a ``<unk>``.
    El vocabulario (98 tokens) cabe en ``VOCAB_SIZE``.
    """
    from tokenizers import Tokenizer, models

    specials = ["<pad>", "<unk>", "<eos>"]
    vocab = {t: i for i, t in enumerate(specials)}
    for c in map(chr, range(32, 127)):
        vocab[c] = len(vocab)
    assert len(vocab) <= VOCAB_SIZE
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    return PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>",
                                   unk_token="<unk>", eos_token="<eos>")


@pytest.fixture
def random_input_ids():
    """Generador de ``input_ids`` aleatorios deterministas de forma ``(batch, n_tokens)``."""

    def make(n_tokens: int = 16, batch: int = 1, seed: int = 0) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed)
        return torch.randint(0, VOCAB_SIZE, (batch, n_tokens), generator=g)

    return make
