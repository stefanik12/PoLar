"""Shared fixtures of the dynroute test suite.

Model-level tests use TINY RANDOMLY INITIALISED models built from the real configuration of each family
(hidden size 32, 6 layers, real layer-type pattern), on CPU in float32: they test the code paths, not the
weights, and run in seconds. Tokenizers are the real ones (chat templates matter for the prompts) and are
read from the local Hugging Face cache; tests needing one are skipped when it is not available.

    cd <repo> && python -m pytest dynroute/tests -q
"""
import os

import pytest

TOKENIZERS = {  # family -> a checkpoint whose tokenizer and config the tiny models are built from
    "qwen2": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
    "qwen3": "Qwen/Qwen3-8B",
}
N_LAYERS = 6


def tiny_config(name, n_layers=N_LAYERS):
    """The family's real config shrunk to a few small layers (vocabulary kept, so the real tokenizer works)."""
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(name)
    cfg.update(dict(hidden_size=32, intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
                    head_dim=8, num_hidden_layers=n_layers, max_position_embeddings=4096, tie_word_embeddings=False))
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = (cfg.layer_types * n_layers)[:n_layers]
    return cfg


def _load(family):
    torch = pytest.importorskip("torch")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name = TOKENIZERS[family]
    try:
        tok = AutoTokenizer.from_pretrained(name)
        cfg = tiny_config(name)
    except OSError:
        pytest.skip(f"{name} not in the local Hugging Face cache")
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).eval()
    tok.pad_token = tok.pad_token or tok.eos_token
    return model, tok


@pytest.fixture(scope="session", params=list(TOKENIZERS))
def family_model(request):
    """(family, tiny model, tokenizer) for every family in TOKENIZERS."""
    model, tok = _load(request.param)
    return request.param, model, tok


@pytest.fixture(scope="session")
def tiny_qwen3():
    """A tiny Qwen3 model and the real Qwen3 tokenizer (chat template with enable_thinking)."""
    return _load("qwen3")


@pytest.fixture(scope="session")
def tiny_llama():
    return _load("llama")


@pytest.fixture
def bank_dir(tmp_path, monkeypatch):
    """An empty bank directory that dynroute.bank reads from during the test."""
    from dynroute import bank
    monkeypatch.setattr(bank, "BANK", str(tmp_path))
    return tmp_path


def has_real_bank():
    from dynroute import bank
    return os.path.exists(os.path.join(bank.BANK, "lm8_mmlu_direct.jsonl.gz"))
