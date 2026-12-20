"""Check: dynroute.programs.run_program == the per-family patches in llm_depth_router/patches (which produced
every number in the paper), bit for bit, on real weights of every model family used in the paper.

To stay cheap it loads only the first N_LAYERS decoder layers of each checkpoint, in float32 on CPU, and
compares last-position logits of several programs (skips, cycles, both) without a KV cache, as the
experiments ran them. It also checks that the standard pass under run_program equals the stock forward.

    HF_HOME=... HF_HUB_OFFLINE=1 python -m dynroute.checks.check_executor [family ...]
"""
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

from dynroute.programs import run_program, build, decoder_stack

N_LAYERS = 8
MODELS = {  # family -> a checkpoint of that family used in the paper
    "qwen2": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
    "ministral3": "mistralai/Ministral-3-8B-Reasoning-2512",
    "qwen3": "Qwen/Qwen3-8B",
    "qwen3_5": "Qwen/Qwen3.5-9B",
    "gemma4": "google/gemma-4-26B-A4B-it",
    "gemma4_dense": "google/gemma-4-31B-it",
    "olmo3": "/data/llmc-michal/PP2/ckpts/olmo3_ol_rlvr",        # ladder checkpoints are local dirs on llmc-gpu-2
    "smollm3": "/data/llmc-michal/PP2/ckpts/smollm3_final",
    "apertus": "/data/llmc-michal/PP2/ckpts/apertus_inst",
}
# programs over the 8 layers: standard pass; layer 2 skipped; layers 3-4 once more; layer 1 twice more; layer 0
# skipped + layers 4-6 once more; layers 1-2 once more + layers 5-6 skipped. (Actions of programs.build:
# ("skip", start, k) and ("rep", start, k, extra passes).)
PROGRAMS = [build(N_LAYERS, a) for a in (
    [], [("skip", 2, 1)], [("rep", 3, 2, 1)], [("rep", 1, 1, 2)], [("skip", 0, 1), ("rep", 4, 3, 1)],
    [("rep", 1, 2, 1), ("skip", 5, 2)])]


def truncated(name):
    """The checkpoint with only its first N_LAYERS decoder layers loaded, float32, in eval mode."""
    cfg = AutoConfig.from_pretrained(name, trust_remote_code=True)
    text = getattr(cfg, "text_config", None) or cfg                # multimodal configs nest the decoder's config
    if getattr(text, "layer_types", None):
        text.layer_types = text.layer_types[:N_LAYERS]            # per-layer attention types of the kept layers
    text.num_hidden_layers = N_LAYERS
    try:
        m = AutoModelForCausalLM.from_pretrained(name, config=cfg, torch_dtype=torch.float32)
    except (ValueError, KeyError):                                 # no causal-LM class for this config
        from transformers import AutoModelForImageTextToText
        m = AutoModelForImageTextToText.from_pretrained(name, config=cfg, torch_dtype=torch.float32)
    return m.eval()


def logits(model, ids):
    """Last-position logits (vocab,) of one cache-free forward of ids (1, T)."""
    with torch.no_grad():
        return model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0, -1]


def check(family):
    """run_program vs the old patch on every program of PROGRAMS; prints one line, returns True if all are equal."""
    name = MODELS[family]
    tok = AutoTokenizer.from_pretrained(name)
    ids = tok("Q: Which planet is known as the red planet?\nA: The final answer is \\boxed{", return_tensors="pt").input_ids
    model = truncated(name)
    stock = logits(model, ids)                                     # unmodified library forward
    new = []                                                       # logits under run_program, one per program
    for p in PROGRAMS:
        with run_program(model, p):
            new.append(logits(model, ids))
    # now install the old per-family patch exactly as llm_depth_router.model.get_model did
    from llm_depth_router.model import apply_ulysses_patch, setup_custom_path, _supported_model_key
    apply_ulysses_patch(name)
    if _supported_model_key(name) == "ministral3":
        from llm_depth_router.patches.ministral3 import _ministral3_forward_patch
        type(decoder_stack(model)).forward = _ministral3_forward_patch
    model.model.loop_safe = True
    ok = torch.equal(stock, new[0])                                # PROGRAMS[0] is the standard pass
    report = [f"identity==stock: {ok}"]
    for p, n in zip(PROGRAMS, new):
        setup_custom_path(model, p)                                # the old executor runs program p
        old = logits(model, ids)
        same = torch.equal(old, n)
        ok &= same
        report.append(f"{p}: {'equal' if same else f'max|diff|={(old - n).abs().max():.3e}'}")
    print(f"[{family}] {'PASS' if ok else 'FAIL'}  " + " | ".join(report), flush=True)
    return ok


if __name__ == "__main__":
    fams = sys.argv[1:] or list(MODELS)                            # families named on the command line, else all
    results = {f: check(f) for f in fams}
    print("ALL PASS" if all(results.values()) else f"FAILED: {[f for f, r in results.items() if not r]}")
