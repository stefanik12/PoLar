"""The models (§4.1, §4.3, Appendix A-B, E): checkpoint, answer scaffold, system prompt and model-card
sampling, exactly as the experiments ran them (driver scripts in scripts/mdx and scripts/llmc).

Scaffolds (Appendix A) close the family's reasoning block before the answer scaffold
"The final answer is \\boxed{"; see prompts.SCAFFOLDS. Two models get a system prompt in the immediate arms:
Ministral-3 (its template injects thinking instructions otherwise) and Llama-3.1 (copy the option text
verbatim, which moves its direct accuracy from .377 to .497).
As run, the CoT arm differs in three places: Qwen3 and Qwen3.5 sampled with their thinking-mode card settings
(cot_sampling), and Ministral-3's CoT ran without the system prompt (cot_system=None).
"""
import os

import torch

SYS_LLAMA = ("Answer with the exact text of the correct answer option, copied verbatim. "
             "Never answer with just the option letter and never paraphrase the option.")
SYS_MINISTRAL = ("You are a helpful assistant. Answer the question directly and concisely with the final answer only. "
                 "Do not show your reasoning.")

MODELS = {  # key used in every output directory name -> settings
    "ds":   dict(hf="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", layers=28, scaffold="r1",
                 sampling=dict(temperature=.6, top_p=.95)),
    "lm8":  dict(hf="meta-llama/Llama-3.1-8B-Instruct", layers=32, scaffold="plain", system=SYS_LLAMA,
                 sampling=dict(temperature=.6, top_p=.9)),
    "min3": dict(hf="mistralai/Ministral-3-8B-Reasoning-2512", layers=34, scaffold="ministral3", system=SYS_MINISTRAL,
                 sampling=dict(temperature=.7, top_p=.95), cot_system=None),
    "q3":   dict(hf="Qwen/Qwen3-8B", layers=36, scaffold="qwen3", sampling=dict(temperature=.7, top_p=.8, top_k=20, min_p=0),
                 cot_sampling=dict(temperature=.6, top_p=.95, top_k=20, min_p=0)),
    "q35":  dict(hf="Qwen/Qwen3.5-9B", layers=32, scaffold="qwen3", sampling=dict(temperature=.7, top_p=.8, top_k=20, min_p=0),
                 cot_sampling=dict(temperature=1.0, top_p=.95, top_k=20, min_p=0)),
    "gm26": dict(hf="google/gemma-4-26B-A4B-it", layers=30, scaffold="gemma4", sampling=dict(temperature=1.0, top_p=.95, top_k=64)),
    "gm31": dict(hf="google/gemma-4-31B-it", layers=60, scaffold="gemma4", sampling=dict(temperature=1.0, top_p=.95, top_k=64)),
}
NAMES = {"ds": "DeepSeek-R1 7B", "lm8": "Llama-3.1 8B", "min3": "Ministral-3 8B", "q3": "Qwen3 8B",
         "q35": "Qwen3.5 9B", "gm26": "Gemma-4 26B-A4B", "gm31": "Gemma-4 31B"}

# Trajectory ladders (§4.3, Appendix E): local checkpoint dirs on llmc-gpu-2 (/data/llmc-michal/PP2/ckpts/<family>_<tag>),
# pre-training rungs with the template-free "raw" scaffold, post-training rungs with their chat template;
# every rung samples with T=.6, top-p=.95 (the OLMo instruct card), no system prompt.
_LADDER = dict(sampling=dict(temperature=.6, top_p=.95))
LADDERS = {
    **{f"ol_{t}": dict(hf=f"olmo3_ol_{t}", layers=32, scaffold="raw", **_LADDER)
       for t in ("s05", "s15", "s1a", "s1b", "s1c", "base")},
    **{f"ol_{t}": dict(hf=f"olmo3_ol_{t}", layers=32, scaffold="plain", **_LADDER) for t in ("sft", "dpo", "rlvr")},
    **{f"smollm3_{t}": dict(hf=f"smollm3_{t}", layers=36, scaffold="raw", **_LADDER)
       for t in ("s05", "s15", "s25", "s50", "s100", "base")},
    **{f"smollm3_{t}": dict(hf=f"smollm3_{t}", layers=36, scaffold="smollm3", **_LADDER) for t in ("sft", "apo", "final")},
    **{f"apertus_{t}": dict(hf=f"apertus_{t}", layers=32, scaffold="raw", **_LADDER)
       for t in ("s05", "s15", "s25", "s50", "s100", "base")},
    **{f"apertus_{t}": dict(hf=f"apertus_{t}", layers=32, scaffold="plain", **_LADDER) for t in ("sft", "final")},
}


def load(name, device="cuda"):
    """Model + tokenizer in the checkpoint's dtype. Large models: set POLAR_DEVICE_MAP=auto to shard."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    tok.pad_token = tok.pad_token or tok.eos_token             # generation needs a pad token
    dmap = os.environ.get("POLAR_DEVICE_MAP")                  # e.g. "auto": shard over the visible GPUs
    kw = dict(torch_dtype="auto", device_map=dmap) if dmap else dict(torch_dtype="auto")
    try:
        model = AutoModelForCausalLM.from_pretrained(name, **kw)
    except (ValueError, KeyError):                     # multimodal checkpoints (Gemma-4 -it, Ministral-3)
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(name, **kw)
    if "gemma-4" in name.lower():                              # memory workaround for the MoE experts (no output change)
        chunk_moe_experts(model, int(os.environ.get("POLAR_EXPERT_CHUNK", "64")))
    return (model if dmap else model.to(device)).eval(), tok   # a sharded model is already placed


def chunk_moe_experts(model, chunk):
    """Memory only (no effect on outputs): run Gemma-4 MoE experts over at most `chunk` tokens at a time,
    which bounds the expert-gather transient that otherwise OOMs long cache-free prefills."""
    for mod in model.modules():
        if type(mod).__name__ == "Gemma4TextExperts" and chunk > 0:
            orig = mod.forward

            def fwd(h, *args, _orig=orig, **kw):
                """The experts' forward over token chunks; h: (n_tokens, hidden)."""
                n = h.shape[0]
                if n <= chunk:
                    return _orig(h, *args, **kw)
                # slice every per-token argument (first dimension n) to the chunk; pass the others unchanged
                cut = lambda a, i: a[i:i + chunk] if hasattr(a, "shape") and a.shape[:1] == (n,) else a
                # concatenate the chunk outputs along the token dimension
                return torch.cat([_orig(h[i:i + chunk], *[cut(a, i) for a in args], **kw) for i in range(0, n, chunk)])
            mod.forward = fwd

CKPTS = os.environ.get("DYNROUTE_CKPTS", "/data/llmc-michal/PP2/ckpts")   # where the ladder checkpoints live


def config(key):
    """Settings of a main model or a ladder rung (ladder checkpoints resolved under DYNROUTE_CKPTS)."""
    if key in MODELS:
        return MODELS[key]
    return {**LADDERS[key], "hf": f"{CKPTS}/{LADDERS[key]['hf']}"}   # ladder: local checkpoint directory
