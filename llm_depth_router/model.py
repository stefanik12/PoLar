import importlib
import os
from typing import List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import logging

logging.set_verbosity_error()

SUPPORTED_MODEL_HINTS = (
    "llama-3.2-3b-instruct",
    "qwen1.5-moe-a2.7b-chat",
    "qwen2.5-3b-instruct",
    "qwen3-8b",
    "deepseek-r1-distill-qwen-7b",
    "gemma-4",
    "llama-3",
    "olmo3",
    "apertus",
    "smollm3",
    "qwen3.5",
    "ministral-3",
)

SUPPORTED_FOR_CAUSAL_LM = {
    "LlamaForCausalLM",
    "Olmo3ForCausalLM",
    "ApertusForCausalLM",
    "SmolLM3ForCausalLM",
    "Qwen2ForCausalLM",
    "Qwen2MoeForCausalLM",
    "Qwen3ForCausalLM",
    "Gemma4ForCausalLM",
    "Gemma4ForConditionalGeneration",
    "Qwen3_5ForCausalLM",
    "Qwen3_5ForConditionalGeneration",
    "Mistral3ForConditionalGeneration",
    "Ministral3ForConditionalGeneration",
    "Mistral3ForCausalLM",
}


def _import_first_attr(module_path: str, candidates: List[str]):
    """Return the first available attribute from `candidates` in `module_path`."""
    mod = importlib.import_module(module_path)
    for name in candidates:
        if hasattr(mod, name):
            return getattr(mod, name)
    raise AttributeError(f"None of the candidate attributes exist in {module_path}: {candidates}")


_MODEL_TYPE_KEYS = {
    "llama": "llama", "qwen2": "qwen2", "qwen2_moe": "qwen2_moe", "qwen3": "qwen3",
    "qwen3_5": "qwen3_5", "gemma4": "gemma4", "gemma4_text": "gemma4",
    "mistral3": "ministral3", "ministral3": "ministral3", "olmo3": "olmo3",
    "apertus": "apertus", "smollm3": "smollm3",
}


def _key_from_config(path):
    import json as _json
    import os as _os
    cfg = _os.path.join(path, "config.json")
    if not _os.path.isfile(cfg):
        return None
    try:
        c = _json.load(open(cfg))
    except Exception:
        return None
    mt = c.get("model_type") or (c.get("text_config") or {}).get("model_type") or ""
    return _MODEL_TYPE_KEYS.get(mt) or _MODEL_TYPE_KEYS.get(mt.replace("_text", ""))


def _supported_model_key(model_name: str) -> str:
    name = str(model_name or "").lower()
    if "llama-3" in name:
        return "llama"
    if "olmo-3" in name or "olmo3" in name:
        return "olmo3"
    if "apertus" in name:
        return "apertus"
    if "smollm3" in name:
        return "smollm3"
    if ("qwen1.5" in name or "qwen1_5" in name) and "moe-a2.7b" in name and "chat" in name:
        return "qwen1.5-moe"
    if "qwen2.5-3b-instruct" in name or "qwen2_5-3b-instruct" in name:
        return "qwen2.5"
    # DeepSeek-R1-Distill-Qwen-7B is a Qwen2-architecture checkpoint, so it reuses
    # the Qwen2 forward patch (same `Qwen2Model` / `Qwen2ForCausalLM` classes).
    if "deepseek-r1-distill-qwen-7b" in name or "deepseek-r1-distill-qwen2-7b" in name:
        return "qwen2.5"
    if "qwen3-8b" in name:
        return "qwen3"
    if "gemma-4" in name or "gemma4" in name:
        return "gemma4"
    if "qwen3.5" in name or "qwen3_5" in name or "qwen3-5" in name:
        return "qwen3_5"
    if "ministral" in name or "mistral-3" in name or "mistral3" in name:
        return "ministral3"
    supported = ", ".join(SUPPORTED_MODEL_HINTS)
    raise ValueError(f"Unsupported release model `{model_name}`. Supported model identifiers must include one of: {supported}")


def apply_ulysses_patch(model_name: str) -> None:
    model_key = _supported_model_key(model_name)

    if model_key == "qwen1.5-moe":
        from llm_depth_router.patches.qwen2_moe import _qwen2_moe_forward_patch

        Qwen2MoeModel = _import_first_attr(
            "transformers.models.qwen2_moe.modeling_qwen2_moe",
            ["Qwen2MoeModel", "Qwen2MoEModel"],
        )
        Qwen2MoeModel.forward = _qwen2_moe_forward_patch
    elif model_key == "qwen3":
        from llm_depth_router.patches.qwen3 import _qwen3_forward_patch

        Qwen3Model = _import_first_attr(
            "transformers.models.qwen3.modeling_qwen3",
            ["Qwen3Model"],
        )
        Qwen3Model.forward = _qwen3_forward_patch
    elif model_key == "qwen2.5":
        from llm_depth_router.patches.qwen2 import _qwen2_forward_patch

        Qwen2Model = _import_first_attr(
            "transformers.models.qwen2.modeling_qwen2",
            ["Qwen2Model"],
        )
        Qwen2Model.forward = _qwen2_forward_patch
    elif model_key == "ministral3":
        # Ministral-3 ships a multimodal wrapper whose inner `.model` is a
        # container (no embed_tokens); the real text stack class is resolved and
        # patched at load time in get_model() instead.
        pass
    elif model_key == "qwen3_5":
        from llm_depth_router.patches.qwen3_5 import _qwen3_5_forward_patch

        Qwen3_5TextModel = _import_first_attr(
            "transformers.models.qwen3_5.modeling_qwen3_5",
            ["Qwen3_5TextModel"],
        )
        Qwen3_5TextModel.forward = _qwen3_5_forward_patch
    elif model_key == "gemma4":
        from llm_depth_router.patches.gemma4 import _gemma4_forward_patch

        Gemma4TextModel = _import_first_attr(
            "transformers.models.gemma4.modeling_gemma4",
            ["Gemma4TextModel"],
        )
        Gemma4TextModel.forward = _gemma4_forward_patch
    elif model_key == "apertus":
        from llm_depth_router.patches.apertus import _apertus_forward_patch

        ApertusModel = getattr(
            importlib.import_module("transformers.models.apertus.modeling_apertus"),
            "ApertusModel",
        )
        ApertusModel.forward = _apertus_forward_patch
    elif model_key == "smollm3":
        from llm_depth_router.patches.smollm3 import _smollm3_forward_patch

        SmolLM3Model = getattr(
            importlib.import_module("transformers.models.smollm3.modeling_smollm3"),
            "SmolLM3Model",
        )
        SmolLM3Model.forward = _smollm3_forward_patch
    elif model_key == "olmo3":
        from llm_depth_router.patches.olmo3 import _olmo3_forward_patch

        Olmo3Model = getattr(
            importlib.import_module("transformers.models.olmo3.modeling_olmo3"),
            "Olmo3Model",
        )
        Olmo3Model.forward = _olmo3_forward_patch
    elif model_key == "llama":
        from llm_depth_router.patches.llama import _llama_forward_patch

        LlamaModel = _import_first_attr(
            "transformers.models.llama.modeling_llama",
            ["LlamaModel"],
        )
        LlamaModel.forward = _llama_forward_patch



def _resolve_text_stack(model):
    """Return the submodule that actually runs the decoder layers."""
    cand = getattr(model, "model", model)
    if hasattr(cand, "layers") and hasattr(cand, "embed_tokens"):
        return cand
    for attr in ("language_model", "text_model"):
        sub = getattr(cand, attr, None)
        if sub is not None and hasattr(sub, "layers") and hasattr(sub, "embed_tokens"):
            return sub
    for mod in model.modules():
        if hasattr(mod, "layers") and hasattr(mod, "embed_tokens") and hasattr(mod, "norm"):
            return mod
    raise ValueError("could not locate the decoder-layer stack")


def get_model(model_name: str, device: str):
    apply_ulysses_patch(model_name)
    # POLAR_DEVICE_MAP=auto shards weights across visible GPUs via accelerate
    # (needed for checkpoints larger than one card, e.g. Gemma-4-31B on A100-40G);
    # placement then belongs to the dispatch hooks, so .to(device) must be skipped.
    _dmap = os.environ.get("POLAR_DEVICE_MAP") or None
    _kw = dict(trust_remote_code=True, torch_dtype="auto")
    if _dmap:
        _kw["device_map"] = _dmap
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, **_kw)
    except (ValueError, KeyError):
        # multimodal checkpoints (e.g. Gemma 4 *-it) register under the
        # conditional-generation auto-class instead
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_name, **_kw)
    if _supported_model_key(model_name) == "ministral3":
        from llm_depth_router.patches.ministral3 import _ministral3_forward_patch
        _ts = _resolve_text_stack(model)
        type(_ts).forward = _ministral3_forward_patch
        print(f"[ministral3] custom-path patch on {type(_ts).__name__}", flush=True)
    if _supported_model_key(model_name) == "gemma4":
        from llm_depth_router.patches.gemma4 import chunk_experts
        chunk_experts(model)
    if _dmap:
        return model
    model.to(device)
    for p in model.parameters():
        if not p.is_cuda and "cuda" in device:
            p.data = p.data.to(device)
    return model


def get_tokenizer(model_name: str, custom_chat_template=None):
    _supported_model_key(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    if custom_chat_template is not None:
        tokenizer.chat_template = custom_chat_template
    return tokenizer


def setup_custom_path(model, path):
    cls_name = type(model).__name__
    if cls_name not in SUPPORTED_FOR_CAUSAL_LM:
        raise ValueError(f"Unsupported release model wrapper `{cls_name}` for custom path execution.")
    if not hasattr(model, "model"):
        raise ValueError(f"Model wrapper `{cls_name}` does not expose `.model` for custom path execution.")
    target = model.model
    if not (hasattr(target, "layers") and hasattr(target, "embed_tokens")):
        try:
            ts = _resolve_text_stack(model)
            if hasattr(model.model, "loop_safe"):
                ts.loop_safe = model.model.loop_safe
            target = ts
        except ValueError:
            pass
    if not hasattr(target, "layers"):
        # multimodal wrappers (e.g. Gemma4ForConditionalGeneration) nest the text model
        for attr in ("language_model", "text_model"):
            sub = getattr(target, attr, None)
            if sub is not None and hasattr(sub, "layers"):
                # harness code sets loop_safe on model.model; mirror it onto the
                # module whose forward actually reads it
                if hasattr(model.model, "loop_safe"):
                    sub.loop_safe = model.model.loop_safe
                target = sub
                break
        else:
            raise ValueError(f"Could not locate a decoder-layer module under `{cls_name}.model`.")
    n_layers = len(target.layers)
    if path and max(path) >= n_layers:
        raise ValueError(
            f"custom_path references layer {max(path)} but the model has only "
            f"{n_layers} layers -- the route pool was built for a different depth.")
    target.custom_path = list(path)
