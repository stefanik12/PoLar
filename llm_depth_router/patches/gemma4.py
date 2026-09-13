"""Custom-path forward for Gemma 4 (transformers >= 5.15, Gemma4TextModel).

Mirrors the stock Gemma4TextModel.forward layer loop but executes
``self.custom_path`` (a list of layer indices; repeats = loops, omissions =
skips). Per-layer attention TYPE travels with the layer: mask and rotary
embeddings are selected by ``config.layer_types[layer_i]`` of the ORIGINAL
index, so a sliding-window layer stays sliding-window wherever it executes,
and the always-global final layer keeps its mask if included.

Cache notes (v0): evidence forwards run with use_cache=False, where this patch
is exact. For cached generation, ``loop_safe = True`` remaps each executed
step's ``self_attn.layer_idx`` to its path position (own cache slot per
occurrence), as in the qwen2 patch. The Gemma-4 ``shared_kv_states``
(unified KV across global layers) is per-forward state and is passed through
unchanged; under reordering the first EXECUTED global layer populates it.
PLE (per_layer_inputs) is indexed by original layer id; the 26B-A4B variant
has no PLE (hidden_size_per_layer_input falsy), so that path is inert there.
"""
import torch
from collections import UserDict

from transformers.cache_utils import DynamicCache
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModelOutputWithPast


def _gemma4_forward_patch(
    self,
    input_ids=None,
    attention_mask=None,
    position_ids=None,
    past_key_values=None,
    inputs_embeds=None,
    per_layer_inputs=None,
    use_cache=None,
    **kwargs,
):
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

    use_cache = use_cache if use_cache is not None else getattr(self.config, "use_cache", False)
    if (input_ids is None) ^ (inputs_embeds is not None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
    if input_ids is not None and per_layer_inputs is not None:
        raise ValueError("You cannot specify per_layer_inputs if input_ids is provided")

    if input_ids is not None:
        inputs_embeds = self.embed_tokens(input_ids)

    if getattr(self, "hidden_size_per_layer_input", None):
        if per_layer_inputs is None:
            per_layer_inputs = self.get_per_layer_inputs(input_ids, inputs_embeds)
        per_layer_inputs = self.project_per_layer_inputs(inputs_embeds, per_layer_inputs)

    if use_cache and past_key_values is None:
        past_key_values = DynamicCache(config=self.config)

    if position_ids is None:
        past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
        position_ids = (torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
                        + past_seen).unsqueeze(0)

    if not isinstance(causal_mask_mapping := attention_mask, dict):
        mask_kwargs = {
            "config": self.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "past_key_values": past_key_values,
            "position_ids": position_ids,
        }
        causal_mask_mapping = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
        }

    hidden_states = inputs_embeds
    position_embeddings = {}
    for layer_type in self.unique_layer_types:
        position_embeddings[layer_type] = self.rotary_emb(hidden_states, position_ids, layer_type)

    shared_kv_states = kwargs.pop("shared_kv_states", UserDict())

    path = getattr(self, "custom_path", None)
    if path is None:
        path = list(range(self.config.num_hidden_layers))

    loop_safe = getattr(self, "loop_safe", False)
    saved_layer_idx = None
    if loop_safe:
        saved_layer_idx = [lyr.self_attn.layer_idx for lyr in self.layers]
    try:
        for pos, layer_i in enumerate(path):
            decoder_layer = self.layers[layer_i]
            if loop_safe:
                decoder_layer.self_attn.layer_idx = pos
            layer_type = self.config.layer_types[layer_i]
            per_layer_input = (per_layer_inputs[:, :, layer_i, :]
                               if per_layer_inputs is not None else None)
            hidden_states = decoder_layer(
                hidden_states,
                per_layer_input,
                shared_kv_states=shared_kv_states,
                position_embeddings=position_embeddings[layer_type],
                attention_mask=causal_mask_mapping[layer_type],
                position_ids=position_ids,
                past_key_values=past_key_values,
                **kwargs,
            )
    finally:
        if saved_layer_idx is not None:
            for lyr, idx in zip(self.layers, saved_layer_idx):
                lyr.self_attn.layer_idx = idx

    hidden_states = self.norm(hidden_states)
    return Gemma4TextModelOutputWithPast(
        last_hidden_state=hidden_states,
        past_key_values=past_key_values,
        shared_kv_states=shared_kv_states if kwargs.get("return_shared_kv_states", False) else None,
    )


def chunk_experts(model, chunk=None):
    if chunk is None:
        import os
        chunk = int(os.environ.get("POLAR_EXPERT_CHUNK", "64") or 0)
    if chunk <= 0:
        print("[gemma4] expert chunking DISABLED via POLAR_EXPERT_CHUNK", flush=True)
        return
    """Bind a token-chunked wrapper onto every Gemma4TextExperts INSTANCE.

    transformers 5.x replaces the experts forward with an integration kernel
    (integrations.moe.batched_mm_experts_forward) bound per-instance at load
    time, so class-level patching is bypassed. MoE expert computation is
    per-token independent, so chunking the flattened token dimension is exact;
    it bounds the down_proj[expert_ids] gather transient that OOMs on long
    cache-free prefills.
    """
    import torch as _t
    print(f"[gemma4] expert chunking active (chunk={chunk})", flush=True)
    for mod in model.modules():
        if type(mod).__name__ != "Gemma4TextExperts":
            continue
        orig = mod.forward
        if getattr(orig, "_polar_chunked", False):
            continue

        def _make(orig):
            def fwd(hidden_states, *args, **kw):
                n = hidden_states.shape[0]
                if n <= chunk:
                    return orig(hidden_states, *args, **kw)
                outs = []
                for i in range(0, n, chunk):
                    sub = [a[i:i + chunk] if hasattr(a, "shape") and a.shape[:1] == (n,) else a
                           for a in args]
                    outs.append(orig(hidden_states[i:i + chunk], *sub, **kw))
                return _t.cat(outs, dim=0)
            fwd._polar_chunked = True
            return fwd

        mod.forward = _make(orig)
