"""Custom-path forward for Ministral-3 / Mistral-3 text models (transformers 5.x).

Standard dense decoder stack (no sliding window, no MoE, no hybrid attention), so
this mirrors the qwen3 patch: execute ``self.custom_path`` (repeats = loops,
omissions = skips) instead of the identity layer order, sharing one causal mask
and one rotary embedding across executed steps.

``loop_safe`` remaps each executed step's ``self_attn.layer_idx`` to its position
in the path so a repeated layer gets its own KV slot (restored in ``finally``).
NOTE: under transformers 5.x ``DynamicCache`` preallocates exactly
``num_hidden_layers`` slots, so a LOOPED path (longer than the layer count)
overruns it -- run non-identity paths with ``use_cache=False`` (compare_programs
does this automatically). Skip-only paths and the identity path are cache-safe.
"""
import torch

from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast


def _ministral3_forward_patch(
    self,
    input_ids=None,
    attention_mask=None,
    position_ids=None,
    past_key_values=None,
    inputs_embeds=None,
    use_cache=None,
    **kwargs,
):
    if (input_ids is None) ^ (inputs_embeds is not None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)
    if use_cache and past_key_values is None:
        past_key_values = DynamicCache(config=self.config)

    if position_ids is None:
        past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
        position_ids = (torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
                        + past_seen).unsqueeze(0)

    causal_mask = attention_mask
    if not isinstance(causal_mask, dict):
        causal_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )

    hidden_states = inputs_embeds
    position_embeddings = self.rotary_emb(hidden_states, position_ids)

    path = getattr(self, "custom_path", None)
    if path is None:
        path = list(range(self.config.num_hidden_layers))
    loop_safe = getattr(self, "loop_safe", False)
    saved = None
    if loop_safe:
        saved = [lyr.self_attn.layer_idx for lyr in self.layers]
    try:
        for pos, layer_i in enumerate(path):
            decoder_layer = self.layers[layer_i]
            if loop_safe:
                decoder_layer.self_attn.layer_idx = pos
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )
    finally:
        if saved is not None:
            for lyr, idx in zip(self.layers, saved):
                lyr.self_attn.layer_idx = idx

    hidden_states = self.norm(hidden_states)
    return BaseModelOutputWithPast(
        last_hidden_state=hidden_states,
        past_key_values=past_key_values,
    )
