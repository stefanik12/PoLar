"""Custom-path forward for SmolLM3 (transformers 5.x, SmolLM3Model).

Hybrid sliding/full attention: mask AND rotary embeddings are selected by
``config.layer_types[layer_i]`` of the ORIGINAL layer index, so a sliding
layer keeps its sliding mask and rope wherever it executes in the path
(mirrors the gemma4 patch). ``loop_safe`` remaps ``self_attn.layer_idx`` per
executed step; under transformers 5.x DynamicCache preallocation, looped
paths must run with ``use_cache=False`` (cache guard covers model_type olmo3).
"""
import torch

from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast


def _smollm3_forward_patch(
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

    if not isinstance(causal_mask_mapping := attention_mask, dict):
        mask_kwargs = dict(config=self.config, inputs_embeds=inputs_embeds,
                           attention_mask=attention_mask, past_key_values=past_key_values,
                           position_ids=position_ids)
        causal_mask_mapping = {
            "full_attention": create_causal_mask(**mask_kwargs),
        }
        if getattr(self, "has_sliding_layers", False):
            causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)

    hidden_states = inputs_embeds
    position_embeddings = self.rotary_emb(hidden_states, position_ids)

    path = getattr(self, "custom_path", None)
    if path is None:
        path = list(range(self.config.num_hidden_layers))
    loop_safe = getattr(self, "loop_safe", False)
    saved = [lyr.self_attn.layer_idx for lyr in self.layers] if loop_safe else None
    try:
        for pos, layer_i in enumerate(path):
            lt = self.config.layer_types[layer_i]
            decoder_layer = self.layers[layer_i]
            if loop_safe:
                decoder_layer.self_attn.layer_idx = pos
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[lt],
                position_ids=position_ids,
                past_key_values=past_key_values,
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
