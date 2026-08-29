"""Custom-path forward for Qwen3.5 (transformers >= 5.15, Qwen3_5TextModel).

Mirrors the stock layer loop but executes ``self.custom_path`` (repeats = loops,
omissions = skips). The attention MASK travels with the ORIGINAL layer index
(``config.layer_types[layer_i]``: 'linear_attention' recurrent mask vs
'full_attention' causal mask), so a linear-attention layer stays linear wherever
it executes. Position embeddings are shared across layers as in stock.

Cache note: evidence/forced-choice forwards run with use_cache=False, where this
patch is exact (linear-attention layers scan the full sequence statelessly).
``loop_safe`` remaps each executed step's attention-module ``layer_idx`` to its
path position so cached generation gets its own state slot per occurrence; as
with Gemma-4, cached generation under non-identity paths is NOT verified exact
-- keep route arms cache-free.
"""
import torch

from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5ModelOutputWithPast,
    create_recurrent_attention_mask,
)


def _qwen3_5_forward_patch(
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
        position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen
        position_ids = position_ids.view(1, 1, -1).expand(4, inputs_embeds.shape[0], -1)
    elif position_ids.ndim == 2:
        position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)
    if position_ids.ndim == 3 and position_ids.shape[0] == 4:
        text_position_ids = position_ids[0]
        position_ids = position_ids[1:]
    else:
        text_position_ids = None

    if not isinstance(causal_mask_mapping := attention_mask, dict):
        mask_kwargs = {
            "config": self.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "past_key_values": past_key_values,
            "position_ids": text_position_ids,
        }
        causal_mask_mapping = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }

    hidden_states = inputs_embeds
    position_embeddings = self.rotary_emb(hidden_states, position_ids)

    path = getattr(self, "custom_path", None)
    if path is None:
        path = list(range(self.config.num_hidden_layers))
    loop_safe = getattr(self, "loop_safe", False)
    saved = None
    attn_mods = []
    if loop_safe:
        saved = []
        for lyr in self.layers[: self.config.num_hidden_layers]:
            mod = getattr(lyr, "self_attn", None) or getattr(lyr, "linear_attn", None)
            attn_mods.append(mod)
            saved.append(getattr(mod, "layer_idx", None) if mod is not None else None)
    try:
        for pos, layer_i in enumerate(path):
            decoder_layer = self.layers[layer_i]
            if loop_safe and attn_mods[layer_i] is not None and saved[layer_i] is not None:
                attn_mods[layer_i].layer_idx = pos
            hidden_states = decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=causal_mask_mapping[self.config.layer_types[layer_i]],
                position_ids=text_position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                **kwargs,
            )
    finally:
        if saved is not None:
            for mod, idx in zip(attn_mods, saved):
                if mod is not None and idx is not None:
                    mod.layer_idx = idx

    hidden_states = self.norm(hidden_states)
    return Qwen3_5ModelOutputWithPast(
        last_hidden_state=hidden_states,
        past_key_values=past_key_values,
    )
