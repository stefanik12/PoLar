"""MindSkip / Router-Tuning (arXiv 2410.13184, EMNLP'25 camera-ready) gating.

Attach/detach dynamic attention-skipping to a model loaded through
``llm_depth_router.model.get_model`` (or a stock ``AutoModelForCausalLM``),
reimplemented against transformers 5.15.1 -- the official repo
(CASE-Lab-UMD/Router-Tuning-Mixture-of-Depths) pins 4.40.1 and its vendored
decoder forwards do not apply here.

Frozen spec (docs/baselines/README.md, MindSkip section):

* MoD layers: ``i in [N-K-1, N-2]`` with ``K = floor(N/2)`` by default -- the
  official ``is_mod`` layout (deepest half, final layer never gated).
* Router: bias-free ``nn.Linear(hidden_size, 1)`` in fp32, ZERO-initialised.
  ``score = sigmoid(W . mean_seq(input_layernorm(hidden_states)))`` -- the
  official "attn_sequence" granularity (one decision per sequence per layer).
* Mask: straight-through estimator thresholded at 0.5 during training; hard
  ``score >= 0.5`` at eval. Zero-init gives ``score == 0.5`` exactly, and the
  ``>=`` comparison then yields ``mask == 1`` -> the wrapped model starts DENSE
  and is bit-identical to the unwrapped one (the key correctness invariant).
* Output: ``residual + mask * attention_branch``; the MLP is never gated.
  Computed compute-then-mask (attention runs as usual, its branch is scaled as
  it enters the residual) -- output-equivalent to a bypass, and exact for the
  hard 0/1 masks used both under STE (forward is binary) and at eval.
* Capacity regulariser (used by scripts/baselines/train_mindskip.py):
  ``lambda * sum_layers relu(mean(M) - 0.5)`` via :meth:`MindSkipController.mod_loss`.

Implementation notes
--------------------
Instance-level torch hooks only -- no class patching, no reimplemented decoder
forwards, so it composes with this repo's custom-path patched model forwards
(both the stock 5.15.1 forwards and our patches invoke layer instances through
``nn.Module.__call__``, where hooks fire):

* a ``forward_pre_hook`` on each MoD decoder layer computes the mask from the
  layer input (re-applying the layer's own pre-attention norm on the side);
* a ``forward hook`` on the family-specific *gate submodule* scales that
  submodule's output by the mask. The gate submodule is chosen per family so
  that its output is exactly the attention branch as it enters the residual:
  - pre-norm families (llama/qwen2/qwen3/smollm3/ministral3/apertus, and both
    qwen3_5 token-mixer types): the token mixer itself (``self_attn`` /
    ``linear_attn``);
  - post-norm-branch families (olmo3, gemma4): ``post_attention_layernorm``,
    which these architectures apply only to the attention branch. Gating must
    happen AFTER that norm: RMSNorm is scale-invariant, so a pre-norm gate
    would receive zero router gradient (and gemma4's spec decision is to gate
    the post-attention-normed branch).

Per-family special-casing lives in ONE table, :data:`FAMILY_TABLE`.

Sequence-level caveat: the mean-pool makes the mask depend on how much of the
sequence a forward sees. Use single full-prefix forwards (``use_cache=False``)
or freeze the prompt-pass masks (:meth:`MindSkipController.freeze`) when
generating -- see scripts/baselines/eval_mindskip.py.

Gemma4 note: its MoE decoder layers already own a ``.router`` (expert router),
so the MindSkip module is attached as ``layer.mindskip_gate`` -- never
``layer.router``. The MoE block is untouched.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

from llm_depth_router.model import _resolve_text_stack


# --------------------------------------------------------------------------- #
# The one per-family table.
#   router_norm : attr name of the layer's pre-attention norm, applied to the
#                 layer input before mean-pooling for the router (None = the
#                 family has no pre-attention norm; pool the raw layer input).
#   gate_modules: candidate attr names of the gate submodule; the first one
#                 present on a layer is hooked. Its output (tensor, or first
#                 element of a tuple) is the attention branch entering the
#                 residual and is multiplied by the mask.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _Family:
    router_norm: Optional[str]
    gate_modules: Tuple[str, ...]


FAMILY_TABLE: Dict[str, _Family] = {
    # pre-norm: self_attn output IS the branch added to the residual
    "llama":      _Family("input_layernorm", ("self_attn",)),       # Llama-3.1-8B
    "qwen2":      _Family("input_layernorm", ("self_attn",)),       # DeepSeek-R1-Distill-Qwen-7B
    "qwen3":      _Family("input_layernorm", ("self_attn",)),
    "smollm3":    _Family("input_layernorm", ("self_attn",)),
    "ministral3": _Family("input_layernorm", ("self_attn",)),
    "apertus":    _Family("attention_layernorm", ("self_attn",)),   # same layout, renamed norm
    # olmo3 is post-norm: branch = post_attention_layernorm(attn_out); no
    # pre-attention norm exists, so the router pools the raw layer input.
    "olmo3":      _Family(None, ("post_attention_layernorm",)),
    # gemma4: gate the post-attention-normed branch as it enters the residual
    # (frozen spec decision); per-layer MoE untouched.
    "gemma4":     _Family("input_layernorm", ("post_attention_layernorm",)),
    # qwen3_5 hybrid: gate EVERY token mixer in the MoD span, whichever kind
    "qwen3_5":    _Family("input_layernorm", ("self_attn", "linear_attn")),
}

_MODEL_TYPE_TO_FAMILY = {
    "llama": "llama",
    "qwen2": "qwen2",
    "qwen3": "qwen3",
    "smollm3": "smollm3",
    "ministral3": "ministral3",
    "mistral3": "ministral3",
    "apertus": "apertus",
    "olmo3": "olmo3",
    "gemma4": "gemma4",
    "gemma4_text": "gemma4",
    "qwen3_5": "qwen3_5",
    "qwen3_5_text": "qwen3_5",
}


def family_key(config) -> str:
    """Resolve the FAMILY_TABLE key from a model config (handles text_config)."""
    mt = getattr(config, "model_type", "") or ""
    key = _MODEL_TYPE_TO_FAMILY.get(mt) or _MODEL_TYPE_TO_FAMILY.get(mt.replace("_text", ""))
    if key is None and getattr(config, "text_config", None) is not None:
        return family_key(config.text_config)
    if key is None:
        raise ValueError(f"MindSkip: unsupported model_type {mt!r} "
                         f"(supported: {sorted(set(_MODEL_TYPE_TO_FAMILY.values()))})")
    return key


class _STE(torch.autograd.Function):
    """Straight-through threshold: forward = (x >= 0), backward = identity."""

    @staticmethod
    def forward(ctx, x):
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        return g


class MindSkipGate(nn.Module):
    """Per-layer router + mask state. Registered as ``layer.mindskip_gate``.

    The router weight stays in fp32 regardless of the model dtype; pooled
    inputs are cast to fp32 before scoring. Zero-init => score == 0.5 =>
    mask == 1 (dense start) under the ``>=`` threshold.
    """

    def __init__(self, hidden_size: int, layer_idx: int, threshold: float = 0.5):
        super().__init__()
        self.router = nn.Linear(hidden_size, 1, bias=False, dtype=torch.float32)
        nn.init.zeros_(self.router.weight)
        self.layer_idx = layer_idx
        self.threshold = float(threshold)
        # non-persistent runtime state
        self.frozen_mask: Optional[torch.Tensor] = None  # (B, 1) fp32, set by freeze()
        self.last_score: Optional[torch.Tensor] = None   # (B, 1) fp32, detached
        self.last_mask: Optional[torch.Tensor] = None    # (B, 1) fp32, detached
        self.last_capacity: Optional[float] = None
        self.last_loss: Optional[torch.Tensor] = None    # graph-carrying, train mode only
        self._active_mask: Optional[torch.Tensor] = None # set for the duration of one layer forward
        self.calls: int = 0                              # forward counters (resettable by callers)
        self.on_sum: float = 0.0                         # sum of realized capacities over calls

    def compute_mask(self, normed_input: torch.Tensor) -> torch.Tensor:
        """normed_input: (B, S, H) -> mask (B, 1) in {0., 1.} (fp32)."""
        pooled = normed_input.float().mean(dim=1)                 # (B, H)
        score = torch.sigmoid(self.router(pooled))                # (B, 1) fp32
        self.last_score = score.detach()
        if self.frozen_mask is not None:
            mask = self.frozen_mask.to(score.device)
        elif self.training:
            mask = _STE.apply(score - self.threshold)
        else:
            mask = (score >= self.threshold).to(score.dtype)
        self.last_mask = mask.detach()
        self.last_capacity = float(mask.detach().float().mean())
        self.calls += 1
        self.on_sum += self.last_capacity
        if self.training and self.frozen_mask is None:
            # relu(mean(M) - 0.5): the official per-layer capacity term
            # (scaled by lambda and summed over layers by the caller)
            self.last_loss = torch.relu(mask.float().mean() - 0.5)
        else:
            self.last_loss = None
        return mask


class MindSkipController:
    """Handle to an attached MindSkip instance. Created by :func:`attach_mindskip`."""

    def __init__(self, model, family: str, layer_indices: List[int],
                 gates: Dict[int, MindSkipGate], handles: list, n_layers: int):
        self.model = model
        self.family = family
        self.layer_indices = list(layer_indices)
        self.gates = gates
        self._handles = handles
        self.n_layers = n_layers
        self.threshold = gates[layer_indices[0]].threshold if layer_indices else 0.5

    # ---- training-side accessors -------------------------------------------------
    def parameters(self):
        for i in self.layer_indices:
            yield from self.gates[i].parameters()

    def named_parameters(self):
        for i in self.layer_indices:
            for n, p in self.gates[i].named_parameters():
                yield f"layer{i}.{n}", p

    def mod_loss(self) -> Optional[torch.Tensor]:
        """sum_layers relu(mean(M) - 0.5) from the most recent forward (train mode)."""
        total = None
        for i in self.layer_indices:
            l = self.gates[i].last_loss
            if l is None:
                continue
            total = l if total is None else total + l.to(total.device)
        return total

    # ---- inspection ---------------------------------------------------------------
    def capacities(self) -> Dict[int, Optional[float]]:
        """Per-MoD-layer realized capacity (fraction of mask entries ON) of the last forward."""
        return {i: self.gates[i].last_capacity for i in self.layer_indices}

    def scores(self) -> Dict[int, Optional[float]]:
        return {i: (float(self.gates[i].last_score.mean())
                    if self.gates[i].last_score is not None else None)
                for i in self.layer_indices}

    def skip_pattern(self, batch_index: int = 0) -> List[int]:
        """Layer indices whose attention was gated OFF in the last forward (batch row 0)."""
        off = []
        for i in self.layer_indices:
            m = self.gates[i].last_mask
            if m is not None and float(m[batch_index, 0]) == 0.0:
                off.append(i)
        return off

    # ---- sequence-level mask pinning (generation) ----------------------------------
    def freeze(self):
        """Pin each gate to the mask of its most recent forward (e.g. the prompt pass)."""
        for i in self.layer_indices:
            g = self.gates[i]
            if g.last_mask is None:
                raise RuntimeError("freeze() before any forward pass")
            g.frozen_mask = g.last_mask.clone()

    def unfreeze(self):
        for i in self.layer_indices:
            self.gates[i].frozen_mask = None

    # ---- persistence ----------------------------------------------------------------
    def routers_state_dict(self) -> dict:
        return {
            "meta": {
                "family": self.family,
                "n_layers": self.n_layers,
                "layer_indices": self.layer_indices,
                "threshold": self.threshold,
                "format": "mindskip.v1",
            },
            "routers": {str(i): {"weight": self.gates[i].router.weight.detach().cpu().clone()}
                        for i in self.layer_indices},
        }

    def load_routers(self, obj) -> None:
        """Load a routers dict (or a path to a torch.save of one)."""
        if isinstance(obj, str):
            obj = torch.load(obj, map_location="cpu", weights_only=True)
        meta, routers = obj["meta"], obj["routers"]
        if meta.get("n_layers") != self.n_layers or meta.get("family") != self.family:
            raise ValueError(f"router checkpoint for family={meta.get('family')}/"
                             f"N={meta.get('n_layers')} does not match attached "
                             f"model (family={self.family}, N={self.n_layers})")
        if sorted(int(k) for k in routers) != sorted(self.layer_indices):
            raise ValueError(f"router checkpoint layers {sorted(routers)} != "
                             f"attached MoD layers {sorted(self.layer_indices)}")
        for i in self.layer_indices:
            w = routers[str(i)]["weight"].to(self.gates[i].router.weight.device,
                                             torch.float32)
            with torch.no_grad():
                self.gates[i].router.weight.copy_(w)

    # ---- teardown --------------------------------------------------------------------
    def detach(self):
        """Remove all hooks and gate modules; the model is bit-identical to pre-attach."""
        for h in self._handles:
            h.remove()
        self._handles = []
        stack = _resolve_text_stack(self.model)
        for i in self.layer_indices:
            layer = stack.layers[i]
            if hasattr(layer, "mindskip_gate"):
                delattr(layer, "mindskip_gate")
            if hasattr(layer, "_mindskip_attached"):
                delattr(layer, "_mindskip_attached")
        if hasattr(self.model, "_mindskip_controller"):
            delattr(self.model, "_mindskip_controller")
        self.gates = {}


def default_mod_layers(n_layers: int, k: Optional[int] = None) -> List[int]:
    """Official is_mod layout: True for i in [N-K-1, N-2], K = floor(N/2) by default."""
    k = n_layers // 2 if k is None else int(k)
    if not 0 < k < n_layers:
        raise ValueError(f"invalid K={k} for N={n_layers}")
    return list(range(n_layers - k - 1, n_layers - 1))


def _pick_gate_module(layer, fam: _Family):
    for name in fam.gate_modules:
        mod = getattr(layer, name, None)
        if mod is not None:
            return name, mod
    raise ValueError(f"none of {fam.gate_modules} found on {type(layer).__name__}")


def attach_mindskip(model, k: Optional[int] = None, threshold: float = 0.5,
                    layer_indices: Optional[Sequence[int]] = None) -> MindSkipController:
    """Attach MindSkip gating to ``model``. Returns a controller for the instance.

    ``model`` is a *ForCausalLM / *ForConditionalGeneration wrapper as returned by
    ``get_model``; the decoder stack is found via ``_resolve_text_stack``. Routers
    are zero-init: until trained (or loaded), the gated model is bit-identical to
    the plain one, in both train (STE) and eval (hard threshold) modes.
    """
    if getattr(model, "_mindskip_controller", None) is not None:
        raise RuntimeError("MindSkip already attached to this model; detach() first")
    stack = _resolve_text_stack(model)
    cfg = stack.config if hasattr(stack, "config") else model.config
    fam_key = family_key(model.config)
    fam = FAMILY_TABLE[fam_key]
    layers = stack.layers
    n_layers = len(layers)
    hidden = int(getattr(cfg, "hidden_size", 0) or model.config.text_config.hidden_size)

    idxs = list(layer_indices) if layer_indices is not None else default_mod_layers(n_layers, k)
    if (n_layers - 1) in idxs or min(idxs) < 0 or max(idxs) >= n_layers:
        raise ValueError("MoD layer indices must lie in [0, N-2]: the final decoder "
                         "layer is never gated (official is_mod layout)")

    gates: Dict[int, MindSkipGate] = {}
    handles = []
    for i in idxs:
        layer = layers[i]
        if getattr(layer, "_mindskip_attached", False):
            raise RuntimeError(f"layer {i} already carries a MindSkip gate")
        gate = MindSkipGate(hidden, i, threshold)
        try:
            dev = next(layer.parameters()).device
        except StopIteration:
            dev = next(model.parameters()).device
        gate.to(dev)
        layer.mindskip_gate = gate  # registered submodule (train()/eval() propagate)
        layer._mindskip_attached = True

        norm_mod = getattr(layer, fam.router_norm) if fam.router_norm else None
        gate_name, gate_mod = _pick_gate_module(layer, fam)

        def _pre_hook(module, args, kwargs, _gate=gate, _norm=norm_mod):
            hs = args[0] if args else kwargs["hidden_states"]
            with torch.set_grad_enabled(torch.is_grad_enabled() and _gate.router.weight.requires_grad):
                normed = _norm(hs) if _norm is not None else hs
                mask = _gate.compute_mask(normed)
            _gate._active_mask = mask
            return None

        def _gate_hook(module, args, kwargs, output, _gate=gate):
            mask = _gate._active_mask
            if mask is None:
                return None
            if isinstance(output, tuple):
                branch = output[0]
                gated = branch * mask.unsqueeze(-1).to(branch.dtype)
                return (gated,) + tuple(output[1:])
            gated = output * mask.unsqueeze(-1).to(output.dtype)
            return gated

        def _post_hook(module, args, kwargs, output, _gate=gate):
            _gate._active_mask = None
            return None

        handles.append(layer.register_forward_pre_hook(_pre_hook, with_kwargs=True))
        handles.append(gate_mod.register_forward_hook(_gate_hook, with_kwargs=True))
        handles.append(layer.register_forward_hook(_post_hook, with_kwargs=True))
        gates[i] = gate

    ctl = MindSkipController(model, fam_key, idxs, gates, handles, n_layers)
    model._mindskip_controller = ctl
    print(f"[mindskip] attached family={fam_key} N={n_layers} K={len(idxs)} "
          f"layers={idxs[0]}..{idxs[-1]} gate_module={fam.gate_modules} "
          f"router_norm={fam.router_norm}", flush=True)
    return ctl
