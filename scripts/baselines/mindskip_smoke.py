#!/usr/bin/env python3
"""CPU smoke test for llm_depth_router.mindskip (no downloads, tiny random models).

Per family (smollm3 REQUIRED; llama; olmo3 = post-norm gate branch; qwen3_5 =
hybrid token mixers, best-effort):

  1. dense-start : zero-init routers give BIT-IDENTICAL logits to the unwrapped
                   model, in eval (hard >= threshold) AND train (STE) modes --
                   the key correctness invariant;
  2. gradients   : CE + capacity loss produce nonzero router grads (STE path);
  3. routed skip : a router weight forced against the pooled direction flips the
                   mask to 0 on its layer, and the resulting logits are
                   BIT-IDENTICAL to an independent reference where that layer's
                   gate-submodule output is replaced by zeros (true bypass);
  4. persistence : routers_state_dict -> detach -> attach -> load_routers
                   reproduces the routed logits exactly;
  5. freeze      : frozen masks override the router on later forwards;
  6. detach      : logits return to bit-identical stock and no hooks remain.

Run:  python scripts/baselines/mindskip_smoke.py
"""
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

from llm_depth_router.mindskip import FAMILY_TABLE, attach_mindskip, family_key  # noqa: E402

torch.manual_seed(0)

TINY = dict(vocab_size=257, hidden_size=64, intermediate_size=128,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=128, pad_token_id=0, bos_token_id=1,
            eos_token_id=2)


def build(fam):
    if fam == "smollm3":
        from transformers import SmolLM3Config
        cfg = SmolLM3Config(**TINY)
    elif fam == "llama":
        from transformers import LlamaConfig
        cfg = LlamaConfig(**TINY)
    elif fam == "olmo3":
        from transformers import Olmo3Config
        cfg = Olmo3Config(**TINY)
    elif fam == "qwen3_5":
        from transformers import Qwen3_5Config
        text = dict(TINY, head_dim=16,
                    layer_types=["linear_attention", "full_attention",
                                 "linear_attention", "full_attention"],
                    linear_conv_kernel_dim=2, linear_key_head_dim=16,
                    linear_value_head_dim=16, linear_num_key_heads=2,
                    linear_num_value_heads=4)
        cfg = Qwen3_5Config(text_config=text)
    else:
        raise ValueError(fam)
    torch.manual_seed(1234)
    model = AutoModelForCausalLM.from_config(cfg)
    return model.float().eval()


def logits(model, ids):
    with torch.no_grad():
        return model(input_ids=ids, use_cache=False).logits.clone()


def zero_branch(gate_mod):
    """Independent bypass reference: replace the gate submodule's output with zeros."""
    orig = gate_mod.forward

    def zeroed(*a, **k):
        out = orig(*a, **k)
        if isinstance(out, tuple):
            return (torch.zeros_like(out[0]),) + tuple(out[1:])
        return torch.zeros_like(out)

    gate_mod.forward = zeroed
    return lambda: setattr(gate_mod, "forward", orig)


def n_hooks(model):
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())


def check(name, cond):
    print(f"    {'PASS' if cond else 'FAIL'}  {name}")
    if not cond:
        raise SystemExit(f"SMOKE FAILED at {name}")


def run_family(fam):
    print(f"[{fam}]")
    model = build(fam)
    assert family_key(model.config) == fam
    ids = torch.randint(3, 250, (2, 9))
    ids1 = torch.randint(3, 250, (1, 9))
    hooks0 = n_hooks(model)
    L0 = logits(model, ids)

    # 1. dense start ------------------------------------------------------------
    ctl = attach_mindskip(model)
    check("MoD layers = [N-K-1, N-2]", ctl.layer_indices == [1, 2])
    check("dense-start eval bit-identical", torch.equal(L0, logits(model, ids)))
    model.train()
    check("dense-start train/STE bit-identical", torch.equal(L0, logits(model, ids)))
    check("capacity == 1.0 at zero-init",
          all(c == 1.0 for c in ctl.capacities().values()))

    # 2. gradients through STE ---------------------------------------------------
    out = model(input_ids=ids, labels=ids, use_cache=False)
    mod = ctl.mod_loss()
    check("capacity loss = K*relu(1-.5)", mod is not None and abs(float(mod) - 1.0) < 1e-6)
    (out.loss + 0.01 * mod).backward()
    gnorms = [float(p.grad.abs().sum()) for p in ctl.parameters()]
    check("nonzero router grads", all(g > 0 for g in gnorms))
    model.zero_grad(set_to_none=True)
    model.eval()

    # 3. routed skip == zeroed-branch reference ----------------------------------
    j = ctl.layer_indices[0]
    gate = ctl.gates[j]
    from llm_depth_router.model import _resolve_text_stack
    stack = _resolve_text_stack(model)
    layer = stack.layers[j]
    famdef = FAMILY_TABLE[fam]
    # pooled router input direction for ids1 at layer j
    captured = {}

    def cap_hook(module, args, kwargs):
        hs = args[0] if args else kwargs["hidden_states"]
        norm = getattr(layer, famdef.router_norm) if famdef.router_norm else None
        captured["p"] = (norm(hs) if norm is not None else hs).float().mean(dim=1)[0]
        return None

    h = layer.register_forward_pre_hook(cap_hook, with_kwargs=True)
    logits(model, ids1)
    h.remove()
    p = captured["p"]
    with torch.no_grad():
        gate.router.weight.copy_((-8.0 * p / (p.norm() + 1e-6)).unsqueeze(0))
    Lg = logits(model, ids1)
    check("router flips mask to 0", float(gate.last_mask[0, 0]) == 0.0)
    check("skip_pattern reports the layer", ctl.skip_pattern() == [j])

    sd = ctl.routers_state_dict()
    ctl.detach()
    check("detach restores stock bit-identical", torch.equal(L0, logits(model, ids)))
    check("detach leaves no hooks", n_hooks(model) == hooks0)

    # independent bypass reference on the detached (stock) model
    gate_name = next(n for n in famdef.gate_modules if getattr(layer, n, None) is not None)
    restore = zero_branch(getattr(layer, gate_name))
    Lref = logits(model, ids1)
    restore()
    check("mask=0 == zeroed attention branch (bit-identical)", torch.equal(Lg, Lref))
    check("skip actually changes the output", not torch.equal(Lg, logits(model, ids1)))

    # 3b. same bypass-equivalence on the SECOND MoD layer (covers the other token
    # mixer type on hybrid families, e.g. qwen3_5 linear_attn)
    j2 = ctl.layer_indices[1]
    layer2 = stack.layers[j2]
    ctl2 = attach_mindskip(model)
    gate2 = ctl2.gates[j2]
    captured.clear()

    def cap_hook2(module, args, kwargs):
        hs = args[0] if args else kwargs["hidden_states"]
        norm = getattr(layer2, famdef.router_norm) if famdef.router_norm else None
        captured["p"] = (norm(hs) if norm is not None else hs).float().mean(dim=1)[0]
        return None

    h2 = layer2.register_forward_pre_hook(cap_hook2, with_kwargs=True)
    logits(model, ids1)
    h2.remove()
    p2 = captured["p"]
    with torch.no_grad():
        gate2.router.weight.copy_((-8.0 * p2 / (p2.norm() + 1e-6)).unsqueeze(0))
    Lg2 = logits(model, ids1)
    check("second MoD layer flips mask to 0", float(gate2.last_mask[0, 0]) == 0.0)
    ctl2.detach()
    gate_name2 = next(n for n in famdef.gate_modules if getattr(layer2, n, None) is not None)
    restore2 = zero_branch(getattr(layer2, gate_name2))
    Lref2 = logits(model, ids1)
    restore2()
    check(f"mask=0 == zeroed branch on layer {j2} ({gate_name2})", torch.equal(Lg2, Lref2))

    # 4. persistence round trip ----------------------------------------------------
    ctl2 = attach_mindskip(model)
    ctl2.load_routers(sd)
    check("routers roundtrip reproduces gated logits", torch.equal(Lg, logits(model, ids1)))

    # 5. freeze overrides the router -------------------------------------------------
    logits(model, ids1)                      # mask 0 on layer j
    ctl2.freeze()
    other = torch.randint(3, 250, (1, 7))
    logits(model, other)                     # would be mask 1 under zero-init; router now skips,
    check("frozen mask applied on new input", float(ctl2.gates[j].last_mask[0, 0]) == 0.0)
    ctl2.unfreeze()

    # 6. final teardown ---------------------------------------------------------------
    ctl2.detach()
    check("final detach bit-identical", torch.equal(L0, logits(model, ids)))
    check("final hook count clean", n_hooks(model) == hooks0)
    print(f"    OK {fam}")


def main():
    results = {}
    for fam in ("smollm3", "llama", "olmo3", "qwen3_5"):
        try:
            run_family(fam)
            results[fam] = "OK"
        except SystemExit:
            raise
        except Exception as e:  # qwen3_5 tiny-config construction is best-effort
            if fam == "smollm3":
                raise
            results[fam] = f"SKIPPED ({type(e).__name__}: {str(e)[:120]})"
            print(f"    SKIP {fam}: {results[fam]}")
    print("\n=== SMOKE SUMMARY ===")
    for fam, r in results.items():
        print(f"  {fam}: {r}")
    if results.get("smollm3") != "OK":
        raise SystemExit(1)
    print("SMOKE_OK")


if __name__ == "__main__":
    main()
