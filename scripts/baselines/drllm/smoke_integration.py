#!/usr/bin/env python3
"""CPU integration smoke for the Dr.LLM execution driver (needs transformers).

Builds a tiny random Qwen2 checkpoint (4 layers, d=64) named so that
llm_depth_router routes it through the qwen2 custom-path patch, then checks
that LayerRouterDriver is EXACTLY equivalent to the patch it rides:

  1. forced counts == [1]*L  ==  identity custom-path forward (bit-exact)
  2. forced counts y         ==  custom-path forward of labels_to_path(y)
  3. captured features: H^(0) equals pooled embeddings; a skipped layer's
     feature block equals the next layer's (state unchanged)
  4. routed mode: realized decisions reproduce the same logits as a plain
     custom-path forward of the realized path (single-pass equivalence)
"""
import os
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
for _p in (_REPO, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch

PASS = 0


def check(name, cond, detail=""):
    global PASS
    if not cond:
        print(f"  [FAIL] {name}" + (f" -- {detail}" if detail else ""))
        raise AssertionError(name)
    PASS += 1
    print(f"  [ok] {name}" + (f" -- {detail}" if detail else ""))


def main():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2,
                      vocab_size=128, max_position_embeddings=512)
    tiny = Qwen2ForCausalLM(cfg)
    # the dir name routes model.py's key matcher to the qwen2 patch
    md = os.path.join(tempfile.mkdtemp(), "DeepSeek-R1-Distill-Qwen-7B")
    tiny.save_pretrained(md)

    from llm_depth_router.model import get_model, setup_custom_path
    from llm_depth_router import drllm

    model = get_model(md, device="cpu").eval()
    L, d = cfg.num_hidden_layers, cfg.hidden_size
    ids = torch.randint(0, cfg.vocab_size, (1, 37))

    def path_logits(path):
        setup_custom_path(model, path)
        with torch.no_grad():
            return model(input_ids=ids, use_cache=False).logits

    print("[1] forced [1]*L == identity custom path")
    ref = path_logits(list(range(L)))
    drv = drllm.LayerRouterDriver(model, mode="forced", counts=[1] * L, capture=True)
    with torch.no_grad(), drv:
        out = model(input_ids=ids, use_cache=False).logits
    check("bit-exact identity", torch.equal(out, ref),
          f"max|d|={float((out - ref).abs().max()):.2e}")

    print("[2] forced counts y == custom path labels_to_path(y)")
    y = [0, 1, 2, 1]
    ref = path_logits(drllm.labels_to_path(y))  # [1, 2, 2, 3]
    drv2 = drllm.LayerRouterDriver(model, mode="forced", counts=y, capture=True)
    with torch.no_grad(), drv2:
        out = model(input_ids=ids, use_cache=False).logits
    check("bit-exact forced path", torch.equal(out, ref),
          f"path={drllm.labels_to_path(y)}")

    print("[3] captured features")
    fb = drv2.feature_block()
    check("shape (L, 8, d)", fb.shape == (L, 8, d), f"{tuple(fb.shape)}")
    check("fp16", fb.dtype == torch.float16)
    with torch.no_grad():
        emb = model.model.embed_tokens(ids)[0]
    want0 = drllm.window_pool(emb, pad_to=8).to(torch.float16)
    check("H^(0) == pooled embeddings", torch.equal(fb[0], want0))
    check("skipped layer leaves state unchanged (feat[0]==feat[1] for y0=0)",
          torch.equal(fb[0], fb[1]))
    check("executed layer changes state (feat[1]!=feat[2])",
          not torch.equal(fb[1], fb[2]))

    print("[4] routed mode == frozen realized path")
    torch.manual_seed(1)
    routers = drllm.make_routers(L, d).float()
    # give the routers non-trivial (random) preferences
    for r in routers:
        torch.nn.init.normal_(r.linear2.bias, std=0.5)
    drv3 = drllm.LayerRouterDriver(model, mode="routed", routers=routers)
    with torch.no_grad(), drv3:
        routed = model(input_ids=ids, use_cache=False).logits
    decisions = [int(x) for x in drv3.decisions]
    check("decisions recorded for every layer, in {0,1,2}",
          all(x in (0, 1, 2) for x in decisions), f"{decisions}")
    realized = drllm.labels_to_path(decisions)
    ref = path_logits(realized)
    check("routed forward == custom path of realized decisions",
          torch.equal(routed, ref), f"realized={realized}")
    check("window-averaged logits logged", all(
        v is not None and len(v) == 3 for v in drv3.logits))

    # shims removed cleanly: identity forward again matches the phase-1 ref
    ref2 = path_logits(list(range(L)))
    with torch.no_grad():
        setup_custom_path(model, list(range(L)))
        again = model(input_ids=ids, use_cache=False).logits
    check("driver uninstalls cleanly", torch.equal(again, ref2))

    print(f"\nINTEGRATION SMOKE PASSED ({PASS} checks)")


if __name__ == "__main__":
    main()
