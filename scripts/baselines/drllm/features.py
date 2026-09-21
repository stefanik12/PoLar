#!/usr/bin/env python3
"""Dr.LLM teacher-forced feature extraction.

For every labeled sample (label_gen.py output) run ONE forward pass along the
labeled path -- layer l executes y_l in {0,1,2} times -- and capture, for EVERY
layer l (including skipped ones), the windowed mean-pool of its incoming hidden
state H^(l-1) over PROMPT tokens: W=8 contiguous windows, mean per window,
giving an (L, 8, d) fp16 block per sample.

The forced execution rides the model's own custom-path forward patch through
llm_depth_router.drllm.LayerRouterDriver (identity path + per-layer shims), so
mask/rope/per-layer-input machinery is exactly the family patch's.  bs=1,
use_cache=False.

Output: <out>/features.shard{K}of{N}.pt with
  features  fp16 tensor [n, L, 8, d]
  labels    int8 tensor [n, L]
  dataset / improved / question / sha1 lists
  meta      model_path, scaffold, is_instruct, num_windows, hidden_size
"""
import argparse
import glob
import hashlib
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
for _p in (_REPO, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def load_label_rows(patterns):
    rows = []
    for pat in patterns:
        files = sorted(glob.glob(pat)) or ([pat] if os.path.exists(pat) else [])
        if not files:
            raise FileNotFoundError(f"no label files match {pat!r}")
        for path in files:
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--labels", nargs="+", required=True,
                    help="label jsonl file(s) or glob(s) from label_gen.py")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None, help="smoke-test cap")
    args = ap.parse_args(argv)

    log = lambda *a: print(*a, flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(
        args.out_dir, f"features.shard{args.shard}of{args.num_shards}.pt")
    if os.path.exists(out_path):
        log(f"{out_path} exists -- nothing to do")
        return 0

    rows = load_label_rows(args.labels)
    # dedup by question (their train.py `if question in qs: continue`)
    seen, uniq = set(), []
    for r in rows:
        h = hashlib.sha1(r["question"].encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        r["sha1"] = h
        uniq.append(r)
    mine = [r for j, r in enumerate(uniq) if j % args.num_shards == args.shard]
    if args.limit is not None:
        mine = mine[: args.limit]
    log(f"[labels] {len(rows)} rows, {len(uniq)} unique questions, "
        f"shard {args.shard}/{args.num_shards} -> {len(mine)}")

    import torch
    from llm_depth_router.model import get_model, get_tokenizer
    from llm_depth_router import drllm

    tok = get_tokenizer(args.model_path)
    model = get_model(args.model_path, device=args.device).eval()
    stack = drllm.resolve_text_stack(model)
    stack.loop_safe = False  # cache-free forwards; remapping is irrelevant
    L = len(stack.layers)
    d = int(stack.config.hidden_size)

    feats, labels, datasets, improved, questions, sha1s = [], [], [], [], [], []
    for i, r in enumerate(mine):
        y = [int(v) for v in r["labels"]]
        if len(y) != L:
            raise ValueError(
                f"label vector of length {len(y)} for a model with {L} layers "
                f"-- labels were generated for a different depth")
        text = drllm.render_label_prompt(tok, r["question"],
                                         bool(r.get("is_instruct", True)),
                                         r.get("scaffold", "none"))
        inputs = tok(text, return_tensors="pt").to(model.device)
        driver = drllm.LayerRouterDriver(model, mode="forced", counts=y, capture=True)
        with torch.no_grad(), driver:
            model(**inputs, use_cache=False)
        feats.append(driver.feature_block())          # (L, 8, d) fp16 cpu
        labels.append(torch.tensor(y, dtype=torch.int8))
        datasets.append(r.get("dataset", ""))
        improved.append(bool(r.get("improved", False)))
        questions.append(r["question"])
        sha1s.append(r["sha1"])
        if i % 50 == 0:
            log(f"  {i}/{len(mine)} prompts featurized "
                f"(seq len {int(inputs.input_ids.shape[1])})")

    payload = {
        "features": torch.stack(feats, dim=0) if feats else
        torch.empty(0, L, drllm.NUM_WINDOWS, d, dtype=torch.float16),
        "labels": torch.stack(labels, dim=0) if labels else
        torch.empty(0, L, dtype=torch.int8),
        "dataset": datasets, "improved": improved,
        "question": questions, "sha1": sha1s,
        "meta": {"model_path": args.model_path, "num_layers": L,
                 "hidden_size": d, "num_windows": drllm.NUM_WINDOWS,
                 "pooling": "prompt-tokens-only, W=8 contiguous windows, mean"},
    }
    tmp = out_path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, out_path)
    log(f"[done] {payload['features'].shape} -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
