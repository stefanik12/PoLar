#!/usr/bin/env python3
"""Dr.LLM routed MMLU arm on our bed.

Two phases per item (bs=1, use_cache=False throughout):
  1. DECISION PASS -- one forward over the full immediate-mode prompt (chat
     scaffold + "The final answer is \\boxed{" prefill) with the trained
     routers active: at each layer, pool the current hidden states over the
     full sequence into W=8 contiguous windows, average the per-window router
     logits, ARGMAX -> execute the block 0/1/2 times.  Decisions are made
     sequentially on H^(l-1) exactly as in the Dr.LLM forward.
  2. GENERATION -- the realized per-layer decisions are frozen into a custom
     path (single-pass routing: NO per-step re-decision at decode, one of the
     released code's booby traps) and the answer is generated exactly like the
     direct arm in compare_programs.py --immediate --exact_match, including
     ans_conf logging.

Rows land in <out_dir>/results.shard{N}.jsonl with the compare_programs schema
(id/arm/sample/correct/answer/gt/mode/n_exec/...) plus the realized per-layer
"decisions" list; resume is keyed (id, arm, sample) like compare_programs.
"""
import argparse
import glob
import json
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
for _p in (_REPO, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# immediate-mode prompt scaffolds: (prefill, chat-template kwargs); mirrors the
# scaffold table inside compare_programs.main (local there, so copied).
SCAFFOLDS = {
    "r1": ("</think>\n\nThe final answer is \\boxed{", {}),
    "plain": ("The final answer is \\boxed{", {}),
    "raw": ("The final answer is \\boxed{", {}),  # no chat template
    "gemma4": ("The final answer is \\boxed{", {}),
    "qwen3": ("The final answer is \\boxed{", {"enable_thinking": False}),
    "smollm3": ("The final answer is \\boxed{", {"enable_thinking": False}),
    "ministral3": ("[THINK][/THINK]The final answer is \\boxed{", {}),
    "ministral3_sys": ("The final answer is \\boxed{", {}),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--routers", required=True, help="routers.pt from train_router.py")
    ap.add_argument("--problems", default="data/mmlu_test.jsonl")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--scaffold", default="r1", choices=sorted(SCAFFOLDS))
    ap.add_argument("--system_prompt", default=None)
    ap.add_argument("--max_new_tokens", type=int, default=120)
    ap.add_argument("--k", type=int, default=1, help="samples per problem")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0 = greedy (deterministic routed arm); use 0.6/0.95 "
                         "to mirror a sampled direct arm")
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--pred_confidence", action="store_true",
                    help="record ans_conf (geometric-mean token prob of the "
                         "generated answer span), as in compare_programs")
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    log = lambda *a: print(*a, flush=True)
    os.makedirs(args.out_dir, exist_ok=True)

    import torch
    import compare_programs as cp  # reuse the direct arm's loaders
    from llm_depth_router.model import get_model, get_tokenizer, setup_custom_path
    from llm_depth_router import drllm

    problems = cp.load_problems(args.problems)
    if args.limit is not None:
        problems = problems[: args.limit]

    work = []
    for i, p in enumerate(problems):
        pid, q, gt = cp.fields(p, i)
        for s in range(args.k):
            work.append((i, pid, q, gt, s))
    mine = [w for j, w in enumerate(work) if j % args.num_shards == args.shard_id]

    # resume: same (id, arm, sample) key as compare_programs
    done = set()
    for rf in glob.glob(os.path.join(args.out_dir, "results.shard*.jsonl")):
        with open(rf) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    done.add((str(r["id"]), r["arm"], int(r["sample"])))
                except (json.JSONDecodeError, KeyError):
                    pass
    before = len(mine)
    mine = [w for w in mine if (w[1], "drllm", w[4]) not in done]
    log(f"[shard {args.shard_id}/{args.num_shards}] {len(mine)} of {len(work)} "
        f"work items ({before - len(mine)} already done, skipped)")

    ck = torch.load(args.routers, map_location="cpu", weights_only=False)
    tok = get_tokenizer(args.model_path)
    model = get_model(args.model_path, device=args.device).eval()
    model.model.loop_safe = True
    _cfg = model.config
    D = int(getattr(_cfg, "num_hidden_layers", 0)
            or _cfg.text_config.num_hidden_layers)
    d = int(ck["hidden_size"])
    if int(ck["num_layers"]) != D:
        raise ValueError(f"routers were trained for {ck['num_layers']} layers, "
                         f"model has {D}")
    routers = drllm.make_routers(D, d).float()  # kept on CPU: device_map-proof,
    routers.load_state_dict(ck["state_dict"])   # decision cost is negligible
    routers.eval()
    log(f"[model] {args.model_path} depth={D} | routers {args.routers} "
        f"(n_c={ck.get('class_counts')})")

    prefill, tmpl_kw = SCAFFOLDS[args.scaffold]
    out_path = os.path.join(args.out_dir, f"results.shard{args.shard_id}.jsonl")
    sink = open(out_path, "a")

    for (idx, pid, q, gt, s) in mine:
        instr = q + "\n\nGive the final answer directly."
        if args.scaffold == "raw":
            text = ((args.system_prompt + "\n\n") if args.system_prompt else "") \
                + instr + "\n\n" + prefill
        else:
            msgs = ([{"role": "system", "content": args.system_prompt}]
                    if args.system_prompt else []) + [{"role": "user", "content": instr}]
            text = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, **tmpl_kw) + prefill
        inputs = tok([text], return_tensors="pt").to(model.device)

        # --- phase 1: sequential routing decisions on the prompt prefill ---
        driver = drllm.LayerRouterDriver(model, mode="routed", routers=routers)
        with torch.no_grad(), driver:
            model(input_ids=inputs.input_ids,
                  attention_mask=inputs.attention_mask, use_cache=False)
        decisions = [int(x) for x in driver.decisions]
        path = drllm.labels_to_path(decisions)
        if not path:
            log(f"  WARNING id={pid}: router skipped every layer")

        # --- phase 2: frozen path, direct-arm generation (immediate mode) ---
        setup_custom_path(model, path)
        gk = dict(max_new_tokens=args.max_new_tokens, pad_token_id=tok.pad_token_id,
                  use_cache=False)
        if args.temperature and args.temperature > 0:
            gk.update(do_sample=True, temperature=args.temperature, top_p=args.top_p)
        else:
            gk.update(do_sample=False)
        with torch.no_grad():
            out = model.generate(**inputs, **gk)
        ntok = int(out[0].shape[0] - inputs.input_ids.shape[1])
        resp = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

        # exact_match immediate extraction (compare_programs)
        raw = resp.split("}")[0] if "}" in resp else resp
        ans = " ".join(raw.strip().split())
        ok = bool(ans) and "".join(raw.split()) == "".join(str(gt).split())

        n_exec = len(path)
        rec = {"id": pid, "arm": "drllm", "sample": s, "correct": ok, "answer": ans,
               "gt": gt, "mode": "immediate", "n_exec": n_exec,
               "n_distinct": len(set(path)), "n_repeat": n_exec - len(set(path)),
               "resp_tokens": ntok, "hit_cap": ntok >= args.max_new_tokens,
               "n_forced": 0, "decisions": decisions,
               "route_id": "drllm", "route_type": "drllm"}

        if args.pred_confidence and ans:
            # compare_programs' immediate-mode ans_conf block
            try:
                gen = out[0][inputs.input_ids.shape[1]:]
                stop = None
                for j in range(gen.shape[0]):
                    if "}" in tok.decode(gen[: j + 1])[-2:]:
                        stop = j + 1
                        break
                span = gen[: stop] if stop else gen
                ids_c = out[0].unsqueeze(0)
                p0 = int(inputs.input_ids.shape[1])
                n_span = int(span.shape[0])
                with torch.no_grad():
                    oc = model(input_ids=ids_c, attention_mask=torch.ones_like(ids_c),
                               use_cache=False)
                lpc = torch.log_softmax(oc.logits[0, p0 - 1: p0 - 1 + n_span].float(),
                                        dim=-1)
                tgt = ids_c[0, p0: p0 + n_span]
                sc = float(lpc.gather(1, tgt.unsqueeze(1)).squeeze(1).sum())
                rec.update(ans_logprob_sum=round(sc, 6), ans_ntok=n_span,
                           ans_conf=round(math.exp(sc / max(1, n_span)), 6))
            except Exception as e:
                rec["ans_conf_error"] = str(e)[:80]

        sink.write(json.dumps(rec) + "\n")
        sink.flush()
        os.fsync(sink.fileno())
        log(f"  idx={idx} id={pid} s={s} exec={n_exec} rep={rec['n_repeat']} "
            f"skip={decisions.count(0)} loop={decisions.count(2)} "
            f"ans={ans!r} correct={ok} toks={ntok}")

    sink.close()
    log(f"[shard {args.shard_id}] wrote -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
