#!/usr/bin/env python3
"""MMLU direct-arm eval for MindSkip / Router-Tuning routers (arXiv 2410.13184).

Runs the SAME direct few-shot arm as compare_programs.py --immediate
--exact_match (the vanilla-baselines bed: data/mmlu_test.jsonl, identity path,
prompt scaffold per family, --pred_confidence conf logging, resume-safe
results.shard*.jsonl rows), with MindSkip attention gating attached and the
trained routers loaded in EVAL mode (hard threshold at 0.5).

Sequence-level mask discipline: the routers pool the WHOLE sequence, so the
mask is only well-defined on a full-prefix forward. Default behaviour:
  1. one single-pass prompt forward (use_cache=False) computes the per-query
     mask; it is FROZEN for the rest of the query (one routing decision per
     sequence -- the paper's granularity);
  2. generation then runs under the frozen mask with use_cache=False (exact;
     --with_cache re-enables the KV cache, valid because the mask is constant);
  3. --no_freeze_mask instead recomputes the mask at every cache-free decode
     step over the current full prefix (mask may flip mid-generation; the
     per-layer ON fraction is logged as skip_frac).

Every row logs the realized per-query skip pattern: `skip_layers` (MoD layers
whose attention was gated OFF on the prompt pass), `mindskip_capacity`, and
`skip_frac` per layer across all of the query's forwards.

--no_mindskip runs the plain direct arm through the identical code path (the
control arm; keeps the KV cache like the original bed).

Prompt construction, scoring and the row schema mirror compare_programs.py
line-for-line so existing verdict scripts work unchanged; `load_problems` /
`fields` are imported from it, and the scaffold table is mirrored verbatim in
`scaffold_kit` (it lives inside compare_programs.main's locals, so it cannot
be imported).
"""
import argparse
import glob
import json
import math
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from compare_programs import ANSWER_PREFILL, fields, load_problems  # noqa: E402


def scaffold_kit(scaffold):
    """Verbatim mirror of the scaffold block in compare_programs.main."""
    SC_IMM_TEMPLATE_KW = {}
    if scaffold == "raw":
        SC_PREFILL = "The final answer is \\boxed{"
        SC_COT_FORCE = "\n\nThe final answer is \\boxed{"
        SC_COT_TEMPLATE_KW = {}
    elif scaffold == "plain":
        SC_PREFILL = "The final answer is \\boxed{"
        SC_COT_FORCE = "\n\nThe final answer is \\boxed{"
        SC_COT_TEMPLATE_KW = {}
    elif scaffold == "gemma4":
        SC_PREFILL = "The final answer is \\boxed{"
        SC_COT_FORCE = "\n<channel|>\n\nThe final answer is \\boxed{"
        SC_COT_TEMPLATE_KW = {"enable_thinking": True}
    elif scaffold == "ministral3_sys":
        SC_PREFILL = "The final answer is \\boxed{"
        SC_COT_FORCE = "[/THINK]\n\nThe final answer is \\boxed{"
        SC_COT_TEMPLATE_KW = {}
    elif scaffold == "ministral3":
        SC_PREFILL = "[THINK][/THINK]The final answer is \\boxed{"
        SC_COT_FORCE = "[/THINK]\n\nThe final answer is \\boxed{"
        SC_COT_TEMPLATE_KW = {}
    elif scaffold == "smollm3":
        SC_PREFILL = "The final answer is \\boxed{"
        SC_COT_FORCE = "\n</think>\n\nThe final answer is \\boxed{"
        SC_COT_TEMPLATE_KW = {"enable_thinking": True}
        SC_IMM_TEMPLATE_KW = {"enable_thinking": False}
    elif scaffold == "qwen3":
        SC_PREFILL = "The final answer is \\boxed{"
        SC_COT_FORCE = "\n</think>\n\nThe final answer is \\boxed{"
        SC_COT_TEMPLATE_KW = {"enable_thinking": True}
        SC_IMM_TEMPLATE_KW = {"enable_thinking": False}
    else:  # "r1"
        SC_PREFILL = ANSWER_PREFILL
        SC_COT_FORCE = "\n</think>\n\nThe final answer is \\boxed{"
        SC_COT_TEMPLATE_KW = {}
    return SC_PREFILL, SC_COT_FORCE, SC_COT_TEMPLATE_KW, SC_IMM_TEMPLATE_KW


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--routers", default=None,
                    help="routers.pt from train_mindskip.py (required unless --no_mindskip)")
    ap.add_argument("--no_mindskip", action="store_true",
                    help="control arm: identical code path, no gating attached")
    ap.add_argument("--problems", default="data/mmlu_test.jsonl")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_new_tokens", type=int, default=120)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--top_k", type=int, default=None)
    ap.add_argument("--min_p", type=float, default=None)
    ap.add_argument("--scaffold", default="r1",
                    choices=["r1", "gemma4", "qwen3", "ministral3", "ministral3_sys",
                             "plain", "raw", "smollm3"])
    ap.add_argument("--system_prompt", default=None)
    ap.add_argument("--exact_match", action="store_true",
                    help="whitespace-insensitive string match (the MMLU bed setting)")
    ap.add_argument("--pred_confidence", action="store_true")
    ap.add_argument("--k", type=int, default=None,
                    help="MoD layer count override (default: from routers.pt)")
    ap.add_argument("--no_freeze_mask", action="store_true",
                    help="recompute the mask at every cache-free decode step "
                         "instead of freezing the prompt-pass decision")
    ap.add_argument("--with_cache", action="store_true",
                    help="allow the KV cache during generation (frozen-mask mode only)")
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda",
                    help="cuda (default, bed-exact) or cpu for smoke tests")
    args = ap.parse_args(argv)

    if not args.no_mindskip and not args.routers:
        ap.error("--routers is required (or pass --no_mindskip for the control arm)")
    if args.no_freeze_mask and args.with_cache:
        ap.error("--with_cache requires the frozen mask (drop --no_freeze_mask)")

    import torch
    from llm_depth_router.model import get_model, get_tokenizer, setup_custom_path
    from llm_depth_router.mindskip import attach_mindskip

    log = lambda *a: print(*a, flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    (SC_PREFILL, _SC_COT_FORCE, _SC_COT_KW, SC_IMM_TEMPLATE_KW) = scaffold_kit(args.scaffold)

    problems = load_problems(args.problems)
    if args.limit is not None:
        problems = problems[: args.limit]

    arm_id = "full" if args.no_mindskip else "mindskip"
    work = [(i,) + fields(p, i) for i, p in enumerate(problems)]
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
    mine = [w for w in mine if (w[1], "route", 0) not in done]
    log(f"[shard {args.shard_id}/{args.num_shards}] {len(mine)} of {len(work)} items "
        f"({before - len(mine)} already done, skipped)")

    tok = get_tokenizer(args.model_path)
    model = get_model(args.model_path, device=args.device).eval()
    _cfg = model.config
    D = int(getattr(_cfg, "num_hidden_layers", 0) or _cfg.text_config.num_hidden_layers)
    setup_custom_path(model, list(range(D)))  # identity path, bed-exact execution

    ctl = None
    if not args.no_mindskip:
        meta = torch.load(args.routers, map_location="cpu", weights_only=True)["meta"]
        k = args.k if args.k is not None else len(meta["layer_indices"])
        ctl = attach_mindskip(model, k=k, threshold=meta.get("threshold", 0.5))
        ctl.load_routers(args.routers)
        model.eval()  # hard threshold in the gates
        log(f"[mindskip] routers loaded from {args.routers} "
            f"(layers {ctl.layer_indices[0]}..{ctl.layer_indices[-1]})")

    ev = None
    if not args.exact_match:
        from dart_math.eval import EvaluatorMath
        ev = EvaluatorMath(strict_extract=False, use_orig_eq_for_olympiadbench=False)
    log(f"[model] {args.model_path} depth={D} arm={arm_id} "
        f"freeze_mask={not args.no_freeze_mask} cache={args.with_cache}")

    out_path = os.path.join(args.out_dir, f"results.shard{args.shard_id}.jsonl")
    sink = open(out_path, "a")

    for (idx, pid, q, gt) in mine:
        # ---- prompt build: verbatim compare_programs --immediate ------------------
        instr = q + "\n\nGive the final answer directly."
        if args.scaffold == "raw":
            text = ((args.system_prompt + "\n\n") if args.system_prompt else "") + instr + "\n\n"
        else:
            _msgs = ([{"role": "system", "content": args.system_prompt}]
                     if args.system_prompt else []) + [{"role": "user", "content": instr}]
            text = tok.apply_chat_template(_msgs, tokenize=False,
                                           add_generation_prompt=True,
                                           **SC_IMM_TEMPLATE_KW)
        text = text + SC_PREFILL
        inputs = tok([text], return_tensors="pt").to(model.device)

        # ---- routing decision on the full prompt (single pass, cache-free) --------
        skip_layers, capacity, counters0 = [], None, None
        if ctl is not None:
            for g in ctl.gates.values():
                g.calls, g.on_sum = 0, 0.0
            with torch.no_grad():
                model(**inputs, use_cache=False)
            skip_layers = ctl.skip_pattern()
            caps = [c for c in ctl.capacities().values() if c is not None]
            capacity = sum(caps) / max(1, len(caps))
            if not args.no_freeze_mask:
                ctl.freeze()

        gk = dict(max_new_tokens=args.max_new_tokens, pad_token_id=tok.pad_token_id)
        if ctl is not None and not args.with_cache:
            gk["use_cache"] = False  # spec: cache-free single-pass forwards
        if args.temperature and args.temperature > 0:
            gk.update(do_sample=True, temperature=args.temperature, top_p=args.top_p)
            if args.top_k is not None:
                gk["top_k"] = args.top_k
            if args.min_p is not None:
                gk["min_p"] = args.min_p
        else:
            gk.update(do_sample=False)
        with torch.no_grad():
            out = model.generate(**inputs, **gk)
        ntok = int(out[0].shape[0] - inputs.input_ids.shape[1])
        resp = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

        # ---- scoring: verbatim compare_programs immediate paths --------------------
        if args.exact_match:
            raw = resp.split("}")[0] if "}" in resp else resp
            ans = " ".join(raw.strip().split())
            ok = bool(ans) and "".join(raw.split()) == "".join(str(gt).split())
        else:
            try:
                ans = str(ev.extract_ans("\\boxed{" + resp))
            except Exception:
                ans = ""
            try:
                ok = bool(ev.eq(gt, ans)) if ans else False
            except Exception:
                ok = False

        rec = {"id": pid, "arm": "route", "sample": 0, "correct": ok, "answer": ans,
               "gt": gt, "mode": "immediate", "n_exec": D, "n_distinct": D,
               "n_repeat": 0, "resp_tokens": ntok,
               "hit_cap": ntok >= args.max_new_tokens, "n_forced": 0,
               "route_id": arm_id, "route_type": arm_id}
        if ctl is not None:
            rec["skip_layers"] = skip_layers
            rec["n_mod_layers"] = len(ctl.layer_indices)
            rec["mindskip_capacity"] = round(capacity, 4)
            rec["mask_source"] = "prompt_frozen" if not args.no_freeze_mask else "per_step"

        # ---- --pred_confidence: verbatim compare_programs immediate variant --------
        if args.pred_confidence and ans:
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
                _ltk = getattr(args, "_ltk_ok", None)
                if _ltk is None:
                    import inspect
                    try:
                        _ltk = "logits_to_keep" in inspect.signature(model.forward).parameters
                    except (ValueError, TypeError):
                        _ltk = False
                    args._ltk_ok = _ltk
                kw_c = dict(input_ids=ids_c, attention_mask=torch.ones_like(ids_c),
                            use_cache=False)
                if _ltk:
                    kw_c["logits_to_keep"] = int(ids_c.shape[1] - (p0 - 1))
                with torch.no_grad():
                    oc = model(**kw_c)
                _off = 0 if _ltk else p0 - 1
                lpc = torch.log_softmax(oc.logits[0, _off: _off + n_span].float(), dim=-1)
                tgt = ids_c[0, p0: p0 + n_span]
                sc = float(lpc.gather(1, tgt.unsqueeze(1)).squeeze(1).sum())
                rec.update(ans_logprob_sum=round(sc, 6), ans_ntok=n_span,
                           ans_conf=round(math.exp(sc / max(1, n_span)), 6))
            except Exception as e:
                rec["ans_conf_error"] = str(e)[:80]

        if ctl is not None:
            rec["skip_frac"] = {str(i): round(1.0 - (g.on_sum / g.calls), 4)
                                for i, g in ctl.gates.items() if getattr(g, "calls", 0)}
            ctl.unfreeze()

        sink.write(json.dumps(rec) + "\n")
        sink.flush()
        os.fsync(sink.fileno())
        log(f"  idx={idx} id={pid} arm={arm_id} skip={skip_layers} "
            f"ans={ans!r} correct={ok} toks={ntok}")

    sink.close()
    log(f"[shard {args.shard_id}] wrote -> {out_path}")


if __name__ == "__main__":
    sys.exit(main())
