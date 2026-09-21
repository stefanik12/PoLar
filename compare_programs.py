#!/usr/bin/env python3
"""Single-shot capability comparison: standard full-depth inference vs inference
with skip-only programs vs inference with skip+loop ("circular") programs.

For each problem and each arm we sample K single-shot generations (one program
each) and record correctness. Reports pass@1 (mean correct) and pass@K (any
correct) per arm -- the latter captures the paper's "a shorter/looped program
can match or *correct* the full model" claim.

Arms:
  full  : identity path [0..D-1]  (== standard full-model inference)
  skip  : a monotonic subset of layers (skips only, no repeats)
  loop  : skips AND repeats (circular); requires loop-safe execution

Data-parallel: shard the flat (problem, arm, sample) work list across GPUs.
"""
import argparse, glob, json, math, os, random, re, sys
from typing import List

ANSWER_PREFILL = "</think>\n\nThe final answer is \\boxed{"  # forces an immediate boxed answer


def load_problems(path):
    out = []
    with open(path) as f:
        if path.endswith(".jsonl"):
            out = [json.loads(l) for l in f if l.strip()]
        else:
            d = json.load(f)
            out = d if isinstance(d, list) else d.get("samples", list(d.values()))
    return out


def fields(p, idx):
    pid = str(p.get("id", p.get("problem_id", idx)))
    q = p.get("question") or p.get("problem") or p.get("prompt") or ""
    gt = p.get("answer")
    if gt is None:
        gt = p.get("gt_ans") or p.get("ground_truth") or ""
    return pid, str(q), str(gt)


def sample_program(D, arm, rng, p_skip, p_loop, min_keep) -> List[int]:
    """full -> identity; skip -> monotonic subset; loop -> subset with repeats."""
    if arm == "full":
        return list(range(D))
    path, kept = [], 0
    for i in range(D):
        remaining = D - 1 - i
        # force keep if we cannot otherwise reach min_keep distinct layers
        force = (kept + remaining + 1) <= min_keep
        if not force and rng.random() < p_skip:
            continue
        path.append(i)
        kept += 1
        if arm == "loop" and rng.random() < p_loop:
            path.append(i)  # size-1 loop: execute this layer twice in a row
    if not path:
        path = list(range(D))
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_path", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
    ap.add_argument("--problems", default="data/aimo-2026-reference.jsonl")
    ap.add_argument("--out_dir", default=os.path.expanduser("~/polar_out/compare"))
    ap.add_argument("--k", type=int, default=8, help="samples per (problem, arm)")
    ap.add_argument("--arms", default="full,skip,loop")
    ap.add_argument("--max_new_tokens", type=int, default=16384)
    ap.add_argument("--no_think", action="store_true",
                    help="close the <think> block right away so the model answers directly "
                         "(no chain-of-thought). Pair with a small --max_new_tokens (e.g. 64).")
    ap.add_argument("--immediate", action="store_true",
                    help="forced single-step prediction: close <think> AND prefill the answer "
                         "scaffold ('...\\boxed{') so the model commits a number immediately, "
                         "no reasoning. Pair with a tiny --max_new_tokens (e.g. 16).")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--top_k", type=int, default=None,
                    help="sampling top_k (model cards: Qwen3 recommends 20)")
    ap.add_argument("--min_p", type=float, default=None,
                    help="sampling min_p (model cards: Qwen3 recommends 0)")
    ap.add_argument("--p_skip", type=float, default=0.15)
    ap.add_argument("--p_loop", type=float, default=0.15)
    ap.add_argument("--min_keep", type=int, default=None, help="min distinct kept layers (default ceil(0.5 D))")
    ap.add_argument("--route_map", default=None,
                    help="JSON {problem_id: route_id}. With --routes_file: evaluate "
                         "each problem under ONLY its mapped route (e.g. the per-task "
                         "route frozen by a previous fitting run) instead of the whole "
                         "pool. Problems absent from the map are skipped.")
    ap.add_argument("--routes_file", default=None,
                    help="JSON list of explicit routes [{id,type,path}]. When set, evaluates "
                         "EACH route on EACH problem once (ignores --arms/--k) — for comparing a "
                         "fixed route pool across datasets. Use --temperature 0 for determinism.")
    ap.add_argument("--task", default="math", choices=["math", "arc_mc"],
                    help="'arc_mc' = multiple-choice textual ARC (prep_arc.py): one "
                         "forward pass per option ordering, letter-match scoring.")
    ap.add_argument("--choice_letters", default="ABCD")
    ap.add_argument("--mc_consistency", type=int, default=3,
                    help="option-order variants that must ALL be right (1 = none)")
    ap.add_argument("--arc_cot", action="store_true",
                    help="arc_mc: answer WITH chain-of-thought reasoning instead of a "
                         "forced single-step choice, then extract the letter (or a grid "
                         "matched to the options). The conventional baseline that "
                         "contextualises what depth reallocation buys. Costs one full "
                         "generation per option ordering; pair with --max_new_tokens.")
    ap.add_argument("--full_evidence", action="store_true",
                    help="arc_mc: score EVERY option ordering (no short-circuit) and "
                         "record the forced-choice probability and margin per program, "
                         "not just pass/fail. Needed to rank candidate programs on a "
                         "continuous scale; costs --mc_consistency forwards per program.")
    ap.add_argument("--use_verify_variants", action="store_true",
                    help="score against the HELD-OUT option orderings instead of the "
                         "ones used for selection -- the lucky-guess control")
    ap.add_argument("--gold_evidence", action="store_true",
                    help="math: instead of decoding, teacher-force the gold answer "
                         "after the immediate '\\boxed{' prefill and record its "
                         "logprob (one forward pass, no generation) -- the free-form "
                         "analogue of arc_mc's forced-choice p_gold, for ranking "
                         "candidate programs on demo problems whose gold is known. "
                         "Implies --immediate; math task only.")
    ap.add_argument("--cot_gold_evidence", action="store_true",
                    help="math CoT: after generating the reasoning under the active "
                         "route, append the answer scaffold + the GOLD answer to the "
                         "generated tokens and record the gold's logprob (one extra "
                         "forward pass) -- continuous route-fitting evidence "
                         "conditioned on route-generated reasoning. Records correctness "
                         "too (implies --exact_match); not compatible with --immediate.")
    ap.add_argument("--exact_match", action="store_true",
                    help="math path: score by whitespace-insensitive exact string "
                         "match of the text before the closing '}' instead of "
                         "EvaluatorMath -- for non-numeric answers (e.g. BIG-bench "
                         "list_functions outputs like '[5, 0]'), which the math "
                         "evaluator would mangle.")
    ap.add_argument("--pred_confidence", action="store_true",
                    help="math decode paths: also record the model's confidence in its "
                         "OWN answer (ans_conf = geometric-mean token probability). "
                         "Immediate: logprobs of the generated answer tokens up to the "
                         "closing brace. CoT: one extra forward that self-forces the "
                         "extracted answer after the generated reasoning. Enables "
                         "offline fusion/switching strategies over prediction logs.")
    ap.add_argument("--save_resp", action="store_true",
                    help="also record the generated text and its token ids. Needed to "
                         "teacher-force a CoT afterwards (branch 3): re-tokenizing decoded "
                         "text can shift token boundaries, and anchor positions must be exact.")
    ap.add_argument("--system_prompt", default=None,
                    help="prepend a system message to every chat prompt. For models whose "
                         "chat template injects reasoning instructions only when no system "
                         "prompt is present (e.g. Ministral-3-Reasoning), this is the "
                         "supported way to request a direct answer.")
    ap.add_argument("--scaffold", default="r1", choices=["r1", "gemma4", "qwen3", "ministral3", "ministral3_sys", "plain", "raw", "smollm3"],
                    help="prompt scaffold family: 'r1' = DeepSeek-R1 think-tags "
                         "(</think> + boxed prefill); 'gemma4' = Gemma-4 channel "
                         "format (thinking-off template for immediate, "
                         "enable_thinking + <channel|> forcing for CoT).")
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)

    if args.gold_evidence:
        if args.task != "math":
            ap.error("--gold_evidence is a math-path mode (use --full_evidence for arc_mc)")
        args.immediate = True  # evidence is only meaningful on the '\boxed{' scaffold
    if args.cot_gold_evidence:
        if args.task != "math" or args.immediate or args.gold_evidence:
            ap.error("--cot_gold_evidence is a math CoT mode (no --immediate/--gold_evidence)")
        args.exact_match = True

    import torch
    from llm_depth_router.model import get_model, get_tokenizer, setup_custom_path

    SC_IMM_TEMPLATE_KW = {}
    if args.scaffold == "raw":
        # base checkpoints without a chat template: plain-text few-shot continuation
        SC_PREFILL = "The final answer is \\boxed{"
        SC_COT_FORCE = "\n\nThe final answer is \\boxed{"
        SC_COT_TEMPLATE_KW = {}
    elif args.scaffold == "plain":
        SC_PREFILL = "The final answer is \\boxed{"
        SC_COT_FORCE = "\n\nThe final answer is \\boxed{"
        SC_COT_TEMPLATE_KW = {}
    elif args.scaffold == "gemma4":
        SC_PREFILL = "The final answer is \\boxed{"
        SC_COT_FORCE = "\n<channel|>\n\nThe final answer is \\boxed{"
        SC_COT_TEMPLATE_KW = {"enable_thinking": True}
    elif args.scaffold == "ministral3_sys":
        SC_PREFILL = "The final answer is \\boxed{"
        SC_COT_FORCE = "[/THINK]\n\nThe final answer is \\boxed{"
        SC_COT_TEMPLATE_KW = {}
    elif args.scaffold == "ministral3":
        # Ministral-3-Reasoning thinks inside [THINK]...[/THINK]; an EMPTY thought
        # block is the exact analogue of R1's "</think>" immediate scaffold.
        SC_PREFILL = "[THINK][/THINK]The final answer is \\boxed{"
        SC_COT_FORCE = "[/THINK]\n\nThe final answer is \\boxed{"
        SC_COT_TEMPLATE_KW = {}
    elif args.scaffold == "smollm3":
        SC_PREFILL = "The final answer is \\boxed{"
        SC_COT_FORCE = "\n</think>\n\nThe final answer is \\boxed{"
        SC_COT_TEMPLATE_KW = {"enable_thinking": True}
        SC_IMM_TEMPLATE_KW = {"enable_thinking": False}
    elif args.scaffold == "qwen3":
        SC_PREFILL = "The final answer is \\boxed{"
        SC_COT_FORCE = "\n</think>\n\nThe final answer is \\boxed{"
        SC_COT_TEMPLATE_KW = {"enable_thinking": True}
        SC_IMM_TEMPLATE_KW = {"enable_thinking": False}
    else:
        SC_PREFILL = ANSWER_PREFILL
        SC_COT_FORCE = "\n</think>\n\nThe final answer is \\boxed{"
        SC_COT_TEMPLATE_KW = {}

    arc_mode = args.task == "arc_mc"
    log = lambda *a: print(*a, flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    arms = args.arms.split(",")

    problems = load_problems(args.problems)
    if args.limit is not None:
        problems = problems[: args.limit]

    routes = None
    if args.routes_file:
        routes = json.load(open(args.routes_file))  # [{id,type,path}, ...]
        log(f"[routes] {len(routes)} fixed routes from {args.routes_file}")

    # flat work list: (idx, pid, question, gt, label, sub)
    #   arms mode  -> label=arm,        sub=sample index
    #   routes mode-> label="route",    sub=route index
    work = []
    for i, p in enumerate(problems):
        pid, q, gt = fields(p, i)
        if routes is not None:
            if args.route_map:
                rmap = getattr(args, "_rmap", None)
                if rmap is None:
                    rmap = {str(k): v for k, v in json.load(open(args.route_map)).items()}
                    args._rmap = rmap
                    args._ridx = {str(r.get("id", j)): j for j, r in enumerate(routes)}
                mkey = str(p.get("pid", p.get("task_id", pid)))
                if mkey in rmap and rmap[mkey] in args._ridx:
                    work.append((i, pid, q, gt, "route", args._ridx[rmap[mkey]]))
            else:
                for ridx in range(len(routes)):
                    work.append((i, pid, q, gt, "route", ridx))
        else:
            for arm in arms:
                for s in range(args.k):
                    work.append((i, pid, q, gt, arm, s))
    mine = [w for j, w in enumerate(work) if j % args.num_shards == args.shard_id]

    # Resume / extensibility: skip (id, arm, sample) already present in ANY results
    # file in out_dir, so re-running with a larger --k or more problems only computes
    # the new items and never re-does or duplicates finished ones.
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
    mine = [w for w in mine if (w[1], w[4], w[5]) not in done]
    log(f"[shard {args.shard_id}/{args.num_shards}] {len(mine)} of {len(work)} work items "
        f"({before - len(mine)} already done, skipped)")

    tok = get_tokenizer(args.model_path)
    model = get_model(args.model_path, device="cuda").eval()
    model.model.loop_safe = True  # enable correct circular execution
    _cfg = model.config
    D = int(getattr(_cfg, "num_hidden_layers", 0) or _cfg.text_config.num_hidden_layers)
    min_keep = args.min_keep if args.min_keep is not None else math.ceil(0.5 * D)
    if arc_mode:
        import arc_mc

        class _PM:
            """Adapter so arc_mc.choose_letter can drive this script's raw model.

            Reproduces PathModel's immediate-mode prompt scaffold exactly, so the
            prompt ends with "\\boxed{" and the next token is the answer letter.
            """

            def __init__(self):
                self.model, self.tokenizer, self.torch = model, tok, torch

            def _build_inputs(self, question):
                instr = question + "\n\nGive the final answer directly."
                msgs = ([{"role": "system", "content": args.system_prompt}]
                        if args.system_prompt else []) + [{"role": "user", "content": instr}]
                text = self.tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False, add_generation_prompt=True,
                    **SC_IMM_TEMPLATE_KW) + SC_PREFILL
                return self.tokenizer([text], return_tensors="pt").to(self.model.device)

        if args.arc_cot and args.temperature and args.temperature > 0:
            gkw = dict(do_sample=True, temperature=args.temperature, top_p=args.top_p)
            if args.top_k is not None: gkw["top_k"] = args.top_k
            if args.min_p is not None: gkw["min_p"] = args.min_p
            arc_mc.COT_GEN_KW = gkw
        pm = _PM()
        letter_ids = arc_mc.letter_token_ids(tok, args.choice_letters)
        ev = None
        log(f"[task] arc_mc forced choice over {args.choice_letters!r} "
            f"(token ids {letter_ids}) | consistency k={args.mc_consistency}")
    else:
        from dart_math.eval import EvaluatorMath
        ev = EvaluatorMath(strict_extract=False, use_orig_eq_for_olympiadbench=False)
    log(f"[model] {args.model_path} depth={D} loop_safe=True min_keep={min_keep}")

    out_path = os.path.join(args.out_dir, f"results.shard{args.shard_id}.jsonl")
    sink = open(out_path, "a")

    for (idx, pid, q, gt, arm, s) in mine:
        if routes is not None:
            route = routes[s]
            path = list(route["path"])
            route_id, route_type = route.get("id", f"r{s}"), route.get("type", "route")
        else:
            rng = random.Random(hash((args.seed, pid, arm, s)) & 0xFFFFFFFF)
            path = sample_program(D, arm, rng, args.p_skip, args.p_loop, min_keep)
            route_id, route_type = None, None
        if arc_mode:
            p_rec = problems[idx]
            if args.use_verify_variants:
                vv = p_rec.get("verify_variants") or []
                if not vv:
                    continue
                p_rec = dict(p_rec, variants=vv)
                gt = vv[0]["answer"]
            variants = arc_mc.problem_variants(p_rec, q, gt, args.mc_consistency)
            n_exec = len(path)
            if args.arc_cot:
                # Conventional chain-of-thought on the SAME items and the SAME
                # k-ordering consistency rule, so the number is directly comparable to
                # the forced-choice programs -- but each ordering costs a generation.
                d = arc_mc.score_variants_cot(model, tok, torch, variants, path,
                                              max_new_tokens=args.max_new_tokens,
                                              letters=args.choice_letters,
                                              letter_ids=letter_ids)
                ok, picks = d["correct"], d["picks"]
                ans = f"{''.join(picks)}|{d['golds']}"
            elif args.full_evidence:
                # Score every ordering and keep the forced-choice probabilities, so a
                # selector can rank programs continuously instead of on a pass/fail bit.
                # Costs k forwards instead of ~1 (no short-circuit).
                d = arc_mc.score_variants_full(pm, variants, path,
                                               args.choice_letters, letter_ids)
                ok, picks = d["correct"], d["picks"]
                ans = f"{''.join(picks)}|{d['golds']}"
            else:
                ok, ans, picks = arc_mc.score_variants(pm, variants, path,
                                                       args.choice_letters, letter_ids)
                d = None
            rec = {"id": pid, "arm": arm, "sample": s, "correct": ok, "answer": ans,
                   "gt": gt, "mode": "arc_mc", "n_exec": n_exec,
                   "n_distinct": len(set(path)), "n_repeat": n_exec - len(set(path)),
                   "picks": picks, "n_variants": len(variants),
                   "resp_tokens": 0, "hit_cap": False}
            if d is not None and args.arc_cot:
                rec.update(n_pass=d["n_pass"], resp_tokens=d["resp_tokens"],
                           hit_cap=d["hit_cap"], no_answer=d["no_answer"],
                           n_forced=d["n_forced"])
            elif d is not None:
                rec.update(n_pass=d["n_pass"], p_gold=round(d["p_gold"], 6),
                           margin=round(d["margin"], 6),
                           p_gold_min=round(d["p_gold_min"], 6),
                           margin_min=round(d["margin_min"], 6),
                           p_gold_all=d["p_gold_all"], margin_all=d["margin_all"])
            if routes is not None:
                rec["route_id"], rec["route_type"] = route_id, route_type
            sink.write(json.dumps(rec) + "\n")
            sink.flush()
            os.fsync(sink.fileno())
            log(f"  idx={idx} id={pid} arm={arm} s={s} exec={n_exec} "
                f"rep={n_exec - len(set(path))} picks={ans} correct={ok}")
            continue
        setup_custom_path(model, path)
        if args.immediate:
            instr = q + "\n\nGive the final answer directly."
        elif args.no_think:
            instr = q + "\n\nGive the final answer directly within \\boxed{}."
        else:
            instr = q + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
        tmpl_kw = SC_IMM_TEMPLATE_KW if (args.immediate or args.no_think) else SC_COT_TEMPLATE_KW
        if args.scaffold == "raw":
            # base checkpoint: no chat template; plain-text continuation
            text = ((args.system_prompt + "\n\n") if args.system_prompt else "") + instr + "\n\n"
        else:
            _msgs = ([{"role": "system", "content": args.system_prompt}]
                     if args.system_prompt else []) + [{"role": "user", "content": instr}]
            text = tok.apply_chat_template(_msgs,
                                           tokenize=False, add_generation_prompt=True,
                                           **tmpl_kw)
        if args.immediate:
            # Prefill the boxed scaffold (for r1 this also closes <think>): the
            # model's next tokens ARE the answer (single-step, no reasoning).
            text = text + SC_PREFILL
        elif args.no_think:
            # R1-Distill's chat template opens "<think>\n"; close it immediately.
            text = text + "</think>\n\n"
        inputs = tok([text], return_tensors="pt").to(model.device)
        if args.gold_evidence:
            # Teacher-force the gold answer + closing '}' after the prefill and read its
            # logprob: one forward pass, no decoding. The gold is encoded SEPARATELY and
            # concatenated (the score_variants_cot precedent) so the scored continuation
            # is exactly the token sequence greedy decoding would have to emit -- joint
            # re-tokenization could merge across the '{'/digit boundary. The '}' token
            # scores the commit-and-stop event ('18' must not be on its way to '180').
            gold_text = str(gt).strip()
            gold_ids = tok.encode(gold_text + "}", add_special_tokens=False)
            gold_t = torch.tensor([gold_ids], device=model.device)
            ids = torch.cat([inputs.input_ids, gold_t], dim=1)
            plen = int(inputs.input_ids.shape[1])
            with torch.no_grad():
                out = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                            use_cache=False)
            lp = torch.log_softmax(
                out.logits[0, plen - 1: plen - 1 + len(gold_ids)].float(), dim=-1)
            tok_lp = lp.gather(1, gold_t[0].unsqueeze(1)).squeeze(1)
            lp_sum = float(tok_lp.sum())
            greedy_match = bool((lp.argmax(dim=-1) == gold_t[0]).all())
            n_exec = len(path)
            rec = {"id": pid, "arm": arm, "sample": s, "correct": None, "answer": None,
                   "gt": gt, "mode": "gold_evidence", "n_exec": n_exec,
                   "n_distinct": len(set(path)), "n_repeat": n_exec - len(set(path)),
                   "p_gold": round(math.exp(lp_sum / len(gold_ids)), 6),
                   "gold_logprob_sum": round(lp_sum, 6), "gold_ntok": len(gold_ids),
                   "greedy_match": greedy_match, "resp_tokens": 0, "hit_cap": False}
            if routes is not None:
                rec["route_id"], rec["route_type"] = route_id, route_type
            sink.write(json.dumps(rec) + "\n")
            sink.flush()
            os.fsync(sink.fileno())
            log(f"  idx={idx} id={pid} arm={arm} s={s} exec={n_exec} "
                f"rep={n_exec - len(set(path))} p_gold={rec['p_gold']:.4f} "
                f"greedy_match={greedy_match}")
            continue
        gk = dict(max_new_tokens=args.max_new_tokens, pad_token_id=tok.pad_token_id)
        if (args.scaffold in ("gemma4", "ministral3", "ministral3_sys")
                or getattr(_cfg, "model_type", "")
                in ("qwen3_5", "qwen3_5_text", "mistral3", "ministral3", "llama",
                    "qwen2", "qwen3", "olmo3", "apertus", "smollm3")) and path != list(range(D)):
            # Hybrid sliding/global cache layers are preallocated per ORIGINAL layer
            # index in transformers 5.x; loop-safe position remapping overruns and
            # type-mismatches them. Cache-free execution is exact under the patch.
            gk["use_cache"] = False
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
        # Budget forcing (the ARC CoT lesson): R1-Distill rarely closes its reasoning
        # within the cap, so an uncommitted generation would score as wrong and the CoT
        # arm would measure the token budget, not the model. Close </think>, append the
        # answer scaffold to the tokens ALREADY generated (no re-tokenisation) and let
        # it commit an answer greedily.
        n_forced = 0
        cot_ev = None
        if args.cot_gold_evidence:
            force = SC_COT_FORCE
            gids = tok.encode(str(gt).strip() + "}", add_special_tokens=False)
            suf = tok(force, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
            gt_t = torch.tensor([gids], device=model.device)
            ids3 = torch.cat([out[0].unsqueeze(0), suf, gt_t], dim=1)
            p3 = int(ids3.shape[1]) - len(gids)
            with torch.no_grad():
                o3 = model(input_ids=ids3, attention_mask=torch.ones_like(ids3), use_cache=False)
            lp3 = torch.log_softmax(o3.logits[0, p3 - 1: p3 - 1 + len(gids)].float(), dim=-1)
            s3 = float(lp3.gather(1, gt_t[0].unsqueeze(1)).squeeze(1).sum())
            cot_ev = {"p_gold": round(math.exp(s3 / len(gids)), 6),
                      "gold_logprob_sum": round(s3, 6), "gold_ntok": len(gids)}
        if args.exact_match and not args.immediate and "\\boxed{" not in resp:
            force = SC_COT_FORCE
            suf = tok(force, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
            ids2 = torch.cat([out[0].unsqueeze(0), suf], dim=1)
            with torch.no_grad():
                out2 = model.generate(input_ids=ids2, attention_mask=torch.ones_like(ids2),
                                      max_new_tokens=80, do_sample=False,
                                      pad_token_id=tok.pad_token_id)
            resp = resp + force + tok.decode(out2[0][ids2.shape[1]:], skip_special_tokens=True)
            n_forced = 1
        # In immediate mode the boxed "{" is in the prefill, so reconstruct it for extraction.
        # Extraction itself can raise on degenerate-route garbage (e.g. sympy failing to
        # parse a mangled \frac): treat that as no answer, don't kill the shard.
        if args.exact_match:
            if args.immediate:
                raw = resp.split("}")[0] if "}" in resp else resp
            else:
                # Balanced-brace extraction: the flat regex missed nested content
                # like \boxed{\text{...}}, silently scoring those rows as empty.
                raw = ""
                i = resp.rfind("\\boxed{")
                while i != -1 and not raw:
                    depth, buf = 1, []
                    for ch in resp[i + 7:]:
                        if ch == "{":
                            depth += 1
                        elif ch == "}":
                            depth -= 1
                            if depth == 0:
                                raw = "".join(buf)
                                break
                        buf.append(ch)
                    i = resp.rfind("\\boxed{", 0, i)
                m_text = re.fullmatch(r"\\text\{(.*)\}", raw.strip(), re.S)
                if m_text:
                    raw = m_text.group(1)
            ans = " ".join(raw.strip().split())
            ok = bool(ans) and "".join(raw.split()) == "".join(str(gt).split())
        else:
            try:
                ans = str(ev.extract_ans("\\boxed{" + resp if args.immediate else resp))
            except Exception:
                ans = ""
            try:
                ok = bool(ev.eq(gt, ans)) if ans else False
            except Exception:
                ok = False
        n_exec = len(path)
        n_rep = n_exec - len(set(path))
        mode = "immediate" if args.immediate else ("no_think" if args.no_think else "cot")
        rec = {"id": pid, "arm": arm, "sample": s, "correct": ok, "answer": ans,
               "gt": gt, "mode": mode, "n_exec": n_exec, "n_distinct": len(set(path)),
               "n_repeat": n_rep, "resp_tokens": ntok, "hit_cap": ntok >= args.max_new_tokens,
               "n_forced": n_forced if (args.exact_match and not args.immediate) else 0}
        if cot_ev is not None:
            rec.update(cot_ev)
        if args.pred_confidence and ans:
            try:
                if args.immediate:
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
                else:
                    force_c = SC_COT_FORCE
                    own = tok.encode(str(ans).strip() + "}", add_special_tokens=False)
                    sufc = tok(force_c, return_tensors="pt",
                               add_special_tokens=False).input_ids.to(model.device)
                    own_t = torch.tensor([own], device=model.device)
                    ids_c = torch.cat([out[0].unsqueeze(0), sufc, own_t], dim=1)
                    p0 = int(ids_c.shape[1]) - len(own)
                    n_span = len(own)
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
                    # only materialize logits from the scored span onward: on a 262k-vocab
                    # model a 10k-token all-position logits tensor is ~5GiB and OOMs the
                    # lm_head GPU under device_map sharding
                    kw_c["logits_to_keep"] = int(ids_c.shape[1] - (p0 - 1))
                with torch.no_grad():
                    oc = model(**kw_c)
                _off = 0 if _ltk else p0 - 1
                lpc = torch.log_softmax(
                    oc.logits[0, _off: _off + n_span].float(), dim=-1)
                tgt = ids_c[0, p0: p0 + n_span]
                sc = float(lpc.gather(1, tgt.unsqueeze(1)).squeeze(1).sum())
                rec.update(ans_logprob_sum=round(sc, 6), ans_ntok=n_span,
                           ans_conf=round(math.exp(sc / max(1, n_span)), 6))
            except Exception as e:
                rec["ans_conf_error"] = str(e)[:80]
        if args.save_resp:
            gen_ids = out[0][inputs.input_ids.shape[1]:]
            rec["resp"] = tok.decode(gen_ids, skip_special_tokens=False)
            rec["resp_ids"] = [int(t) for t in gen_ids]
            rec["prompt_tokens"] = int(inputs.input_ids.shape[1])
        if routes is not None:
            rec["route_id"], rec["route_type"] = route_id, route_type
        sink.write(json.dumps(rec) + "\n")
        sink.flush()
        os.fsync(sink.fileno())
        log(f"  idx={idx} id={pid} arm={arm} s={s} exec={n_exec} rep={n_rep} "
            f"ans={ans!r} correct={ok} toks={ntok}")

    sink.close()
    log(f"[shard {args.shard_id}] wrote -> {out_path}")


if __name__ == "__main__":
    sys.exit(main())
