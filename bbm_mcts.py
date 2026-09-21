"""Per-task MCTS program search on demonstrations (BB fitdemos).

Reuses generate_mcts.MCTS verbatim (paper-style block actions, UCB, rollout policy)
but the objective is the task-level demo evidence: reward(path) = mean teacher-forced
gold probability over the task's 10 leave-one-demo-out fit items (10 prefill forwards,
no decoding). This tests whether per-task exploration finds programs outside the fixed
ARC-born 96-route pool — the transferability doubt.

  python bbm_mcts.py --task object_counting --rollouts 300 \
      --fit_file data/bb_multi_k10_fit.jsonl --out mcts_object_counting.json
"""
import argparse, json, math, random, sys

from generate_mcts import MCTS

SCAFFOLDS = {  # (prefill, chat-template kwargs) per model family
    "r1": ("</think>\n\nThe final answer is \\boxed{", {}),
    "qwen3": ("The final answer is \\boxed{", {"enable_thinking": False}),
    "gemma4": ("The final answer is \\boxed{", {}),
    "plain": ("The final answer is \\boxed{", {}),
    "raw": ("The final answer is \\boxed{", {}),
    "smollm3": ("The final answer is \\boxed{", {"enable_thinking": False}),
    "ministral3": ("[THINK][/THINK]The final answer is \\boxed{", {}),
    "ministral3_sys": ("The final answer is \\boxed{", {}),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--fit_file", default="data/bb_multi_k10_fit.jsonl",
                    help="comma-separated list of fit-item jsonl files")
    ap.add_argument("--item_ids", default=None,
                    help="comma-separated item ids to use as the reward set "
                         "(bagging configuration); default = all items of the task")
    ap.add_argument("--model_path", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
    ap.add_argument("--rollouts", type=int, default=300)
    ap.add_argument("--p_skip", type=float, default=0.12)
    ap.add_argument("--p_loop", type=float, default=0.15)
    ap.add_argument("--max_k", type=int, default=4)
    ap.add_argument("--max_r", type=int, default=2)
    ap.add_argument("--explore_eps", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--scaffold", default="r1", choices=list(SCAFFOLDS))
    ap.add_argument("--cot_evidence", action="store_true",
                    help="reward = gold logprob at the answer position AFTER budget-forced "
                         "reasoning under the route (greedy, --cot_budget tokens)")
    ap.add_argument("--cot_budget", type=int, default=512)
    ap.add_argument("--system_prompt", default=None,
                    help="prepend a system message (Ministral-3-Reasoning: suppresses the "
                         "template's default thinking instructions)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    import torch
    from llm_depth_router.model import get_model, get_tokenizer, setup_custom_path

    items = []
    for ff in args.fit_file.split(","):
        for l in open(ff):
            r = json.loads(l)
            if r.get("pid", r.get("task_id")) != args.task:
                continue
            if "variants" in r:  # ARC MC fit item: use the first 3 (selection) orderings
                for vi, v in enumerate(r["variants"][:3]):
                    items.append({"id": f'{r["id"]}-ord{vi}', "pid": args.task,
                                  "question": v["question"], "answer": v["answer"]})
            else:
                items.append(r)
    if args.item_ids:
        want = set(args.item_ids.split(","))
        items = [it for it in items if it["id"] in want]
    assert items, f"no fit items for {args.task}"
    tok = get_tokenizer(args.model_path)
    model = get_model(args.model_path, device="cuda").eval()
    model.model.loop_safe = True
    _cfg = model.config
    D = int(getattr(_cfg, "num_hidden_layers", 0) or _cfg.text_config.num_hidden_layers)

    COT_FORCE = "\n</think>\n\nThe final answer is \\boxed{"
    pre = []
    for it in items:
        prefill, tkw = SCAFFOLDS[args.scaffold]
        if args.cot_evidence:
            instr = it["question"] + "\n\nThink step by step, then give the final answer as \\boxed{...}."
            tkw = dict(tkw); tkw.pop("enable_thinking", None)
            if args.scaffold == "qwen3":
                tkw["enable_thinking"] = True
            if args.scaffold == "raw":
                text = ((args.system_prompt + "\n\n") if args.system_prompt else "") + instr + "\n\n"
            else:
                msgs = ([{"role": "system", "content": args.system_prompt}]
                        if args.system_prompt else []) + [{"role": "user", "content": instr}]
                text = tok.apply_chat_template(msgs, tokenize=False,
                                               add_generation_prompt=True, **tkw)
            pids = tok([text], return_tensors="pt").input_ids
            gids = tok.encode(str(it["answer"]).strip() + "}", add_special_tokens=False)
            fids = tok(COT_FORCE, return_tensors="pt", add_special_tokens=False).input_ids
            pre.append(("cot", pids, gids, fids))
        else:
            instr = it["question"] + "\n\nGive the final answer directly."
            if args.scaffold == "raw":
                text = (((args.system_prompt + "\n\n") if args.system_prompt else "")
                        + instr + "\n\n" + prefill)
            else:
                msgs = ([{"role": "system", "content": args.system_prompt}]
                        if args.system_prompt else []) + [{"role": "user", "content": instr}]
                text = tok.apply_chat_template(msgs, tokenize=False,
                                               add_generation_prompt=True, **tkw) + prefill
            pids = tok([text], return_tensors="pt").input_ids
            gids = tok.encode(str(it["answer"]).strip() + "}", add_special_tokens=False)
            ids = torch.cat([pids, torch.tensor([gids])], dim=1).to(model.device)
            pre.append(("imm", ids, len(gids), int(pids.shape[1])))

    mc_letter_ids = None
    if all(str(it.get("answer", "")).strip().upper() in list("ABCD") for it in items):
        ltoks = [tok.encode(L, add_special_tokens=False) for L in "ABCD"]
        if all(len(x) >= 1 for x in ltoks):
            mc_letter_ids = [x[0] for x in ltoks]
            print(f"[mc-evidence] letter-normalized channel, ids={mc_letter_ids}", flush=True)

    def evaluate(path):
        setup_custom_path(model, list(path))
        pgs = []
        with torch.no_grad():
            for rec in pre:
                if rec[0] == "imm":
                    _, ids, ng, plen = rec
                    out = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                                use_cache=False)
                    if mc_letter_ids is not None and ng <= 2:
                        # MC item: probability normalized over the option letters
                        # (the forced-choice channel; absolute vocab probability is
                        # style-sensitive across model families)
                        row = out.logits[0, plen - 1].float()
                        sub = torch.log_softmax(row[mc_letter_ids], -1)
                        gold_tok = int(ids[0, plen])
                        gi = mc_letter_ids.index(gold_tok) if gold_tok in mc_letter_ids else None
                        pgs.append(math.exp(float(sub[gi])) if gi is not None else 0.0)
                    else:
                        lp = torch.log_softmax(out.logits[0, plen - 1: plen - 1 + ng].float(), -1)
                        s = float(lp.gather(1, ids[0, plen:].unsqueeze(1)).squeeze(1).sum())
                        pgs.append(math.exp(s / ng))
                else:
                    _, pids, gids, fids = rec
                    ids0 = pids.to(model.device)
                    gen = model.generate(input_ids=ids0, attention_mask=torch.ones_like(ids0),
                                         max_new_tokens=args.cot_budget, do_sample=False,
                                         pad_token_id=tok.pad_token_id)
                    gt_t = torch.tensor([gids], device=model.device)
                    ids3 = torch.cat([gen[:1], fids.to(model.device), gt_t], dim=1)
                    p3 = int(ids3.shape[1]) - len(gids)
                    out = model(input_ids=ids3, attention_mask=torch.ones_like(ids3), use_cache=False)
                    lp = torch.log_softmax(out.logits[0, p3 - 1: p3 - 1 + len(gids)].float(), -1)
                    s = float(lp.gather(1, gt_t[0].unsqueeze(1)).squeeze(1).sum())
                    pgs.append(math.exp(s / len(gids)))
        return sum(pgs) / len(pgs), {"answer": "", "p_gold_items": [round(x, 4) for x in pgs]}

    import zlib
    rng = random.Random(args.seed + zlib.crc32(args.task.encode()) % 100000)
    mcts = MCTS(D, evaluate, args.rollouts, p_skip=args.p_skip, p_loop=args.p_loop,
                min_layers=max(1, D // 2), max_k=args.max_k, max_r=args.max_r,
                explore_eps=args.explore_eps, rng=rng)
    mcts.run(seed_paths=[list(range(D))])

    ev = sorted(mcts.evaluated, key=lambda r: -r["reward"])
    json.dump({"task": args.task, "n_evals": len(ev), "top": ev[:10],
               "full_reward": next(r["reward"] for r in mcts.evaluated
                                   if r["path"] == list(range(D)))},
              open(args.out, "w"))
    print(f"[{args.task}] evals={len(ev)} full={ev and next(r['reward'] for r in mcts.evaluated if r['path']==list(range(D))):.4f} "
          f"best={ev[0]['reward']:.4f} path_len={ev[0]['len']} rep={ev[0]['n_repeat']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
