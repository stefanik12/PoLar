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
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    import torch
    from llm_depth_router.model import get_model, get_tokenizer, setup_custom_path

    items = []
    for ff in args.fit_file.split(","):
        items += [json.loads(l) for l in open(ff) if json.loads(l)["pid"] == args.task]
    if args.item_ids:
        want = set(args.item_ids.split(","))
        items = [it for it in items if it["id"] in want]
    assert items, f"no fit items for {args.task}"
    tok = get_tokenizer(args.model_path)
    model = get_model(args.model_path, device="cuda").eval()
    model.model.loop_safe = True
    D = int(model.config.num_hidden_layers)

    pre = []
    for it in items:
        instr = it["question"] + "\n\nGive the final answer directly."
        prefill, tkw = SCAFFOLDS[args.scaffold]
        text = tok.apply_chat_template([{"role": "user", "content": instr}],
                                       tokenize=False, add_generation_prompt=True, **tkw) + prefill
        pids = tok([text], return_tensors="pt").input_ids
        gids = tok.encode(str(it["answer"]).strip() + "}", add_special_tokens=False)
        ids = torch.cat([pids, torch.tensor([gids])], dim=1).to(model.device)
        pre.append((ids, len(gids), int(pids.shape[1])))

    def evaluate(path):
        setup_custom_path(model, list(path))
        pgs = []
        with torch.no_grad():
            for ids, ng, plen in pre:
                out = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                            use_cache=False)
                lp = torch.log_softmax(out.logits[0, plen - 1: plen - 1 + ng].float(), -1)
                s = float(lp.gather(1, ids[0, plen:].unsqueeze(1)).squeeze(1).sum())
                pgs.append(math.exp(s / ng))
        return sum(pgs) / len(pgs), {"answer": "", "p_gold_items": [round(x, 4) for x in pgs]}

    rng = random.Random(args.seed + hash(args.task) % 100000)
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
