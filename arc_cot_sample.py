"""Dump what the model's chain of thought actually looks like when the budget runs out.

The sweep in RESULTS_ARC.md §7 records only scores, so it shows that budget forcing fires
on 92-100% of generations but not *what* the reasoning was doing when it got cut off. This
prints the tail of the generation, the forced choice, and the gold, for a few items.

  python arc_cot_sample.py --n 2 --max_new_tokens 4096 --route full
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--problems", default="data/arc1-train-mc-60.jsonl")
    ap.add_argument("--pool", default="pool_arc_cot.json")
    ap.add_argument("--route", default="full")
    ap.add_argument("--model_path", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--max_new_tokens", type=int, default=4096)
    ap.add_argument("--tail_chars", type=int, default=1400)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    import torch
    import arc_mc
    from llm_depth_router.model import get_model, get_tokenizer, setup_custom_path

    pool = {str(r["id"]): r for r in json.load(open(args.pool))}
    path = pool[args.route]["path"]
    probs = [json.loads(l) for l in open(args.problems)][: args.n]

    tok = get_tokenizer(args.model_path)
    model = get_model(args.model_path, device="cuda").eval()
    model.model.loop_safe = True
    letters = "ABCD"
    letter_ids = arc_mc.letter_token_ids(tok, letters)
    setup_custom_path(model, list(path))

    dumps = []
    for p in probs:
        v = p["variants"][0]
        instr = (v["question"]
                 + "\n\nPlease reason step by step, and put your final answer within \\boxed{}.")
        text = tok.apply_chat_template([{"role": "user", "content": instr}],
                                       tokenize=False, add_generation_prompt=True)
        inputs = tok([text], return_tensors="pt").to(model.device)
        with torch.no_grad():
            o = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                              do_sample=False, pad_token_id=tok.pad_token_id)
        nt = int(o[0].shape[0] - inputs.input_ids.shape[1])
        resp = tok.decode(o[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

        natural = arc_mc.extract_letter_cot(resp, v["question"])
        # what budget forcing produces from the same truncated state
        suf = tok(arc_mc.COT_FORCE, return_tensors="pt", add_special_tokens=False)
        ids = torch.cat([o[0].unsqueeze(0), suf.input_ids.to(o.device)], dim=1)
        with torch.no_grad():
            out2 = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
        row = out2.logits[0, -1].float()
        vals = [float(row[i]) for i in letter_ids]
        m = max(vals)
        ex = [pow(2.718281828, x - m) for x in vals]
        Z = sum(ex)
        probs_l = {letters[i]: ex[i] / Z for i in range(len(letters))}
        forced = letters[max(range(len(vals)), key=vals.__getitem__)]

        d = {"id": p["id"], "gold": v["answer"], "tokens": nt,
             "hit_cap": nt >= args.max_new_tokens,
             "letter_from_reasoning": natural or None, "forced_letter": forced,
             "forced_probs": {k: round(x, 3) for k, x in probs_l.items()},
             "tail": resp[-args.tail_chars:], "head": resp[:400]}
        dumps.append(d)

        print("=" * 78)
        print(f"{p['id']}   gold={v['answer']}   generated {nt} tokens   "
              f"hit_cap={d['hit_cap']}")
        print(f"letter the reasoning committed to: {natural or 'NONE — never answered'}")
        print(f"forced choice after </think>: {forced}   probs {d['forced_probs']}")
        print("-" * 78)
        print("--- FIRST 400 CHARS OF THE REASONING ---")
        print(resp[:400])
        print(f"\n--- LAST {args.tail_chars} CHARS (where the budget ran out) ---")
        print(resp[-args.tail_chars:])
        print()

    if args.out:
        json.dump(dumps, open(os.path.expanduser(args.out), "w"), indent=1)
        print(f"[out] {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
