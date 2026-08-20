"""Audit of the CoT forced-answer readout: what does the FULL vocabulary distribution
look like at the position where the letter is read?

The evaluation takes argmax over the 4 bare-letter token ids only. That is a
renormalisation; it silently assumes the model's next-token mass at that position is
about the letters. If instead the mass sits on grid tokens ("[["), whitespace, or
space-prefixed letters, the letter argmax reads the unconditional prior and the low
scores are partly an elicitation artifact rather than absent knowledge. This prints,
per item and per thinking budget:

  * top-15 whole-vocab tokens with probabilities at the forced position
  * total mass on bare A-D, on space-prefixed " A".." D", and on grid-opening tokens
  * the renormalised letter distribution actually used by the evaluation, plus the gold

Budget 0 = the immediate-mode scaffold used for all program numbers (known-good
reference); budgets >0 = generate that many CoT tokens greedily, then append
COT_FORCE and read the next-token logits.

  python arc_cot_probe.py --n 6 --budgets 0,256,4096
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--problems", default="data/arc1-train-mc-60.jsonl")
    ap.add_argument("--model_path", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--budgets", default="0,256,4096")
    ap.add_argument("--topk", type=int, default=15)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    import torch
    import arc_mc
    from generate_mcts import ANSWER_PREFILL
    from llm_depth_router.model import get_model, get_tokenizer, setup_custom_path

    tok = get_tokenizer(args.model_path)
    model = get_model(args.model_path, device="cuda").eval()
    model.model.loop_safe = True
    setup_custom_path(model, list(range(model.config.num_hidden_layers)))
    letters = "ABCD"
    lids = arc_mc.letter_token_ids(tok, letters)

    # ---- tokenizer sanity: what the relevant strings actually tokenise to ----
    print("=== tokenizer facts ===")
    for s in ["A", "B", "C", "D", " A", " B", "[[", "[", "\\boxed{", "{A"]:
        enc = tok.encode(s, add_special_tokens=False)
        print(f"  {s!r:10s} -> ids {enc}  (first decodes to {tok.decode([enc[0]])!r})")
    print(f"  letter ids used by the evaluation: {lids} -> "
          f"{[tok.decode([i]) for i in lids]}")
    space_ids = [tok.encode(' ' + L, add_special_tokens=False)[0] for L in letters]
    grid_ids = sorted({tok.encode(s, add_special_tokens=False)[0] for s in ('[[', '[')})
    print(f"  space-letter ids: {space_ids} -> {[tok.decode([i]) for i in space_ids]}")
    print(f"  grid-opening ids: {grid_ids} -> {[tok.decode([i]) for i in grid_ids]}\n")

    budgets = [int(b) for b in args.budgets.split(",")]
    probs_items = [json.loads(l) for l in open(args.problems)][: args.n]
    dumps = []

    for p in probs_items:
        v = p["variants"][0]
        for B in budgets:
            if B == 0:
                # the immediate-mode scaffold every program number used
                instr = v["question"] + "\n\nGive the final answer directly."
                text = tok.apply_chat_template([{"role": "user", "content": instr}],
                                               tokenize=False, add_generation_prompt=True)
                ids = tok([text + ANSWER_PREFILL], return_tensors="pt").input_ids.to(model.device)
                ntok = 0
            else:
                instr = (v["question"] + "\n\nPlease reason step by step, and put your "
                         "final answer within \\boxed{}.")
                text = tok.apply_chat_template([{"role": "user", "content": instr}],
                                               tokenize=False, add_generation_prompt=True)
                inputs = tok([text], return_tensors="pt").to(model.device)
                with torch.no_grad():
                    o = model.generate(**inputs, max_new_tokens=B, do_sample=False,
                                       pad_token_id=tok.pad_token_id)
                ntok = int(o[0].shape[0] - inputs.input_ids.shape[1])
                suf = tok(arc_mc.COT_FORCE, return_tensors="pt", add_special_tokens=False)
                ids = torch.cat([o[0].unsqueeze(0), suf.input_ids.to(o.device)], dim=1)
            with torch.no_grad():
                out = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                            use_cache=False)
            pr = torch.softmax(out.logits[0, -1].float(), dim=-1)
            top = torch.topk(pr, args.topk)
            lmass = float(sum(pr[i] for i in lids))
            smass = float(sum(pr[i] for i in space_ids))
            gmass = float(sum(pr[i] for i in grid_ids))
            lp = [float(pr[i]) for i in lids]
            Z = sum(lp) or 1.0
            renorm = {letters[i]: round(lp[i] / Z, 3) for i in range(4)}
            pick = letters[max(range(4), key=lp.__getitem__)]
            rec = {"id": p["id"], "budget": B, "gen_tokens": ntok, "gold": v["answer"],
                   "pick": pick, "renorm": renorm,
                   "mass_bare_letters": round(lmass, 4),
                   "mass_space_letters": round(smass, 4),
                   "mass_grid_open": round(gmass, 4),
                   "top": [(tok.decode([int(i)]), round(float(x), 4))
                           for x, i in zip(top.values, top.indices)]}
            dumps.append(rec)
            print(f"--- {p['id']}  budget={B}  gold={v['answer']}  pick={pick} "
                  f"{'OK' if pick == v['answer'] else 'WRONG'}")
            print(f"    mass: bare-letters {lmass:.3f} | space-letters {smass:.4f} | "
                  f"grid-open {gmass:.4f}")
            print(f"    renormalised letters: {renorm}")
            print(f"    top vocab: " + "  ".join(f"{t!r}:{x}" for t, x in rec["top"][:8]))

    if args.out:
        json.dump(dumps, open(os.path.expanduser(args.out), "w"), indent=1)
        print(f"\n[out] {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
