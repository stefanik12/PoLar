#!/usr/bin/env python3
"""PoLar-paper baseline: MMLU eval driver for a trained PolarPredictor.

For each of the 980 questions in ``data/mmlu_test.jsonl`` (49 subjects x 20,
ids ``{subject}-test{n}-ord0``, golds = option TEXTS):

  1. run the trained PolarPredictor on the raw question text and decode up to
     ``--top_k_paths`` candidate layer programs with
     ``decode_polar_to_actions(threshold=.5, max_pack=4, beam_size=5, top_k_ops=5)``;
  2. execute each candidate via ``llm_depth_router.setup_custom_path`` with
     GREEDY decoding (``--max_new_tokens 50``) under the bed's direct boxed
     prompt (family chat scaffold + "The final answer is \\boxed{" prefill,
     mirroring compare_programs.py's immediate mode);
  3. score the boxed content against the gold option text with the bed's
     ``qn()`` normalization (imported from scripts/analysis/variants.py).

Primary metric: pass@1 (top candidate correct). Secondary: pass@5 (ANY of the
top-5 candidates correct) -- an ORACLE upper bound, reported for
paper-comparability only. There is NO trust_valid_cache anywhere: every score
comes from an actual generation.

Output: ``results.shard{K}.jsonl`` rows in the bed's schema (id/arm/sample/
correct/answer/gt/mode/n_exec/n_distinct/n_repeat/resp_tokens/hit_cap) plus
``path``/``cand_rank``/``decode_score``/``n_cands`` per row (one row per
candidate; ``sample`` = candidate rank; resume-safe like compare_programs).

Aggregate with:  python scripts/baselines/polar_eval_mmlu.py --summarize --out_dir OUT
"""
import argparse
import glob
import importlib.util
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def _load_qn():
    """The bed's answer normalization, from its canonical definition when present.

    Falls back to an inline copy so the driver runs on hosts that carry only the
    baseline scripts (the analysis tree is not part of the compute payload).
    Both paths MUST stay byte-identical in behaviour -- verified by the assert.
    """
    def _inline(s):
        return " ".join(str(s or "").split()).strip().strip("'\"[]").rstrip(".").lower()
    p = os.path.join(REPO_ROOT, "scripts", "analysis", "variants.py")
    if not os.path.isfile(p):
        return _inline
    spec = importlib.util.spec_from_file_location("_polar_bed_variants", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for probe in ("  Paris. ", "'x'", "[A] b.", "", None):
        assert mod.qn(probe) == _inline(probe), f"qn drift on {probe!r}"
    return mod.qn


qn = _load_qn()

# Immediate-mode (prefill, chat-template kwargs) per family, mirrored from
# compare_programs.py's scaffold table (SC_PREFILL / SC_IMM_TEMPLATE_KW).
ANSWER_PREFILL = "</think>\n\nThe final answer is \\boxed{"
FAMILY_SCAFFOLDS = {
    "r1": (ANSWER_PREFILL, {}),
    "qwen3": ("The final answer is \\boxed{", {"enable_thinking": False}),
    "qwen3_5": ("The final answer is \\boxed{", {"enable_thinking": False}),
    "gemma4": ("The final answer is \\boxed{", {}),
    "ministral3": ("[THINK][/THINK]The final answer is \\boxed{", {}),
    "ministral3_sys": ("The final answer is \\boxed{", {}),
    "plain": ("The final answer is \\boxed{", {}),
    "raw": ("The final answer is \\boxed{", {}),  # base ckpts: no chat template
    "smollm3": ("The final answer is \\boxed{", {"enable_thinking": False}),
}


def load_problems(path: str) -> List[dict]:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def subject_of(qid: str, row: dict) -> str:
    if "-test" in qid:
        return qid.split("-test")[0]
    return str(row.get("pid", qid))


def build_prompt(tok, question: str, scaffold: str, system_prompt) -> str:
    if scaffold not in FAMILY_SCAFFOLDS:
        # Same bug class as generate_mcts: NEVER silently fall back to r1.
        raise KeyError(f"Unknown scaffold {scaffold!r}; known: {sorted(FAMILY_SCAFFOLDS)}")
    prefill, tmpl_kw = FAMILY_SCAFFOLDS[scaffold]
    instr = question + "\n\nGive the final answer directly."
    if scaffold == "raw":
        return ((system_prompt + "\n\n") if system_prompt else "") + instr + "\n\n" + prefill
    msgs = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + [
        {"role": "user", "content": instr}
    ]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **tmpl_kw)
    return text + prefill


def extract_boxed(resp: str) -> str:
    """Immediate mode: the opening '\\boxed{' lives in the prefill."""
    raw = resp.split("}")[0] if "}" in resp else resp
    return " ".join(raw.strip().split())


def summarize(out_dir: str) -> Dict[str, float]:
    rows_by_qid: Dict[str, Dict[int, dict]] = defaultdict(dict)
    for rf in sorted(glob.glob(os.path.join(out_dir, "results.shard*.jsonl"))):
        with open(rf) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("arm") != "polar":
                    continue
                rows_by_qid[str(r["id"])][int(r["sample"])] = r

    if not rows_by_qid:
        print(f"[summarize] no polar rows found in {out_dir}")
        return {}

    per_subj = defaultdict(lambda: [0, 0, 0])  # subject -> [n, pass1, pass5]
    n = p1 = p5 = 0
    for qid, cands in rows_by_qid.items():
        subj = qid.split("-test")[0] if "-test" in qid else qid
        top = cands.get(0)
        ok1 = bool(top and top.get("correct"))
        ok5 = any(bool(c.get("correct")) for c in cands.values())
        n += 1
        p1 += ok1
        p5 += ok5
        per_subj[subj][0] += 1
        per_subj[subj][1] += ok1
        per_subj[subj][2] += ok5
    macro1 = sum(v[1] / v[0] for v in per_subj.values()) / len(per_subj)
    macro5 = sum(v[2] / v[0] for v in per_subj.values()) / len(per_subj)
    print(f"[summarize] {n} questions, {len(per_subj)} subjects "
          f"({sum(len(c) for c in rows_by_qid.values())} candidate rows)")
    print(f"  pass@1 (primary)        micro {p1 / n:.4f} | macro {macro1:.4f}")
    print(f"  pass@5 (labeled ORACLE) micro {p5 / n:.4f} | macro {macro5:.4f}")
    incomplete = [q for q, c in rows_by_qid.items() if 0 not in c]
    if incomplete:
        print(f"  WARNING: {len(incomplete)} questions have no rank-0 row (incomplete shards?)")
    return {"n": n, "pass1_micro": p1 / n, "pass1_macro": macro1,
            "pass5_micro": p5 / n, "pass5_macro": macro5}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_path", default=None, help="Base LLM (executor) HF path.")
    ap.add_argument("--checkpoint_path", default=None, help="Trained PolarPredictor .pt")
    ap.add_argument("--problems", default="data/mmlu_test.jsonl")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--scaffold", default=None, choices=sorted(FAMILY_SCAFFOLDS),
                    help="Family chat scaffold (REQUIRED for eval; no silent default).")
    ap.add_argument("--system_prompt", default=None,
                    help="Optional system message (lm8's verbatim-option prompt etc.).")
    # decode hyperparameters (paper baseline: .5 / 4 / 5 / 5, top-5 candidates)
    ap.add_argument("--seg_threshold", type=float, default=0.5)
    ap.add_argument("--max_pack", type=int, default=4)
    ap.add_argument("--beam_size", type=int, default=5)
    ap.add_argument("--top_k_ops", type=int, default=5)
    ap.add_argument("--top_k_paths", type=int, default=5)
    # predictor architecture (must match training; run_polar.py release defaults)
    ap.add_argument("--polar_d_model", type=int, default=256)
    ap.add_argument("--polar_heads", type=int, default=4)
    ap.add_argument("--polar_layers", type=int, default=2)
    ap.add_argument("--embedding_model", default="Qwen/Qwen3-Embedding-0.6B")
    # generation
    ap.add_argument("--max_new_tokens", type=int, default=50)
    ap.add_argument("--device", default="cuda")
    # sharding / misc
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--summarize", action="store_true",
                    help="Aggregate existing results in --out_dir and exit.")
    args = ap.parse_args(argv)

    if args.summarize:
        summarize(args.out_dir)
        return 0
    for req in ("model_path", "checkpoint_path", "scaffold"):
        if not getattr(args, req):
            ap.error(f"--{req} is required unless --summarize")

    import torch
    from llm_depth_router.model import get_model, get_tokenizer, setup_custom_path
    from polar.config import infer_original_depth
    from polar.data import actions_to_path
    from polar.model import PolarPredictor, decode_polar_to_actions

    log = lambda *a: print(*a, flush=True)
    os.makedirs(args.out_dir, exist_ok=True)

    problems = load_problems(args.problems)
    if args.limit is not None:
        problems = problems[: args.limit]
    mine = [(i, p) for i, p in enumerate(problems) if i % args.num_shards == args.shard_id]

    # Resume: skip (id, arm, sample) already present in ANY results file in out_dir.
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

    depth = int(infer_original_depth(args.model_path))

    # --- predictor ---
    predictor = PolarPredictor(
        num_layers=depth,
        embedding_model_name=args.embedding_model,
        d_model=args.polar_d_model,
        nheads=args.polar_heads,
        n_layer_blocks=args.polar_layers,
    )
    state = torch.load(args.checkpoint_path, map_location="cpu")
    predictor.load_state_dict(state)
    predictor = predictor.to(args.device if torch.cuda.is_available() else "cpu")
    predictor.eval()
    log(f"[predictor] {args.checkpoint_path} (depth={depth})")

    # --- executor ---
    tok = get_tokenizer(args.model_path)
    model = get_model(args.model_path, device=args.device).eval()
    model.model.loop_safe = True
    _cfg = model.config
    d_model = int(getattr(_cfg, "num_hidden_layers", 0) or _cfg.text_config.num_hidden_layers)
    if d_model != depth:
        raise ValueError(f"depth mismatch: infer_original_depth={depth} but model has {d_model} layers")
    identity = list(range(depth))
    log(f"[model] {args.model_path} depth={depth} scaffold={args.scaffold} "
        f"greedy mnt={args.max_new_tokens} | shard {args.shard_id}/{args.num_shards}: "
        f"{len(mine)} questions | NO valid-path cache (all scores from generation)")

    out_path = os.path.join(args.out_dir, f"results.shard{args.shard_id}.jsonl")
    sink = open(out_path, "a")
    sh_n = sh_p1 = sh_p5 = 0

    for idx, row in mine:
        pid = str(row.get("id", idx))
        q = str(row.get("question") or row.get("problem") or row.get("prompt") or "")
        gt = str(row.get("answer") or row.get("gt_ans") or row.get("ground_truth") or "")

        with torch.no_grad():
            seg_logits, op_logits = predictor([q])
        beams = decode_polar_to_actions(
            seg_logits=seg_logits[0],
            op_logits=op_logits[0],
            threshold=args.seg_threshold,
            max_pack=args.max_pack,
            beam_size=args.beam_size,
            top_k_ops=args.top_k_ops,
        )
        cands: List[Tuple[int, List[int], float]] = []
        for rank, (actions, score) in enumerate(beams[: args.top_k_paths]):
            cands.append((rank, actions_to_path(actions, depth), float(score)))

        exec_cache: Dict[Tuple[int, ...], Tuple[str, bool, int]] = {}
        row_ok1 = row_ok5 = False
        for rank, path, score in cands:
            if (pid, "polar", rank) in done:
                continue
            key = tuple(path)
            if key in exec_cache:
                ans, ok, ntok = exec_cache[key]
            elif not path:
                ans, ok, ntok = "", False, 0  # degenerate all-skip decode
            else:
                setup_custom_path(model, path)
                text = build_prompt(tok, q, args.scaffold, args.system_prompt)
                inputs = tok([text], return_tensors="pt").to(model.device)
                gk = dict(max_new_tokens=args.max_new_tokens, do_sample=False,
                          pad_token_id=tok.pad_token_id)
                if path != identity:
                    # tf 5.x hybrid caches are preallocated per ORIGINAL layer index;
                    # cache-free execution is exact (compare_programs.py precedent).
                    gk["use_cache"] = False
                with torch.no_grad():
                    out = model.generate(**inputs, **gk)
                ntok = int(out[0].shape[0] - inputs.input_ids.shape[1])
                resp = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
                ans = extract_boxed(resp)
                ok = bool(qn(ans)) and qn(ans) == qn(gt)
                exec_cache[key] = (ans, ok, ntok)
            rec = {
                "id": pid, "arm": "polar", "sample": rank, "correct": bool(ok),
                "answer": ans, "gt": gt, "mode": "immediate",
                "n_exec": len(path), "n_distinct": len(set(path)),
                "n_repeat": len(path) - len(set(path)),
                "resp_tokens": ntok, "hit_cap": ntok >= args.max_new_tokens,
                "path": list(path), "cand_rank": rank,
                "decode_score": round(score, 6), "n_cands": len(cands),
                "subject": subject_of(pid, row),
            }
            sink.write(json.dumps(rec) + "\n")
            sink.flush()
            os.fsync(sink.fileno())
            if rank == 0:
                row_ok1 = bool(ok)
            row_ok5 = row_ok5 or bool(ok)
            log(f"  idx={idx} id={pid} cand={rank} exec={len(path)} "
                f"rep={len(path) - len(set(path))} ans={ans!r} correct={ok}")
        if any((pid, "polar", r) not in done for r, _, _ in cands):
            sh_n += 1
            sh_p1 += row_ok1
            sh_p5 += row_ok5

    sink.close()
    if sh_n:
        log(f"[shard {args.shard_id}] {sh_n} new questions | pass@1 {sh_p1 / sh_n:.4f} "
            f"| pass@5(oracle) {sh_p5 / sh_n:.4f} (shard-local, new rows only)")
    log(f"[shard {args.shard_id}] wrote -> {out_path}")
    log("Aggregate all shards with: python scripts/baselines/polar_eval_mmlu.py "
        f"--summarize --out_dir {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
