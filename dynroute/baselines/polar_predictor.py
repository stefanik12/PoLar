"""The PoLar predictor (Li et al., 2026) as it ran for Table 7 (Appendix D).

What it is: a ~2.1M-parameter head over a frozen Qwen3-Embedding-0.6B encoder of the question text; it predicts a
per-layer segmentation and skip/execute/repeat logits, beam-decoded into candidate programs. The release code
(polar/ and run_polar.py) trains and decodes it and is used unchanged; this module builds its training data,
calls it, and runs the MMLU evaluation (formerly scripts/baselines/polar_eval_mmlu.py).

Training data, `merged_mcts_samples.json` ({"samples": [...]}, one sample per question):
  transfer  `transfer_pool`: MCTS pools on DART-Math levels 1-5 generated for the model under test
            (formerly generate_mcts.py): 100 rollouts per question, reward = correct - .2 * length/D,
            greedy 32-token immediate answers graded by dart_math; valid programs = the correct ones.
            As it ran: 200 questions per level (first 200 of each seeded level file) instead of the paper's
            ~4,100 questions; only DeepSeek and Llama were trained and evaluated. The pools themselves are lost
            (mdx /data/IKOU/experiments/0371_aimo was emptied); merge/train logs and checkpoints remain.
  few-shot  `fewshot_samples`: our 490 fit items; valid = the subject's top-10 searched programs with greedy
            match on the item, invalid = the rest of the top-10; items with no valid program dropped;
            shuffled with seed 233 (one file, trained as difficulty 1).
Training (`train`): run_polar.py, 10 epochs, batch 128, lr 5e-4, seed 42, 50 paths per sample, fractional
  62.5/12.5/25 train/val/test slices of the file -> the predictor learns from 62.5% of the kept items.
  As it ran: the release flags --per_sample_weight_normalize --reweight_original_path_if_shorter_valid
  --original_path_weight 0.30 were NOT passed (docs/baselines/README.md listed them as release settings).
Evaluation (`evaluate`): decode 5 candidates (threshold .5, max_pack 4, beam 5, top_k_ops 5), execute each
  greedily with 50 new tokens on the immediate-mode prompt; Table 7 reports rank 1 (pass@1).
  As it ran: the rank-1 program was the standard pass on 980/980 queries for every model and both
  configurations, so every PoLar cell is the greedy 50-token standard pass.

Needs torch + transformers (+ dart_math for transfer pools); run on llmc-gpu-2.
"""
import os
import random
import subprocess
import sys

import torch

from ..programs import run_program
from ..prompts import render
from ..readout import _generate
from ..search import MCTS
from ..selection import normalize
from .drllm import validity

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root (holds run_polar.py)


# ---- training data ------------------------------------------------------------------------------------
def fewshot_samples(fit, tops, ev, idev, D, seed=233):
    """Few-shot corpus from our searches (inputs: drllm.load_supervision).
    Returns the shuffled list of samples in run_polar's merged_mcts_samples.json format, one per fit item
    with at least one valid program; all programs are layer-index lists over D layers."""
    samples = []
    for it, cands, id_ok in validity(fit, tops, ev, idev, D):
        valid = [p for _, p, v in cands if v]            # top-10 programs with greedy match on this item
        if not valid:
            continue                                     # "solvable only", as for the Dr.LLM labels
        t = tops[it["pid"]]                              # the subject's search JSON
        samples.append({
            # initial_score: standard-pass correctness; unknown (None) counts as wrong
            "id": it["id"], "pid": it["pid"], "question": it["question"], "gt_ans": str(it["answer"]),
            "answer": str(it["answer"]), "initial_score": 1.0 if id_ok else 0.0, "initial_transition": list(range(D)),
            "final_valid_transitions": valid, "final_invalid_transitions": [p for _, p, v in cands if not v],
            # bookkeeping only (search budget/reward of the subject, top-10 composition)
            "mcts_stats": {"task": it["pid"], "n_evals": t.get("n_evals"), "full_reward": t.get("full_reward"),
                           "n_top": len(cands), "n_valid": len(valid), "n_invalid": len(cands) - len(valid),
                           "identity_in_top10": any(p == list(range(D)) for _, p, _ in cands),
                           "supervision": "greedy_match"},
            "evaluated": True})
    random.Random(seed).shuffle(samples)
    return samples


def pool_sample(problem, evaluated, D, rollouts=100):
    """One transfer-pool sample from the MCTS evaluation records (in evaluation order).
    problem: {id, question, answer}; evaluated: MCTS.evaluated records ({path, correct, ...}), which always
    include the standard pass (MCTS.run evaluates it first)."""
    correct = {tuple(r["path"]): bool(r["correct"]) for r in evaluated}   # distinct program -> correct?
    return {"id": problem["id"], "question": problem["question"], "gt_ans": str(problem["answer"]),
            "answer": problem["answer"], "initial_score": 1.0 if correct[tuple(range(D))] else 0.0,
            "initial_transition": list(range(D)),
            "final_valid_transitions": [list(p) for p, c in correct.items() if c],
            "final_invalid_transitions": [list(p) for p, c in correct.items() if not c],
            "mcts_stats": {"depth": D, "n_eval": len(evaluated), "n_valid": sum(correct.values()),
                           "n_invalid": len(correct) - sum(correct.values()), "num_rollouts": rollouts},
            "evaluated": evaluated}


def transfer_pool(model, tok, scaffold, problem, index, D, rollouts=100, seed=42):
    """MCTS pool of one DART-Math question (problem: {id, question, answer}; index = its position in the level
    file, which seeds the search as in generate_mcts.py: seed 42 + index). Search constants as run:
    p_skip .12, p_loop .15, max_k 4, max_r 4, explore_eps .1, executed length <= 1.5 D, >= D/2 distinct layers.
    As it ran, grading happened in a worker process with a 15 s timeout (slow checks scored incorrect).
    Here grading runs in-process. Returns the `pool_sample` of the search."""
    from dart_math.eval import EvaluatorMath
    ev = EvaluatorMath(strict_extract=False, use_orig_eq_for_olympiadbench=False)
    ids = tok(render(tok, problem["question"], scaffold), return_tensors="pt").input_ids.to(model.device)

    def reward(path):
        """MCTS reward of one program: (correct - .2 * len(path) / D, {answer, correct})."""
        with run_program(model, path):
            out = _generate(model, tok, ids, path, None, 32)               # greedy, 32 tokens
        # the immediate-mode prompt ends inside "\boxed{", so the opening is re-attached before extraction
        ans = str(ev.extract_ans("\\boxed{" + tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)))
        ok = bool(ans) and bool(ev.eq(str(problem["answer"]), ans))         # empty extraction is wrong
        return (1.0 if ok else 0.0) - .2 * len(path) / D, {"answer": ans, "correct": ok}
    mcts = MCTS(D, reward, rollouts=rollouts, p_skip=.12, p_loop=.15, max_k=4, max_r=4, explore_eps=.1,
                seed=seed + index)
    mcts.run()
    return pool_sample(problem, mcts.evaluated, D, rollouts)


# ---- training (release code, unchanged) ----------------------------------------------------------------------
def train(hf_name, data_root, save_dir, fewshot):
    """run_polar.py with the flags that ran. data_root holds <hf_name>/dart-math-diff-<d>/merged_mcts_samples.json
    (d = 1..5 for transfer, trained on the union; d = 1 for few-shot). The checkpoint is the .pt under save_dir;
    run_polar's post-training DART evaluation crashed on several models after saving it and was ignored."""
    cmd = [sys.executable, "run_polar.py", "--model_path", hf_name, "--data_root", data_root, "--save_dir", save_dir,
           "--num_epochs", "10", "--batch_size", "128", "--learning_rate", "5e-4", "--seed", "42",
           "--max_paths_per_sample", "50"] + (["--target_diff", "1"] if fewshot else ["--eval_all_diffs"])
    subprocess.run(cmd, cwd=REPO, check=False)           # check=False: the post-save crash is not an error here


# ---- MMLU evaluation ------------------------------------------------------------------------------------------
def load_predictor(checkpoint, D, device="cpu"):
    """The release PolarPredictor for a D-layer model (architecture constants of the runs) with the trained
    weights of `checkpoint`, in eval mode on `device`."""
    from polar.model import PolarPredictor
    pred = PolarPredictor(num_layers=D, embedding_model_name="Qwen/Qwen3-Embedding-0.6B", d_model=256, nheads=4,
                          n_layer_blocks=2)
    pred.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    return pred.to(device).eval()


def candidates(pred, question, D, top_k=5):
    """[(rank, program, decode score)] for the raw question text (demonstrations included)."""
    from polar.data import actions_to_path
    from polar.model import decode_polar_to_actions
    with torch.no_grad():
        seg, op = pred([question])                       # batch of 1: seg (1, D) boundary logits, op (1, D, 3)
    # beam search over per-segment ops -> [(actions, summed log-prob)], best first
    beams = decode_polar_to_actions(seg_logits=seg[0], op_logits=op[0], threshold=.5, max_pack=4, beam_size=5,
                                    top_k_ops=5)
    # actions [(op, segment size, repeat count)] -> layer-index program
    return [(rank, actions_to_path(a, D), float(s)) for rank, (a, s) in enumerate(beams[:top_k])]


def evaluate(model, tok, pred, question, gt, scaffold, system, D, top_k=5):
    """Rows (one per candidate) of one MMLU test query. As it ran: Gemma-26B few-shot used top_k=1 (the looped
    candidates ran cache-free on the MoE too slowly), so it has no pass@5; lm8 transfer ran WITHOUT the
    Llama system prompt (few-shot with it) -- the whole .383 -> .501 difference, both being the standard pass.
    Row cand_rank 0 is the pass@1 arm of Table 7."""
    ids = tok(render(tok, question, scaffold, system=system), return_tensors="pt").input_ids.to(model.device)
    done, rows = {}, []                                  # done: program -> answer, so duplicate candidates run once
    for rank, path, score in candidates(pred, question, D, top_k):
        if tuple(path) not in done:
            if not path:                                                   # degenerate all-skip decode
                done[()] = ""
            else:
                with run_program(model, path):
                    out = _generate(model, tok, ids, path, None, 50)       # greedy, 50 tokens
                # answer = generated text before the first "}", whitespace-normalised (prompt ends in "\boxed{")
                done[tuple(path)] = " ".join(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).split("}")[0].split())
        ans = done[tuple(path)]
        # as polar_eval_mmlu.py graded: non-empty and equal to the gold after `normalize` (not exact_match)
        rows.append({"answer": ans, "gt": gt, "correct": bool(normalize(ans)) and normalize(ans) == normalize(gt),
                     "path": path, "cand_rank": rank, "decode_score": round(score, 6)})
    return rows
