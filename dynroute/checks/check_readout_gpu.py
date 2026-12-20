"""GPU spot-check of the experiment runner (dynroute.mmlu) against outputs stored by the original pipeline,
for one model and one MMLU subject:

  1. fitness (Eq. 1) of the stored top programs on the 10 demonstrations vs the stored per-item values;
  2. the search: re-run with the stored seed and compare the top-10 programs (only meaningful for searches
     run with the deterministic seed, i.e. all except DeepSeek / Qwen3);
  3. the evidence pass of the standard pass (<key>_mmlu_idev) vs its stored gold probabilities;
  4. confidence (Eq. 2) of the stored Direct answers, teacher-forced.

    DYNROUTE_BANK=... python -m dynroute.checks.check_readout_gpu MODEL SUBJECT SEARCH_NAME [--no-search]
"""
import sys

import torch

from dynroute import bank, mmlu, models, readout
from dynroute.programs import identity
from dynroute.tables.mmlu7 import ARMS


def main(key, subject, search_name, run_search=True):
    """Run checks 1-4 for model `key` (dynroute.models key) on one MMLU subject; search_name: the banked search."""
    cfg = models.config(key)
    model, tok = models.load(cfg["hf"])
    fit = mmlu.items("fit", subject)                               # the subject's 10 demonstrations posed as queries
    stored = bank.searches(search_name)[subject]
    for rec in stored["top"][:3]:                                  # the three best stored programs
        new = [mmlu.evidence_row(model, tok, cfg, it, rec["path"])["p_gold"] for it in fit]
        # stored per-item terms are rounded to 4 decimals
        d = max(abs(round(a, 4) - b) for a, b in zip(new, rec["p_gold_items"]))
        print(f"[fitness] program of length {len(rec['path'])}: stored R={rec['reward']:.4f} new R={sum(new) / 10:.4f} "
              f"max|item diff|={d:.4f}", flush=True)
    if run_search:
        top = mmlu.search(model, tok, cfg, subject)["top"]
        same = sum(a["path"] == b["path"] for a, b in zip(top, stored["top"]))   # ranks holding the same program
        print(f"[search] top-10 identical at {same}/10 ranks; best R stored {stored['top'][0]['reward']:.4f} "
              f"new {top[0]['reward']:.4f}", flush=True)
    idev = bank.arm(f"{key}_mmlu_idev")                            # {query id: row}; empty if not banked
    if idev:
        d = [abs(mmlu.evidence_row(model, tok, cfg, it, identity(cfg["layers"]))["p_gold"] - idev[it["id"]]["p_gold"])
             for it in fit]
        print(f"[evidence] standard pass on 10 demonstrations: max|new - stored p_gold| = {max(d):.2e}", flush=True)
    # Stored confidences score the tokens the model sampled, up to the first token containing "}". Re-tokenising
    # "<answer>}" reproduces them only when the model emitted a bare "}" (not "}." or "}\n"): count exact agreements.
    direct, n, exact = bank.arm(ARMS[key][0]), 0, 0                # ARMS[key][0]: the model's Direct arm
    for it in mmlu.items("test", subject):
        r = direct.get(it["id"])
        if r and r.get("answer") and r.get("ans_conf") is not None:   # rows with an answer and a confidence
            p = tok(mmlu.immediate_prompt(tok, cfg, it["question"]), return_tensors="pt").input_ids   # (1, P)
            a = torch.tensor([tok.encode(r["answer"] + "}", add_special_tokens=False)])            # (1, n)
            ids = torch.cat([p, a], 1).to(model.device)
            _, lp = readout._forward_logprobs(model, ids, p.shape[1], a.shape[1])   # log-probs of the n answer tokens
            # Eq. 2 = exp(mean log-prob); counted as reproduced within 1e-3
            n, exact = n + 1, exact + (abs(float(lp.mean().exp()) - r["ans_conf"]) < 1e-3)
    print(f"[confidence] {exact}/{n} stored Direct confidences reproduced exactly (the rest end in a merged '}}' token)")


if __name__ == "__main__":
    main(*sys.argv[1:4], run_search="--no-search" not in sys.argv)   # MODEL SUBJECT SEARCH_NAME
