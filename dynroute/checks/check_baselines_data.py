"""Check (no model, CPU): the data side of dynroute/baselines reproduces what the runs stored on llmc-gpu-2.

  1. MindSkip lambda selection (`mindskip.select`) picks the lambdas that were evaluated, from the stored
     val_report.json files (transfer: mdx sweep, copied to paper_verify/t7/mdx_copy; few-shot: out/fs).
  2. MindSkip few-shot calibration set == out/fs/msk_calib.jsonl.
  3. MindSkip encoding (`mindskip.encode`) == train_mindskip.encode_with_messages_format on calibration rows.
  4. Dr.LLM few-shot labels == out/fs/drllm_<tag>/labels.mmlu_fewshot.<tag>.jsonl (all 7 models).
  5. PoLar few-shot corpus == out/fs/polar_data/<hf>/dart-math-diff-1/merged_mcts_samples.json (all 7 models).
  6. PoLar transfer-pool bookkeeping (`pool_sample`) == the stored DeepSeek DART-Math pool shards on llmc-gpu-2.

    cd <dir containing dynroute/> && HF_HOME=/data/llmc-michal/PP2/hf HF_HUB_OFFLINE=1 \\
      POLAR_REPO=/data/llmc-michal/PP2/PoLar python -I -m dynroute.checks.check_baselines_data
"""
import glob
import json
import os
import sys

REPO = os.environ.get("POLAR_REPO", "/data/llmc-michal/PP2/PoLar")
sys.path.insert(0, os.getcwd())                     # dynroute from the current directory (python -I drops it)
sys.path.append(REPO)                               # the original code, for the comparisons
sys.path.append(os.path.join(REPO, "scripts", "baselines"))   # train_mindskip.py

from dynroute.baselines import mindskip, drllm, polar_predictor   # noqa: E402
from dynroute.models import MODELS                                  # noqa: E402

O = "/data/llmc-michal/PP2/out"                     # run outputs on llmc-gpu-2
FS = f"{O}/fs"                                      # few-shot runs
MDX = "/data/llmc-michal/PP2/paper_verify/t7/mdx_copy"   # copy of the mdx transfer-configuration outputs
FIT = f"{REPO}/data/mmlu_fit.jsonl"                 # 49 subjects x 10 demonstrations posed as queries
# per model, the inputs the few-shot driver used (scripts/mdx/fewshot_driver.sh `cfg`): search dir, evidence dirs,
# identity-evidence dir (Dr.LLM's scan; PoLar got --identity_ev_dir only for ds/lm8/q3)
INPUTS = {
    "ds":   (f"{O}/mcts_ds", f"{FS}/ds_ev_k{{}}", f"{FS}/ds_ev_ident"),
    "lm8":  (f"{O}/lm8_mcts", f"{O}/lm8_ev_k{{}}", f"{FS}/lm8_ev_ident"),
    "min3": (f"{O}/min3_mcts_redo", f"{FS}/min3_ev_k{{}}", None),
    "q3":   (f"{O}/mcts_q3", f"{FS}/q3_ev_k{{}}", f"{FS}/q3_ev_ident"),
    "q35":  (f"{O}/mmlu_mcts_q35", f"{FS}/q35_ev_k{{}}", None),
    "gm26": (f"{O}/gm26_mcts", f"{O}/gm26_ev_k{{}}", f"{O}/gm26_mmlu_idev"),
    "gm31": (f"{O}/gm31_mcts", f"{O}/gm31_ev_k{{}}", f"{O}/gm31_mmlu_idev"),
}
SELECTED = {"transfer": {t: .1 for t in ("ds", "lm8", "min3", "q3", "q35")},     # mdx mindskip/selected.json
            "fewshot": {"ds": .1, "lm8": .1, "min3": .1, "q3": .01, "q35": .1, "gm26": .001, "gm31": .1}}  # fs/status.txt
results = {}                                        # check name -> passed


def report(name, ok, detail=""):
    """Record and print one check result."""
    results[name] = ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)


def check_selection():
    """1. mindskip.select on each model's three stored lambda reports picks the lambda that was evaluated."""
    # {{t}} / {{lam}} survive the f-string as {t} / {lam}, filled per model and lambda below
    for conf, pattern in (("transfer", f"{MDX}/mindskip/{{t}}_l{{lam}}/val_report.json"),
                          ("fewshot", f"{FS}/msk_{{t}}_l{{lam}}/val_report.json")):
        for t, want in SELECTED[conf].items():
            reps = [json.load(open(pattern.format(t=t, lam=lam))) for lam in mindskip.LAMBDAS]
            got = mindskip.select(reps)["lambda"]
            report(f"mindskip select {conf} {t}", got == want, f"lambda {got} (ran {want})")


def check_calibration():
    """2. the few-shot calibration set; 3. mindskip.encode == the original encoder on 40 transfer rows and
    20 few-shot rows, for the DeepSeek and Llama tokenizers."""
    fit = [json.loads(line) for line in open(FIT)]
    stored = [json.loads(line) for line in open(f"{FS}/msk_calib.jsonl")]
    report("mindskip few-shot calibration", mindskip.fewshot_calibration(fit) == stored, f"{len(stored)} rows")
    from transformers import AutoTokenizer
    from train_mindskip import encode_with_messages_format
    rows = [json.loads(line) for line in open("/data/llmc-michal/PP2/data_calib_mixed5000.jsonl")][:40] + stored[:20]
    for t in ("ds", "lm8"):
        tok = AutoTokenizer.from_pretrained(MODELS[t]["hf"])
        same = True
        for r in rows:
            a, b = mindskip.encode(r["messages"], tok, 2048), encode_with_messages_format(r, tok, 2048)
            if (b["labels"] != -100).sum() == 0:    # original: no supervised token left -> ours must return None
                same &= a is None
            else:                                   # else equal (input_ids, labels), ours flattened to 1-D
                same &= a is not None and a[0].flatten().equal(b["input_ids"]) and a[1].flatten().equal(b["labels"])
        report(f"mindskip encode {t}", same, f"{len(rows)} rows")


def supervision(t):
    """drllm.load_supervision with model t's inputs: (fit, tops, ev, idev); evidence dirs k = 0..9."""
    sd, evk, idd = INPUTS[t]
    return drllm.load_supervision(FIT, sd, [evk.format(k) for k in range(10)], idd, MODELS[t]["layers"])


def check_drllm_labels(t):
    """4. drllm.fewshot_labels == the stored Dr.LLM label file of model t, row by row on the listed fields."""
    fit, tops, ev, idev = supervision(t)
    mine = drllm.fewshot_labels(fit, tops, ev, idev, MODELS[t]["layers"], t)
    stored = [json.loads(line) for line in open(f"{FS}/drllm_{t}/labels.mmlu_fewshot.{t}.jsonl")]
    keys = ("id", "question", "labels", "best_path", "k", "original_correct", "scaffold")
    bad = sum(1 for a, b in zip(mine, stored) if any(a[k] != b[k] for k in keys))   # rows differing in any key
    report(f"drllm labels {t}", len(mine) == len(stored) and bad == 0, f"{len(mine)} vs {len(stored)} rows, {bad} differ")


def check_polar_corpus(t):
    """5. polar_predictor.fewshot_samples == the stored PoLar few-shot corpus of model t (whole samples)."""
    fit, tops, ev, idev = supervision(t)
    if t in ("gm26", "gm31"):
        idev = {}                                # PoLar was not given their identity evidence (identity in top-10)
    mine = polar_predictor.fewshot_samples(fit, tops, ev, idev, MODELS[t]["layers"])
    stored = json.load(open(f"{FS}/polar_data/{MODELS[t]['hf']}/dart-math-diff-1/merged_mcts_samples.json"))["samples"]
    report(f"polar few-shot corpus {t}", mine == stored, f"{len(mine)} vs {len(stored)} samples")


def check_pool_bookkeeping():
    """6. polar_predictor.pool_sample rebuilds the bookkeeping fields of every stored DeepSeek pool sample
    from its own evaluation records."""
    D, n, ok = 28, 0, True
    # every DART-Math difficulty level, every shard (os.path.dirname(O) = /data/llmc-michal/PP2)
    for f in sorted(glob.glob(f"{os.path.dirname(O)}/polar_pools/ds/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/"
                              "dart-math-diff-*/merged_mcts_samples.shard*.json")):
        for s in json.load(open(f))["samples"]:
            mine = polar_predictor.pool_sample(s, s["evaluated"], D, s["mcts_stats"]["num_rollouts"])
            ok &= all(mine[k] == s[k] for k in ("initial_score", "final_valid_transitions",
                                               "final_invalid_transitions", "mcts_stats"))
            n += 1
    report("polar transfer pool bookkeeping (ds, llmc-gpu-2 pool)", ok and n > 0, f"{n} samples")   # n > 0: files found


if __name__ == "__main__":
    check_selection()
    check_calibration()
    for t in MODELS:                                # all 7 model tags
        check_drllm_labels(t)
        check_polar_corpus(t)
    check_pool_bookkeeping()
    print("ALL PASS" if all(results.values()) else f"FAILED: {[k for k, v in results.items() if not v]}")
