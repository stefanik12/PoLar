#!/usr/bin/env python3
"""Build the FEW-SHOT MindSkip / Router-Tuning calibration set from the MMLU
fit bed (49 subjects x 10 leave-one-demo-out items = 490 rows).

Replaces the 5,000-sample Llama-Pro SFT mix (scripts/baselines/mindskip_data.py)
with in-domain supervision: one calibration sample per fit item,

  user turn      = the fit item's `question` text VERBATIM (it already contains
                   the in-context demos -- kept, because the test prompts carry
                   the same demos),
  assistant turn = the fit item's gold `answer` text VERBATIM (the correct
                   choice text, matching the bed's exact-match target).

Output schema is byte-compatible with mindskip_data.py / what
scripts/baselines/train_mindskip.py --data parses:

  {"dataset": <subject pid>, "id": <fit id>, "messages":
    [{"role": "user", "content": ...}, {"role": "assistant", "content": ...}]}

train_mindskip.py then applies the official literal
"<|user|>\\n...\\n<|assistant|>\\n..." + EOS encoding with the assistant-token
loss mask (its encode_with_messages_format strips each turn and drops rows
whose assistant span tokenises to nothing) -- no change needed there.

Row order: the fit file is subject-blocked (all 10 items of a subject in a
row) and train_mindskip.py holds out the LAST --val_samples rows as val.
To keep the val tail a cross-subject mix (and keep every subject in training),
rows are deterministically shuffled with --seed (default 233, the mindskip
mix-shuffle convention). Pass --no_shuffle to keep file order (val tail would
then be whole subjects held out of training).
"""
import argparse
import json
import os
import random
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit_file", default="data/mmlu_fit.jsonl")
    ap.add_argument("--out", default="data/mindskip_fs_calib.jsonl")
    ap.add_argument("--seed", type=int, default=233,
                    help="deterministic row shuffle so train_mindskip.py's "
                         "tail val split is subject-mixed")
    ap.add_argument("--no_shuffle", action="store_true",
                    help="keep fit-file order (subject-blocked; the val tail "
                         "becomes whole held-out subjects)")
    ap.add_argument("--val_tail", type=int, default=50,
                    help="report-only: subject coverage of the last N rows "
                         "(match the --val_samples you will train with)")
    args = ap.parse_args()

    rows = []
    with open(args.fit_file, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            for field in ("id", "pid", "question", "answer"):
                if field not in r:
                    raise SystemExit(f"{args.fit_file}:{ln}: missing field '{field}'")
            q, a = r["question"], str(r["answer"])
            if not q.strip():
                raise SystemExit(f"{args.fit_file}:{ln}: empty question ({r['id']})")
            if not a.strip():
                # train_mindskip.py would silently drop the row (all labels
                # -100) and shift the train/val counts -- fail loudly instead.
                raise SystemExit(f"{args.fit_file}:{ln}: empty answer ({r['id']})")
            rows.append({"dataset": r["pid"], "id": r["id"],
                         "messages": [{"role": "user", "content": q},
                                      {"role": "assistant", "content": a}]})

    if not rows:
        raise SystemExit(f"no rows read from {args.fit_file}")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate ids in fit file")

    if not args.no_shuffle:
        random.Random(args.seed).shuffle(rows)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    subjects = {}
    for r in rows:
        subjects[r["dataset"]] = subjects.get(r["dataset"], 0) + 1
    tail = rows[-args.val_tail:]
    tail_subjects = len({r["dataset"] for r in tail})
    per_subj = sorted(set(subjects.values()))
    print(f"[out] {args.out}: {len(rows)} samples, {len(subjects)} subjects, "
          f"items/subject={per_subj}, shuffle="
          f"{'off' if args.no_shuffle else f'seed {args.seed}'}")
    print(f"[val-tail] last {len(tail)} rows cover {tail_subjects} subjects "
          f"(train_mindskip.py --val_samples {args.val_tail} holds these out)")
    if len(rows) != 490:
        print(f"[warn] expected 490 rows (49x10 fit bed), got {len(rows)}")


if __name__ == "__main__":
    sys.exit(main())
