#!/usr/bin/env python3
"""Schema-compat smoke for drllm_fs_labels.py output.

Pushes the emitted label rows through features.py's ACTUAL loading path
(load_label_rows + its main-loop parsing: dedup by sha1(question), labels
length/type checks, render_label_prompt rebuild) WITHOUT any model forward,
then replicates train_router.py's class-count/weight computation on the same
rows.  Asserts, per row: len(labels) == depth, values in {0,1,2}, and
labels round-trip from best_path via drllm.path_to_labels.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class StubTok:
    """apply_chat_template stand-in when the real tokenizer is not cached."""

    def apply_chat_template(self, messages, tokenize=False,
                            add_generation_prompt=True, **kw):
        body = "\n\n".join(m["content"] for m in messages)
        return ("<bos><start_of_turn>user\n" + body
                + "<end_of_turn>\n<start_of_turn>model\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--depth", type=int, required=True)
    ap.add_argument("--model_path", default=None,
                    help="try the real tokenizer (offline); stub on failure")
    ap.add_argument("--expect_dataset", default="mmlu_fewshot")
    args = ap.parse_args(argv)

    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.abspath(os.path.join(here, "..", "..", ".."))
    if repo not in sys.path:
        sys.path.insert(0, repo)
    features = load_module(
        os.path.join(repo, "scripts", "baselines", "drllm", "features.py"),
        "drllm_features")
    train_router = load_module(
        os.path.join(repo, "scripts", "baselines", "drllm", "train_router.py"),
        "drllm_train_router")
    from llm_depth_router.drllm import (LABEL_SCAFFOLDS, path_to_labels,
                                        render_label_prompt,
                                        effective_number_weights)

    # --- features.py loading path, verbatim semantics ------------------------
    rows = features.load_label_rows([args.labels])
    seen, uniq = set(), []
    for r in rows:  # features.main's dedup block
        h = hashlib.sha1(r["question"].encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        r["sha1"] = h
        uniq.append(r)
    assert len(uniq) == len(rows), \
        f"features.py dedup would DROP {len(rows) - len(uniq)} rows"
    print(f"[load] {len(rows)} rows via features.load_label_rows, "
          f"{len(uniq)} unique questions (no dedup loss)")

    n_c = [0, 0, 0]
    for r in uniq:
        y = [int(v) for v in r["labels"]]      # features.main's parse
        assert len(y) == args.depth, \
            f"labels len {len(y)} != depth {args.depth} (features.py raises)"
        assert set(y) <= {0, 1, 2}, f"out-of-range decision in {set(y)}"
        rt, _ = path_to_labels(r["best_path"], args.depth)
        assert rt == y, "labels do not round-trip from best_path"
        assert r["dataset"] == args.expect_dataset
        assert r["scaffold"] in LABEL_SCAFFOLDS
        assert isinstance(bool(r.get("is_instruct", True)), bool)
        bool(r.get("improved", False))          # features.main's read
        for c in (0, 1, 2):
            n_c[c] += sum(1 for v in y if v == c)
    print(f"[rows] all {len(uniq)} rows: len(y)=={args.depth}, "
          f"values in {{0,1,2}}, path_to_labels round-trip OK")

    # --- prompt rebuild exactly as features.main does -------------------------
    tok, tok_kind = None, "stub"
    if args.model_path:
        try:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            from llm_depth_router.model import get_tokenizer
            tok = get_tokenizer(args.model_path)
            tok_kind = "real"
        except Exception as e:
            print(f"[tok] real tokenizer unavailable ({type(e).__name__}), "
                  f"using stub")
    if tok is None:
        tok = StubTok()
    probe = uniq[:3] + uniq[-3:]
    for r in probe:
        text = render_label_prompt(tok, r["question"],
                                   bool(r.get("is_instruct", True)),
                                   r.get("scaffold", "none"))
        assert isinstance(text, str) and r["question"] in text, \
            "rendered prompt does not embed the question verbatim"
    print(f"[prompt] render_label_prompt ({tok_kind} tokenizer, scaffold="
          f"{probe[0].get('scaffold')!r}) embeds the question; "
          f"tail of first prompt: {render_label_prompt(tok, probe[0]['question'], True, probe[0].get('scaffold', 'none'))[-120:]!r}")

    # --- train_router.py class-count / weight replica --------------------------
    datasets = [r.get("dataset", "") for r in uniq]
    train_idx, eval_idx = train_router.split_eval(datasets)
    counts = [sum(1 for i in train_idx for v in uniq[i]["labels"] if v == c)
              for c in (0, 1, 2)]
    alpha = effective_number_weights(counts)
    print(f"[train_router] split: {len(train_idx)} train / {len(eval_idx)} "
          f"eval (10 per dataset slice)")
    print(f"[train_router] class counts from train labels "
          f"(its (Ytr==c).sum() recomputation): n_skip={counts[0]} "
          f"n_execute={counts[1]} n_repeat={counts[2]} "
          f"alpha={[round(float(a), 4) for a in alpha]}")
    print(f"[all-rows] n_skip={n_c[0]} n_execute={n_c[1]} n_repeat={n_c[2]}")
    print("SMOKE_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
