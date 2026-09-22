#!/usr/bin/env python3
"""CPU smoke test for label_gen.py per-question checkpoint + resume.

No GPU, no transformers: PathEvaluator is replaced by a deterministic mock
(reward = f(question, path)) and prepare_data by a fixed 12-question list, so
every run of the same slice is reproducible down to the byte.

Checks
  (a) interrupted-then-resumed run == uninterrupted run, bit for bit
      (labels jsonl, results json modulo timestamp/wall_s, and the ckpt itself)
  (b) the resumed run re-searched ONLY the unfinished questions (7..11)
  (c) a rerun of a finished slice is a no-op; and if the outputs are deleted
      but the ckpt is kept, the slice is rebuilt from the ckpt with ZERO model
      evaluations and identical bytes
  (d) --quota_scale halves the quota and is recorded in results + labels
"""
import hashlib
import io
import json
import os
import shutil
import sys
import contextlib

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
for _p in (_REPO, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# --- torch-free stand-in for llm_depth_router.drllm (verbatim pure-python
#     copies of the two functions label_gen.main imports) --------------------
try:  # on a GPU box use the real thing
    from llm_depth_router.drllm import path_to_labels, get_is_instruct  # noqa: F401
except Exception:
    import types

    def path_to_labels(path, num_layers, max_count=2):
        counts = [0] * num_layers
        for i in path:
            counts[int(i)] += 1
        n_clamped = sum(1 for c in counts if c > max_count)
        return [min(c, max_count) for c in counts], n_clamped

    def get_is_instruct(model_name):
        m = str(model_name).lower()
        return "instruct" in m or ("qwen3" in m and "base" not in m)

    _stub = types.ModuleType("llm_depth_router.drllm")
    _stub.path_to_labels = path_to_labels
    _stub.get_is_instruct = get_is_instruct
    _pkg = sys.modules.get("llm_depth_router") or types.ModuleType("llm_depth_router")
    _pkg.drllm = _stub
    sys.modules["llm_depth_router"] = _pkg
    sys.modules["llm_depth_router.drllm"] = _stub

import label_gen  # noqa: E402
from label_gen import LayerPath  # noqa: E402

NL = 8          # mock model depth
DATASET = "arc_easy"
TAG = "shard0of1"

# per-question design: (identity correct, MCTS-solvable).  Chosen so that ONE
# uninterrupted pass over the 12 questions exercises every branch of their
# accumulator with required_samples=8 and never trips the >=30% early break:
#   q1,q11  unsolvable        -> `continue` #1
#   q9      solvable, not improved, quota already full -> `continue` #2
#   q10     solvable, improved, quota full -> replace-first-non-improved
DESIGN = {
    0: (1, 1), 1: (0, 0), 2: (1, 1), 3: (0, 1), 4: (1, 1), 5: (1, 1),
    6: (1, 1), 7: (1, 1), 8: (1, 1), 9: (1, 1), 10: (0, 1), 11: (0, 0),
}
SAMPLES = [{"input": f"MOCKQ{i}", "correct": chr(65 + i % 4)} for i in DESIGN]
QIDX = {s["input"]: i for i, s in enumerate(SAMPLES)}

PASS, FAIL = 0, 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS  {name}" + (f"  [{detail}]" if detail else ""))
    else:
        FAIL += 1
        print(f"  FAIL  {name}" + (f"  [{detail}]" if detail else ""))


class MockEvaluator:
    """Deterministic stand-in for PathEvaluator (same duck-type surface)."""

    BOMB = None          # (qidx, nth evaluate_path call on that question)
    seen = []            # qidx of every evaluate_path call, in order

    def __init__(self, model_path, device, is_instruct, scaffold,
                 grader_timeout=15):
        self.num_layers = NL
        self.default_path = LayerPath(list(range(NL)))
        self.n_evals = 0
        self._per_q = {}

    def evaluate_path(self, input_text, correct_answer, path, dataset):
        q = QIDX[input_text]
        self._per_q[q] = self._per_q.get(q, 0) + 1
        MockEvaluator.seen.append(q)
        if MockEvaluator.BOMB == (q, self._per_q[q]):
            raise RuntimeError(f"simulated walltime kill at q{q} "
                               f"eval #{self._per_q[q]}")
        self.n_evals += 1
        orig_ok, solvable = DESIGN[q]
        if path.layers == self.default_path.layers:
            r = float(orig_ok)
        elif not solvable:
            r = 0.0
        else:
            h = int(hashlib.sha1(f"{input_text}|{path.layers}".encode())
                    .hexdigest()[:8], 16)
            r = 1.0 if h % 4 == 0 else 0.0
        return r, ("A" if r > 0.5 else "B")


def run(out_dir, extra=(), expect_exc=False):
    """label_gen.main on the mock; returns (exception or None, qidx searched)."""
    MockEvaluator.seen = []
    argv = ["--model_path", "mock/Mock-Instruct", "--out_dir", out_dir,
            "--datasets", DATASET, "--force_instruct", "instruct",
            "--device", "cpu", "--num_simulations", "50"] + list(extra)
    buf = io.StringIO()
    exc = None
    try:
        with contextlib.redirect_stdout(buf):
            label_gen.main(argv)
    except BaseException as e:  # SystemExit included
        exc = e
    if exc is not None and not expect_exc:
        print(buf.getvalue())
        raise exc
    return exc, list(MockEvaluator.seen)


def paths(out_dir):
    return (os.path.join(out_dir, f"{DATASET}_results.{TAG}.json"),
            os.path.join(out_dir, f"labels.{DATASET}.{TAG}.jsonl"),
            os.path.join(out_dir, f"ckpt.{DATASET}.{TAG}.jsonl"))


def rb(p):
    return open(p, "rb").read()


def stable(res_path):
    d = json.load(open(res_path))
    return {k: v for k, v in d.items() if k not in ("timestamp", "wall_s")}


def ckpt_records(p):
    recs, meta = [], None
    for line in open(p):
        d = json.loads(line)
        (recs.append(d) if "_meta" not in d else None)
        if "_meta" in d:
            meta = d["_meta"]
    return meta, recs


def main():
    label_gen.PathEvaluator = MockEvaluator
    label_gen.prepare_data = lambda ds, is_instruct: list(SAMPLES)

    root = os.path.join("/tmp", "drllm_resume_smoke")
    shutil.rmtree(root, ignore_errors=True)
    A, B = os.path.join(root, "A"), os.path.join(root, "B")
    # quota_scale 0.02 on arc_easy (400) -> quota 8 -> required_samples 8
    QS = ["--quota_scale", "0.02"]

    print("[1] uninterrupted reference run (12 mock questions, required=8)")
    MockEvaluator.BOMB = None
    _, seen_a = run(A, QS)
    ra, la, ca = paths(A)
    res_a, lab_a, ck_a = stable(ra), rb(la), rb(ca)
    meta_a, recs_a = ckpt_records(ca)
    got = [(r["qidx"], r["mcts_correct"], int(r["improved"]), int(r["kept"]))
           for r in recs_a]
    want = []
    kept_n, improved_n = 0, 0
    for i, (o, s) in DESIGN.items():
        imp = int(bool(s) and not o)
        keep = int(bool(s) and (imp or kept_n < 8))
        if keep:
            kept_n = min(kept_n + 1, 8)
        want.append((i, int(bool(s)), imp, keep))
    check("reference run exercised the designed branch mix", got == want,
          f"{len(recs_a)} ckpt records, kept={sum(g[3] for g in got)}, "
          f"improved={sum(g[2] for g in got)}")
    check("all 12 questions searched, none skipped",
          sorted(set(seen_a)) == list(range(12)) and res_a["visited_samples"] == 12,
          f"visited_samples={res_a['visited_samples']}")
    check("replacement regime was reached (quota full, then a replace)",
          res_a["required_samples"] == 8 and len(res_a["best_path"]) == 8
          and sum(res_a["improved_cases"]) == 2,
          f"kept={len(res_a['best_path'])} improved={sum(res_a['improved_cases'])}")

    print("\n[2] same slice, killed mid-question at q7, then resumed")
    MockEvaluator.BOMB = (7, 2)          # q7: identity eval ok, then die
    exc, seen_b1 = run(B, QS, expect_exc=True)
    rbp, lbp, cbp = paths(B)
    check("run 1 died as intended", isinstance(exc, RuntimeError), str(exc))
    check("no final outputs after the kill",
          not os.path.exists(rbp) and not os.path.exists(lbp))
    meta_b1, recs_b1 = ckpt_records(cbp)
    check("ckpt holds every completed question (q0..q6) and nothing more",
          [r["qidx"] for r in recs_b1] == list(range(7)),
          f"{len(recs_b1)} records + meta")
    check("ckpt meta recorded the resume key",
          meta_b1["required_samples"] == 8 and meta_b1["quota_scale"] == 0.02
          and meta_b1["num_simulations"] == 50,
          json.dumps({k: meta_b1[k] for k in
                      ("required_samples", "quota_scale", "num_simulations")}))

    MockEvaluator.BOMB = None
    _, seen_b2 = run(B, QS)
    res_b, lab_b, ck_b = stable(rbp), rb(lbp), rb(cbp)

    print("\n[3] assertions")
    check("(a) labels jsonl bit-identical to the uninterrupted run",
          lab_b == lab_a, f"{len(lab_a)} bytes, "
          f"sha1 {hashlib.sha1(lab_a).hexdigest()[:12]}")
    check("(a) results json identical (modulo timestamp/wall_s)",
          res_b == res_a,
          "diff: " + json.dumps({k: (res_a.get(k), res_b.get(k))
                                 for k in set(res_a) | set(res_b)
                                 if res_a.get(k) != res_b.get(k)})[:300]
          if res_b != res_a else f"n_evals={res_a['n_evals']}")
    check("(a) ckpt bit-identical too (RNG stream + eval counter restored)",
          ck_b == ck_a, f"{len(ck_a)} bytes")
    check("(b) resumed run re-searched ONLY q7..q11",
          sorted(set(seen_b2)) == [7, 8, 9, 10, 11] and seen_b2[0] == 7,
          f"searched {sorted(set(seen_b2))}, {len(seen_b2)} evals "
          f"(reference did {len(seen_a)})")
    check("(b) q0..q6 were replayed, not re-evaluated",
          all(q >= 7 for q in seen_b2))

    _, seen_b3 = run(B, QS)
    check("(c) rerun of a finished slice is a no-op",
          seen_b3 == [] and rb(rbp) == rb(rbp) and rb(lbp) == lab_b
          and rb(cbp) == ck_b, "0 evaluations, outputs untouched")

    os.remove(rbp)
    os.remove(lbp)
    _, seen_b4 = run(B, QS)
    check("(c) outputs deleted + ckpt kept -> rebuilt from ckpt, 0 evaluations",
          seen_b4 == [] and rb(lbp) == lab_a and stable(rbp) == res_a
          and rb(cbp) == ck_b)

    print("\n[4] --quota_scale")
    F, H = os.path.join(root, "full"), os.path.join(root, "half")
    MockEvaluator.BOMB = None
    run(F)                                   # default 1.0
    run(H, ["--quota_scale", "0.5"])
    rf, lf, _ = paths(F)
    rh, lh, _ = paths(H)
    jf, jh = json.load(open(rf)), json.load(open(rh))
    check("(d) quota_scale 0.5 halves the quota",
          jf["required_samples"] == label_gen.DATASET_QUOTAS[DATASET] == 400
          and jh["required_samples"] == 200,
          f"required {jf['required_samples']} -> {jh['required_samples']}")
    check("(d) quota_scale recorded in results json",
          jf["quota_scale"] == 1.0 and jh["quota_scale"] == 0.5)
    lab = [json.loads(x) for x in open(lh)]
    check("(d) quota_scale recorded on every labels row",
          bool(lab) and all(r["quota_scale"] == 0.5 for r in lab),
          f"{len(lab)} rows")
    check("(d) frozen DATASET_QUOTAS untouched",
          label_gen.DATASET_QUOTAS == {"arc_easy": 400, "arc_challenge": 600,
                                       "dart-1": 200, "dart-2": 400,
                                       "dart-3": 600, "dart-4": 800,
                                       "dart-5": 1000})
    check("(d) deprecated --quota_frac still works and is recorded",
          json.load(open(paths(os.path.join(root, "frac"))[0]))["quota_scale"] == 0.5
          if run(os.path.join(root, "frac"), ["--quota_frac", "0.5"]) else False)

    print("\n[5] a ckpt written under a different budget is refused, not replayed")
    C = os.path.join(root, "mismatch")
    MockEvaluator.BOMB = (3, 1)
    run(C, QS, expect_exc=True)
    MockEvaluator.BOMB = None
    exc, seen_c = run(C, ["--quota_scale", "0.03"], expect_exc=True)
    check("(e) config-mismatched ckpt aborts instead of corrupting the slice",
          isinstance(exc, SystemExit) and "different config" in str(exc)
          and seen_c == [], str(exc)[:160])
    _, seen_c2 = run(C, QS)                  # same budget -> resumes fine
    check("(e) same budget still resumes after the refusal",
          seen_c2 and min(seen_c2) == 3, f"searched from q{min(seen_c2)}")

    print("\n[6] --num_simulations is threaded to SearchConfig/MCTSConfig")
    S50, S3 = os.path.join(root, "ns50"), os.path.join(root, "ns3")
    _, seen50 = run(S50, QS + ["--num_simulations", "50"])
    _, seen3 = run(S3, QS + ["--num_simulations", "3"])
    j50, j3 = json.load(open(paths(S50)[0])), json.load(open(paths(S3)[0]))
    check("(f) num_simulations reaches the search (fewer sims -> fewer evals)",
          j50["num_simulations"] == 50 and j3["num_simulations"] == 3
          and len(seen3) < len(seen50),
          f"{len(seen3)} evals at N_s=3 vs {len(seen50)} at N_s=50")
    check("(f) the budget is recorded in the ckpt resume key",
          ckpt_records(paths(S3)[2])[0]["num_simulations"] == 3)

    print(f"\n{PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
