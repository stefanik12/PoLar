"""PoLar predictor baseline (dynroute/baselines/polar_predictor.py; Table 7, Appendix D).

Covers the few-shot corpus built from our searches, the transfer-pool bookkeeping and pool search, the
run_polar.py command as it ran, candidate decoding (hand-made logits through the release decoder, and a freshly
initialised predictor over a tiny embedder; the stored checkpoints are 2.4 GB and are checked in
checks/check_baselines_models.py instead), and the MMLU evaluation rows."""
import json
import random

import pytest

torch = pytest.importorskip("torch")

from dynroute.baselines import polar_predictor as pp                          # noqa: E402
from dynroute.tests.conftest import tiny_config                               # noqa: E402

D = 6
IDENTITY = list(range(D))


# ---- few-shot corpus from our searches -------------------------------------------------------------------

TOP = [{"path": [0, 1, 2, 3, 2, 3, 4, 5]}, {"path": [0, 1, 3, 4, 5]}, {"path": IDENTITY}]
TOPS = {"s": {"top": TOP, "n_evals": 300, "full_reward": .42}}
VALID = {0: {0, 2}, 1: set(), 2: {1}, 3: {0, 1, 2}}                   # item -> valid ranks


def fit():
    return [{"id": f"s-fit{i}-ord0", "pid": "s", "question": f"Q{i}", "answer": f"A{i}"} for i in VALID]


def evidence():
    return {(f"s-fit{i}-ord0", f"S_s_k{k}"): {"greedy_match": k in ks, "n_exec": len(c["path"]),
                                              "n_distinct": len(set(c["path"]))}
            for i, ks in VALID.items() for k, c in enumerate(TOP)}


def test_fewshot_sample_splits_the_top_programs_into_valid_and_invalid():
    """polar_fs_data.py: valid = top-10 programs with greedy match on the item, invalid = the rest, rank order."""
    s = {x["id"]: x for x in pp.fewshot_samples(fit(), TOPS, evidence(), {}, D)}
    assert s["s-fit0-ord0"]["final_valid_transitions"] == [TOP[0]["path"], IDENTITY]
    assert s["s-fit0-ord0"]["final_invalid_transitions"] == [TOP[1]["path"]]
    assert s["s-fit3-ord0"]["final_invalid_transitions"] == []


def test_fewshot_items_without_a_valid_program_are_dropped():
    assert "s-fit1-ord0" not in {x["id"] for x in pp.fewshot_samples(fit(), TOPS, evidence(), {}, D)}


def test_fewshot_sample_fields_follow_the_release_schema():
    s = {x["id"]: x for x in pp.fewshot_samples(fit(), TOPS, evidence(), {}, D)}
    x = s["s-fit2-ord0"]
    assert x["initial_transition"] == IDENTITY and x["initial_score"] == 0.0          # standard pass invalid
    assert s["s-fit0-ord0"]["initial_score"] == 1.0
    assert (x["question"], x["gt_ans"], x["answer"]) == ("Q2", "A2", "A2") and x["evaluated"] is True
    assert x["mcts_stats"] == {"task": "s", "n_evals": 300, "full_reward": .42, "n_top": 3, "n_valid": 1,
                               "n_invalid": 2, "identity_in_top10": True, "supervision": "greedy_match"}


def test_fewshot_corpus_is_shuffled_with_seed_233():
    """Shuffled so the fractional 62.5/12.5/25 slices of run_polar.py mix subjects (polar_fs_data.py)."""
    kept = ["s-fit0-ord0", "s-fit2-ord0", "s-fit3-ord0"]
    random.Random(233).shuffle(kept)
    assert [x["id"] for x in pp.fewshot_samples(fit(), TOPS, evidence(), {}, D)] == kept


# ---- transfer pools ---------------------------------------------------------------------------------------

def record(path, correct):
    return {"path": path, "correct": correct, "reward": (1.0 if correct else 0.0) - .2 * len(path) / D}


def test_pool_sample_bookkeeping():
    """generate_mcts.py: valid = programs answered correctly, in evaluation order; the standard pass (evaluated
    first) gives the initial score."""
    ev = [record(IDENTITY, False), record([0, 1, 3, 4, 5], True), record([0, 1, 1, 2, 3, 4, 5], False),
          record([0, 2, 3, 4, 5], True)]
    s = pp.pool_sample({"id": "MATH/1", "question": "1+1?", "answer": "2"}, ev, D, rollouts=4)
    assert s["initial_score"] == 0.0 and s["initial_transition"] == IDENTITY
    assert s["final_valid_transitions"] == [[0, 1, 3, 4, 5], [0, 2, 3, 4, 5]]
    assert s["final_invalid_transitions"] == [IDENTITY, [0, 1, 1, 2, 3, 4, 5]]
    assert s["mcts_stats"] == {"depth": D, "n_eval": 4, "n_valid": 2, "n_invalid": 2, "num_rollouts": 4}
    assert s["evaluated"] == ev and s["gt_ans"] == "2"


def stub_grader(monkeypatch):
    """dart_math (the pools' grader) is not installed in the test env: a stand-in with its interface, extracting
    the boxed text and comparing strings. The search bookkeeping under test does not depend on the grader."""
    import sys
    import types

    class EvaluatorMath:
        def __init__(self, **kw):
            pass

        def extract_ans(self, text):
            return text.split("\\boxed{", 1)[1].split("}")[0].strip()

        def eq(self, gt, ans):
            return gt == ans
    mod = types.ModuleType("dart_math")
    mod.eval = types.SimpleNamespace(EvaluatorMath=EvaluatorMath)
    monkeypatch.setitem(sys.modules, "dart_math", mod)
    monkeypatch.setitem(sys.modules, "dart_math.eval", mod.eval)


def test_transfer_pool_searches_within_budget_and_constraints(tiny_qwen3, monkeypatch):
    """100 rollouts in the runs; here 8 on the tiny model: the standard pass first, every program keeps >= D/2
    distinct layers and runs <= 1.5 D layers, reward = correct - .2 * length / D, same seed -> same pool."""
    model, tok = tiny_qwen3
    stub_grader(monkeypatch)
    prob = {"id": "MATH/1", "question": "What is 1+1?", "answer": "2"}
    a = pp.transfer_pool(model, tok, "qwen3", prob, 0, D, rollouts=8)
    paths = [r["path"] for r in a["evaluated"]]
    assert a["mcts_stats"]["n_eval"] == 8 and paths[0] == IDENTITY and len({tuple(p) for p in paths}) == 8
    assert all(len(set(p)) >= D // 2 and len(p) <= 1.5 * D for p in paths)
    assert all(r["reward"] == pytest.approx((1.0 if r["correct"] else 0.0) - .2 * len(r["path"]) / D) for r in a["evaluated"])
    assert pp.transfer_pool(model, tok, "qwen3", prob, 0, D, rollouts=8)["evaluated"] == a["evaluated"]


# ---- training command --------------------------------------------------------------------------------------

@pytest.mark.parametrize("fewshot, extra", [(True, ["--target_diff", "1"]), (False, ["--eval_all_diffs"])])
def test_train_runs_run_polar_with_the_flags_that_ran(monkeypatch, fewshot, extra):
    """Release epochs/batch/lr/seed/paths; the release weighting flags were NOT passed (as it ran)."""
    calls = []
    monkeypatch.setattr(pp.subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw)))
    pp.train("Qwen/Qwen3-8B", "/data/x", "/ckpt/y", fewshot)
    cmd, kw = calls[0]
    assert cmd[1] == "run_polar.py" and kw["cwd"] == pp.REPO
    assert cmd[2:] == ["--model_path", "Qwen/Qwen3-8B", "--data_root", "/data/x", "--save_dir", "/ckpt/y",
                       "--num_epochs", "10", "--batch_size", "128", "--learning_rate", "5e-4", "--seed", "42",
                       "--max_paths_per_sample", "50"] + extra
    assert not any("weight" in c for c in cmd)


# ---- candidate decoding ---------------------------------------------------------------------------------------

def fake_predictor(seg, op):
    """A stand-in returning hand-made (segment, op) logits for one question; op order: skip, execute, repeat."""
    return lambda questions: (torch.tensor([seg], dtype=torch.float32), torch.tensor([op], dtype=torch.float32))


def test_candidates_rank_programs_by_summed_op_log_probabilities():
    """No boundaries -> segments of at most 4 layers: [0,4) and [4,6); ops are chosen at each segment start.
    Execute dominates both, repeating the first block is the next best, skipping the second the third."""
    pytest.importorskip("polar.model")
    op = [[0.0, 5.0, 2.0]] + [[0.0, 0.0, 0.0]] * 3 + [[1.0, 5.0, 0.0]] + [[0.0, 0.0, 0.0]]
    cands = pp.candidates(fake_predictor([-10.0] * D, op), "q", D)
    lsm = lambda v: [x - torch.logsumexp(torch.tensor(v), 0).item() for x in v]
    a, b = lsm(op[0]), lsm(op[4])
    assert [c[1] for c in cands[:3]] == [IDENTITY, [0, 1, 2, 3, 0, 1, 2, 3, 4, 5], [0, 1, 2, 3]]
    assert [c[2] for c in cands[:3]] == pytest.approx([a[1] + b[1], a[2] + b[1], a[1] + b[0]], abs=1e-5)
    assert [c[0] for c in cands] == list(range(5))


def test_candidates_follow_the_predicted_segment_boundaries():
    pytest.importorskip("polar.model")
    seg = [-10.0, -10.0, 10.0, -10.0, -10.0, -10.0]                    # a boundary at layer 2
    op = [[0.0, 5.0, 0.0], [0.0] * 3, [0.0, 0.0, 5.0], [0.0] * 3, [0.0] * 3, [0.0] * 3]
    assert pp.candidates(fake_predictor(seg, op), "q", D)[0][1] == [0, 1, 2, 3, 4, 5, 2, 3, 4, 5]


def test_top_k_one_keeps_only_the_rank_one_program():
    """Gemma-26B few-shot ran with --top_k_paths 1 (no pass@5)."""
    pytest.importorskip("polar.model")
    assert len(pp.candidates(fake_predictor([-10.0] * D, [[0.0, 1.0, 0.0]] * D), "q", D, top_k=1)) == 1


@pytest.fixture
def tiny_embedder(tmp_path):
    """A tiny randomly initialised Qwen3 encoder saved locally, standing in for Qwen3-Embedding-0.6B."""
    from transformers import AutoModel, AutoTokenizer
    try:
        cfg, tok = tiny_config("Qwen/Qwen3-8B"), AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    except OSError:
        pytest.skip("Qwen3 tokenizer not in the local Hugging Face cache")
    torch.manual_seed(0)
    AutoModel.from_config(cfg).save_pretrained(tmp_path / "emb")
    tok.save_pretrained(tmp_path / "emb")
    return str(tmp_path / "emb")


def test_fresh_predictor_decodes_valid_programs_and_reloads_identically(tiny_embedder, tmp_path, monkeypatch):
    """A freshly initialised release predictor yields 5 programs over the D layers, best score first;
    load_predictor restores a saved state exactly (same candidates)."""
    polar_model = pytest.importorskip("polar.model")
    Release = polar_model.PolarPredictor

    class Tiny(Release):
        def __init__(self, num_layers, embedding_model_name=None, **kw):
            super().__init__(num_layers, embedding_model_name=tiny_embedder, **kw)
    torch.manual_seed(1)
    pred = Tiny(D).eval()
    q = "Q: Which planet is red?\nchoice: Mars\nchoice: Venus"
    cands = pp.candidates(pred, q, D)
    assert len(cands) == 5 and [c[0] for c in cands] == list(range(5))
    assert [c[2] for c in cands] == sorted([c[2] for c in cands], reverse=True)
    assert all(max(p, default=0) < D for _, p, _ in cands)
    torch.save(pred.state_dict(), tmp_path / "pred.pt")
    monkeypatch.setattr(polar_model, "PolarPredictor", Tiny)
    assert pp.candidates(pp.load_predictor(str(tmp_path / "pred.pt"), D), q, D) == cands


# ---- MMLU evaluation rows ----------------------------------------------------------------------------------------

def test_evaluate_runs_each_distinct_program_once_and_scores_with_normalisation(tiny_qwen3, monkeypatch):
    """One row per candidate; repeated programs reuse the generation; an empty (all-skip) program answers ''."""
    from dynroute.prompts import render
    from dynroute.readout import _generate
    from dynroute.programs import run_program
    from dynroute.selection import normalize
    model, tok = tiny_qwen3
    looped = [0, 1, 2, 3, 4, 5, 5]
    monkeypatch.setattr(pp, "candidates", lambda pred, q, D_, top_k: [(0, IDENTITY, -1.0), (1, IDENTITY, -2.0),
                                                                      (2, [], -3.0), (3, looped, -4.0)][:top_k])
    calls = []
    monkeypatch.setattr(pp, "_generate", lambda *a: calls.append(a[3]) or _generate(*a))
    rows = pp.evaluate(model, tok, None, "Which planet is red?", "Mars", "qwen3", None, D)
    assert [r["cand_rank"] for r in rows] == [0, 1, 2, 3] and calls == [IDENTITY, looped]
    assert rows[0]["answer"] == rows[1]["answer"] and rows[2]["answer"] == "" and not rows[2]["correct"]
    ids = tok(render(tok, "Which planet is red?", "qwen3"), return_tensors="pt").input_ids
    with run_program(model, IDENTITY):
        out = _generate(model, tok, ids, IDENTITY, None, 50)                # greedy, 50 tokens
    expected = " ".join(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).split("}")[0].split())
    assert rows[0]["answer"] == expected
    assert all(r["correct"] == (bool(normalize(r["answer"])) and normalize(r["answer"]) == "mars") for r in rows)
    assert [r["decode_score"] for r in rows] == [-1.0, -2.0, -3.0, -4.0]
