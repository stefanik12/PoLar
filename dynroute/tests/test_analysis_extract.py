"""Inputs of Tables 3 and 4 (dynroute/analysis_extract.py): pair mining and cycle labelling on tiny synthetic
search records, and hidden-state capture on the tiny models of conftest.py, checked against a physically
rebuilt model whose layer list IS the program (mergekit 'passthrough'-style reference)."""
import copy
import hashlib

import numpy as np
import pytest

from dynroute import analysis_extract as X
from dynroute.programs import build, identity


# ---- paths -----------------------------------------------------------------------------------------------------

def test_cache_key_is_the_first_16_hex_digits_of_sha1_of_id_and_path():
    assert X.cache_key("p1", [0, 1, 1]) == hashlib.sha1(b"p1|0,1,1").hexdigest()[:16]
    assert X.cache_key("p1", [0, 1]) != X.cache_key("p2", [0, 1]) != X.cache_key("p1", [1, 0])


@pytest.mark.parametrize("D, b0, w", [(6, 2, 2), (6, 0, 1), (8, 5, 3)])
def test_loop_path_runs_the_block_once_more_right_after_itself(D, b0, w):
    """Paper Figure 3: loop path = full[:b1+1] + full[b0:b1+1] + full[b1+1:], the same as programs.build."""
    assert X.loop_path(D, b0, w) == build(D, [("rep", b0, w, 1)])


def test_exit_index_is_the_blocks_last_execution():
    assert X.exit_index(X.loop_path(6, 2, 2), 3) == 3 + 2 and X.exit_index(identity(6), 3) == 3


# ---- Table 4 matched pairs -----------------------------------------------------------------------------------

def ev(path, correct=None, reward=None):
    e = {"path": path}
    if correct is not None:
        e["correct"] = correct
    if reward is not None:
        e["reward"] = reward
    return e


def test_matched_pairs_pick_the_most_repeated_group_holding_both_outcomes():
    """build_ds_pairs.py: among programs with a repeat, group by (executed length, repeated passes); keep the
    group with most repeated passes that has a correct AND a wrong program; first of each in search order."""
    D = 6
    one_rep_ok, one_rep_bad = [0, 1, 1, 2, 3, 4, 5], [0, 1, 2, 2, 3, 4, 5]        # length 7, 1 repeat
    two_ok_a, two_ok_b, two_bad = [0, 0, 1, 1, 2, 3, 4, 5], [0, 1, 1, 2, 2, 3, 4, 5], [0, 1, 2, 2, 3, 3, 4, 5]
    s = {"id": 7, "evaluated": [ev(identity(D), True), ev(one_rep_ok, True), ev(one_rep_bad, False),
                                ev(two_ok_a, True), ev(two_ok_b, True), ev(two_bad, False), ev([0, 2, 3, 4, 5], False)]}
    (p,) = X.matched_pairs([s], D=D)
    assert p == dict(pid="7", exec_len=8, rep=2, correct_path=two_ok_a, wrong_path=two_bad, ref_path=identity(D))


def test_matched_pairs_need_both_outcomes_and_fall_back_to_reward_when_correct_is_missing():
    D = 4
    a, b = [0, 1, 1, 2, 3], [0, 1, 2, 2, 3]
    assert X.matched_pairs([{"id": "x", "evaluated": [ev(a, True), ev(b, True)]}], D) == []
    (p,) = X.matched_pairs([{"id": "x", "evaluated": [ev(a, reward=1.0), ev(b, reward=.8)]}], D)
    assert p["correct_path"] == a and p["wrong_path"] == b


def test_matched_pairs_merge_a_problem_across_pool_files_later_records_winning():
    D, a, b = 4, [0, 1, 1, 2, 3], [0, 1, 2, 2, 3]
    pairs = X.matched_pairs([{"id": "x", "evaluated": [ev(a, True), ev(b, True)]},
                             {"id": "x", "evaluated": [ev(b, False)]}], D)
    assert len(pairs) == 1 and pairs[0]["wrong_path"] == b


# ---- fix / break pairs ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("path, runs", [
    ([0, 1, 2, 3], []),
    ([0, 1, 2, 1, 2, 3], [(1, 2, 2)]),
    ([0, 1, 1, 1, 2, 3, 3], [(1, 1, 3), (3, 1, 2)]),
    ([0, 1, 2, 1, 2, 1, 3], [(1, 2, 2)]),          # min passes over the run: layer 2 twice
])
def test_repeated_runs_group_contiguous_repeated_layers(path, runs):
    assert X.repeated_runs(path) == runs


@pytest.mark.parametrize("path, start, w, out", [
    ([0, 1, 2, 1, 2, 3], 1, 2, [0, 1, 2, 3]),
    ([0, 1, 2, 1, 2, 1, 2, 3], 1, 2, [0, 1, 2, 3]),          # every extra pass is removed
    ([0, 0, 2, 3, 3], 3, 1, [0, 0, 2, 3]),                    # other cycles and skips are kept
])
def test_drop_cycle_executes_the_block_once(path, start, w, out):
    assert X.drop_cycle(path, start, w) == out


def sup(*records):
    return {"samples": [{"id": pid, "evaluated": [ev(p, c) for p, c in evs]} for pid, evs in records]}


def test_flip_pairs_find_fixing_and_breaking_cycles_with_their_cycle_free_twin():
    D = 6
    full, cyc, cyc2 = identity(D), [0, 1, 2, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 4, 5]
    out = X.flip_pairs([sup(("a", [(full, False), (cyc, True)]), ("b", [(full, True), (cyc2, False)]))], D=D)
    (fix,), (brk,) = out["fix"], out["break"]
    assert fix["id"] == "a" and fix["block"] == [1, 2] and fix["block_len"] == 2 and fix["path_off"] == full
    assert brk["id"] == "b" and brk["block"] == [4, 4] and brk["block_count"] == 2 and brk["n_skip"] == 0


def test_flip_pairs_need_the_twin_visited_with_the_opposite_outcome_and_or_outcomes_across_files():
    D = 6
    full, cyc = identity(D), [0, 1, 2, 1, 2, 3, 4, 5]
    assert X.flip_pairs([sup(("a", [(cyc, True)]))], D)["fix"] == []                  # twin never evaluated
    assert X.flip_pairs([sup(("a", [(full, True), (cyc, True)]))], D)["fix"] == []     # same outcome
    two = X.flip_pairs([sup(("a", [(full, False), (cyc, False)])), sup(("a", [(cyc, True)]))], D)
    assert len(two["fix"]) == 1                                  # correct in one file -> correct


def test_flip_pairs_use_the_dominant_block_and_drop_degenerate_twins():
    D = 6
    p = [0, 1, 1, 2, 3, 4, 5, 4, 5]                              # 1x2 cycle and a wider 2x2 cycle: [4,5] dominates
    out = X.flip_pairs([sup(("a", [(p, True), ([0, 1, 1, 2, 3, 4, 5], False), ([0, 1, 2, 3, 4, 5, 4, 5], False)]))], D)
    assert [r["block"] for r in out["fix"]] == [[4, 5]]
    tiny = X.flip_pairs([sup(("a", [([0, 1, 0, 1], True), ([0, 1], False)]))], D)     # twin with < 4 distinct layers
    assert tiny["fix"] == []


def test_balanced_sample_keeps_the_shortest_pair_per_problem_in_string_order_of_ids():
    rows = [dict(id="9", exec_len=10, path=[0, 1]), dict(id="9", exec_len=8, path=[0, 1, 2]),
            dict(id="10", exec_len=8, path=[0, 1, 2]), dict(id="10", exec_len=8, path=[0, 0, 1]),
            dict(id="2", exec_len=1, path=[0])]
    out = X.balanced_sample(rows, n=2)
    assert [r["id"] for r in out] == ["10", "2"] and out[0]["path"] == [0, 0, 1]       # "10" < "2" < "9"


# ---- MMLU cycle scan labels ------------------------------------------------------------------------------------

def test_scan_routes_are_the_122_single_block_cycles_of_a_32_layer_model():
    r = X.scan_routes(32)
    assert len(r) == 122 and r[:2] == [(0, 1), (1, 1)] and r[-1] == (28, 4) and len(set(r)) == 122


SCAN = [{"id": "q", "identity_correct": False, "identity_margin": -.1,
         "routes": [dict(b0=0, L=1, correct=True, margin=.5), dict(b0=1, L=1, correct=False, margin=-.4),
                    dict(b0=2, L=2, correct=False, margin=-.1), dict(b0=3, L=1, correct=False, margin=0.0),
                    dict(b0=4, L=1, correct=False, margin=-.2)]}]


def test_cycle_labels_binary_mode_labels_answer_flips_only():
    assert [(r["b0"], r["direction"]) for r in X.cycle_labels(SCAN, "binary")] == [(0, "fix")]


def test_cycle_labels_all_mode_labels_by_the_sign_of_the_margin_change_and_drops_zero():
    """Note: 'fix' here means 'raises the gold margin' (identity margin -.1)."""
    rows = X.cycle_labels(SCAN, "all")
    assert [(r["b0"], r["direction"]) for r in rows] == [(0, "fix"), (1, "break"), (3, "fix"), (4, "break")]
    assert rows[0]["b1"] == 0 and rows[0]["block_len"] == 1


def test_cycle_labels_graded_mode_pairs_each_gain_with_the_closest_unused_loss():
    """Gains +.6 (b0=0) and +.1 (b0=3); losses -.3 (b0=1) and -.1 (b0=4): +.6 takes -.3, +.1 takes -.1."""
    rows = X.cycle_labels(SCAN, "graded")
    assert [(r["b0"], r["direction"]) for r in rows] == [(0, "fix"), (1, "break"), (3, "fix"), (4, "break")]
    no_losses = [dict(SCAN[0], routes=[dict(b0=0, L=1, correct=True, margin=.5)])]
    assert X.cycle_labels(no_losses, "graded") == []


# ---- hidden states on tiny models ---------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tiny_r1():
    from .conftest import _load
    return _load("qwen2")


def prompt_ids(tok):
    return tok("Which layer runs twice? The final answer is \\boxed{", return_tensors="pt").input_ids


def passthrough(model, path):
    """Reference: a copy of the model whose decoder layer list physically IS the program (deep-copied layers in
    program order, num_hidden_layers = len(path), per-layer types following the layer)."""
    import torch
    from dynroute.programs import decoder_stack
    m = copy.deepcopy(model)
    stack = decoder_stack(m)
    stack.layers = torch.nn.ModuleList([copy.deepcopy(stack.layers[i]) for i in path])
    types = getattr(stack.config, "layer_types", None)
    stack.config.num_hidden_layers = len(path)
    if types is not None:
        stack.config.layer_types = [types[i] for i in path]
    return m


def test_trajectory_of_the_standard_pass_equals_the_models_hidden_states(tiny_r1):
    """Last-token state after every layer = output_hidden_states[1:] (the last one is before the final norm)."""
    import torch
    model, tok = tiny_r1
    ids = prompt_ids(tok)
    t = X.trajectory(model, ids, identity(6))
    with torch.no_grad():
        hs = model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
    assert t.shape == (6, model.config.hidden_size)
    assert np.allclose(t[:5], np.stack([h[0, -1].numpy() for h in hs[1:6]]), atol=1e-6)


@pytest.mark.parametrize("path", [build(6, [("rep", 2, 2, 1)]), build(6, [("skip", 1, 2), ("rep", 4, 1, 2)])])
def test_trajectory_under_a_program_equals_a_physically_rebuilt_model(tiny_r1, path):
    model, tok = tiny_r1
    ids = prompt_ids(tok)
    t = X.trajectory(model, ids, path)
    ref = X.trajectory(passthrough(model, path), ids, identity(len(path)))
    assert t.shape == (len(path), model.config.hidden_size) and np.allclose(t, ref, atol=1e-6)


def test_trajectory_removes_its_hooks(tiny_r1):
    """Compared with the hooks present before (transformers itself may keep output-recording hooks)."""
    from dynroute.programs import decoder_stack
    model, tok = tiny_r1
    before = [dict(l._forward_hooks) for l in decoder_stack(model).layers]
    X.trajectory(model, prompt_ids(tok), build(6, [("rep", 1, 1, 1)]))
    assert [dict(l._forward_hooks) for l in decoder_stack(model).layers] == before


@pytest.mark.parametrize("b0, w", [(1, 2), (3, 1), (0, 3)])
def test_cycle_query_equals_the_same_quantity_on_a_physically_rebuilt_model(tiny_r1, b0, w):
    """C = h_on(b1) - h_off(b1): state after the block's last execution in the looped model minus the state
    after layer b1 in the standard pass, recomputed on a model whose layers are rebuilt in loop order."""
    model, tok = tiny_r1
    ids, lp = prompt_ids(tok), X.loop_path(6, b0, w)
    C = X.cycle_query(X.trajectory(model, ids, lp), X.trajectory(model, ids, identity(6)), b0, w)
    on = X.trajectory(passthrough(model, lp), ids, identity(len(lp)))[b0 + 2 * w - 1]
    off = X.trajectory(passthrough(model, identity(6)), ids, identity(6))[b0 + w - 1]
    assert np.allclose(C, on - off, atol=1e-6) and np.abs(C).max() > 0


def test_cycle_query_reads_the_loop_trajectory_at_b1_plus_w():
    full, loop = np.arange(12.).reshape(6, 2), np.arange(16.).reshape(8, 2) * 10
    assert X.cycle_query(loop, full, 2, 2).tolist() == (loop[3 + 2] - full[3]).tolist()


def test_option_scores_are_mean_token_log_probabilities_after_the_prompt(tiny_r1):
    """Single-token option: the log-probability at the last prompt position (one forward on the prompt alone);
    two-token option: the same token-by-token with the KV cache of the standard pass."""
    import torch
    model, tok = tiny_r1
    p = prompt_ids(tok)
    opts = [torch.tensor([[33]]), torch.tensor([[34, 35]])]
    got = X.option_scores(model, p, opts, identity(6))
    with torch.no_grad():
        out = model(input_ids=p, use_cache=True)
        lp0 = torch.log_softmax(out.logits[0, -1].float(), -1)
        nxt = model(input_ids=torch.tensor([[34]]), past_key_values=out.past_key_values, use_cache=True)
        lp1 = torch.log_softmax(nxt.logits[0, -1].float(), -1)
    assert got[0] == pytest.approx(float(lp0[33]), abs=1e-5)
    assert got[1] == pytest.approx((float(lp0[34]) + float(lp1[35])) / 2, abs=1e-5)


def test_option_scores_under_a_program_match_the_rebuilt_model(tiny_r1):
    import torch
    model, tok = tiny_r1
    p, path = prompt_ids(tok), build(6, [("rep", 2, 2, 1)])
    opts = [torch.tensor([[33]]), torch.tensor([[34, 35]])]
    assert X.option_scores(model, p, opts, path) == pytest.approx(
        X.option_scores(passthrough(model, path), p, opts, identity(len(path))), abs=1e-5)
