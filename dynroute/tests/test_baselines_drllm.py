"""Dr.LLM baseline (dynroute/baselines/drllm.py; Table 7 few-shot row, Appendix D).

Covers labels <-> programs, the few-shot label choice (shortest valid program), windowed pooling, the focal loss
and effective-number class weights (their release, verbatim semantics), the forced/routed layer driver (all-execute
= standard pass; 0/2 decisions = the skip/repeat program under run_program), router training on separable
synthetic features, and the routed greedy test arm. Original-code reference: llm_depth_router/drllm.py."""
import json
import math

import pytest

torch = pytest.importorskip("torch")

from dynroute.baselines import drllm                                         # noqa: E402
from dynroute.programs import decoder_stack, run_program                     # noqa: E402

D = 6                                                                         # layers of the conftest tiny models


def logits(model, ids):
    with torch.no_grad():
        return model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0, -1]


def ids_for(tok):
    return tok("Q: Which planet is red?\nA: The final answer is \\boxed{", return_tensors="pt").input_ids


def forced_routers(decisions, d=32):
    """Routers whose decision ignores the input: zero last-layer weights, a large bias on the wanted class."""
    routers = drllm.make_routers(len(decisions), d)
    with torch.no_grad():
        for r, c in zip(routers, decisions):
            r.linear2.weight.zero_()
            r.linear2.bias.zero_()
            r.linear2.bias[c] = 10.0
    return routers


# ---- labels <-> programs -------------------------------------------------------------------------------

@pytest.mark.parametrize("path, labels", [
    (list(range(6)), [1, 1, 1, 1, 1, 1]),
    ([0, 1, 3, 4, 5], [1, 1, 0, 1, 1, 1]),                            # skip {2}
    ([0, 1, 1, 2, 3, 4, 5], [1, 2, 1, 1, 1, 1]),                      # layer 1 repeated
])
def test_labels_are_per_layer_execution_counts(path, labels):
    assert drllm.path_to_labels(path, D) == labels
    assert drllm.labels_to_path(labels) == path


def test_a_block_cycle_becomes_per_layer_repeats():
    """Dr.LLM's action space repeats single layers: cycle [1,2] (1 2 1 2) is labelled as counts 2, 2 and executes
    as 1 1 2 2 -- the round trip labels -> program -> labels is exact, program -> labels -> program is not."""
    labels = drllm.path_to_labels([0, 1, 2, 1, 2, 3, 4, 5], D)
    assert labels == [1, 2, 2, 1, 1, 1]
    assert drllm.labels_to_path(labels) == [0, 1, 1, 2, 2, 3, 4, 5]
    assert drllm.path_to_labels(drllm.labels_to_path(labels), D) == labels


def test_counts_above_two_are_clamped_like_the_original():
    """A layer executed 3 times (cycle x2) is unrepresentable in the 3-class head: clamped to 2 (as it ran)."""
    orig = pytest.importorskip("llm_depth_router.drllm")
    path = [0, 1, 2, 2, 2, 3, 4, 5]
    assert drllm.path_to_labels(path, D) == [1, 1, 2, 1, 1, 1]
    assert orig.path_to_labels(path, D) == (drllm.path_to_labels(path, D), 1)


# ---- few-shot labels from our searches -----------------------------------------------------------------

def fit_item(i):
    return {"id": f"s-fit{i}-ord0", "pid": "s", "question": f"Q{i}", "answer": f"A{i}"}


TOP = [{"path": [0, 1, 2, 3, 2, 3, 4, 5]},                            # k0: length 8
       {"path": [0, 1, 3, 4, 5]},                                      # k1: length 5, 5 distinct
       {"path": [0, 0, 1, 4, 5]},                                      # k2: length 5, 4 distinct
       {"path": [0, 1, 2, 3, 4, 5]},                                   # k3: the standard pass
       {"path": [1, 2, 3, 4, 5]}]                                      # k4: length 5, 5 distinct (ties k1)


def evidence(valid):
    """{(item, route): row} with greedy_match = (k in valid[item]) and the claimed program's shape."""
    ev = {}
    for i, ks in valid.items():
        for k, c in enumerate(TOP):
            ev[(f"s-fit{i}-ord0", f"S_s_k{k}")] = {"greedy_match": k in ks, "n_exec": len(c["path"]),
                                                   "n_distinct": len(set(c["path"]))}
    return ev


VALID = {0: {0, 1, 2}, 1: {0}, 2: set(), 3: {1, 4, 3}}


def test_label_is_the_shortest_valid_program_then_fewest_distinct_layers_then_rank():
    """drllm_fs_labels.py: min over (length, distinct layers, rank) of the item's valid top-10 programs."""
    rows = drllm.fewshot_labels([fit_item(i) for i in range(4)], {"s": {"top": TOP}}, evidence(VALID), {}, D, "q3")
    assert [(r["id"], r["k"]) for r in rows] == [("s-fit0-ord0", 2), ("s-fit1-ord0", 0), ("s-fit3-ord0", 1)]
    assert rows[0]["labels"] == [2, 1, 0, 0, 1, 1]


def test_items_without_a_valid_program_are_dropped():
    """'Solvable only', as in both papers: item 2 has no valid program and gets no label row."""
    rows = drllm.fewshot_labels([fit_item(i) for i in range(4)], {"s": {"top": TOP}}, evidence(VALID), {}, D, "q3")
    assert "s-fit2-ord0" not in {r["id"] for r in rows}


def test_label_rows_carry_the_immediate_mode_question_and_standard_pass_correctness():
    rows = drllm.fewshot_labels([fit_item(i) for i in range(4)], {"s": {"top": TOP}}, evidence(VALID), {}, D, "ds")
    assert rows[0]["question"] == "Q0\n\nGive the final answer directly."
    assert [r["original_correct"] for r in rows] == [0, 0, 1]          # k3 (standard pass) valid only for item 3
    assert {r["scaffold"] for r in rows} == {"r1"} and {r["dataset"] for r in rows} == {"mmlu_fewshot"}


def test_standard_pass_correctness_falls_back_to_the_identity_evidence():
    top = [c for k, c in enumerate(TOP) if k != 3]                     # standard pass not among the top programs
    ev = {(f"s-fit0-ord0", f"S_s_k{k}"): {"greedy_match": k == 0, "n_exec": len(c["path"]),
                                          "n_distinct": len(set(c["path"]))} for k, c in enumerate(top)}
    rows = drllm.fewshot_labels([fit_item(0)], {"s": {"top": top}}, ev, {"s-fit0-ord0": True}, D, "q3")
    assert rows[0]["original_correct"] == 1
    assert drllm.fewshot_labels([fit_item(0)], {"s": {"top": top}}, ev, {}, D, "q3")[0]["original_correct"] is None


def test_evidence_for_a_different_program_is_rejected():
    """Stale-evidence guard: a row whose executed length disagrees with the program it claims is refused."""
    ev = evidence(VALID)
    ev[("s-fit0-ord0", "S_s_k0")]["n_exec"] = 7
    with pytest.raises(AssertionError):
        drllm.validity([fit_item(0)], {"s": {"top": TOP}}, ev, {}, D)


def test_load_supervision_reads_searches_and_gold_evidence(tmp_path):
    (tmp_path / "search").mkdir()
    json.dump({"task": "s", "n_evals": 300, "top": TOP + TOP + TOP}, open(tmp_path / "search" / "s.json", "w"))
    (tmp_path / "fit.jsonl").write_text(json.dumps(fit_item(0)) + "\n")
    for d, rows in (("ev_k0", [dict(id="s-fit0-ord0", route_id="S_s_k0", mode="gold_evidence", greedy_match=True),
                               dict(id="s-fit0-ord0", route_id="S_s_k0", mode="gold_evidence", greedy_match=False),
                               dict(id="s-fit0-ord0", route_id="S_s_k0", mode="immediate", greedy_match=False)]),
                    ("ident", [dict(id="s-fit0-ord0", route_id="full", mode="gold_evidence", greedy_match=True)])):
        (tmp_path / d).mkdir()
        (tmp_path / d / "results.shard0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    fit, tops, ev, idev = drllm.load_supervision(str(tmp_path / "fit.jsonl"), str(tmp_path / "search"),
                                                 [str(tmp_path / "ev_k0")], str(tmp_path / "ident"), D)
    assert fit == [fit_item(0)] and len(tops["s"]["top"]) == 10 and tops["s"]["n_evals"] == 300
    assert ev[("s-fit0-ord0", "S_s_k0")]["greedy_match"] is True      # first gold_evidence row wins
    assert idev == {"s-fit0-ord0": True}


# ---- pooling, loss, class weights ----------------------------------------------------------------------

def test_window_pool_averages_eight_contiguous_windows():
    h = torch.arange(16.0).unsqueeze(1)                                # tokens 0..15, one feature
    assert drllm.window_pool(h)[:, 0].tolist() == [0.5, 2.5, 4.5, 6.5, 8.5, 10.5, 12.5, 14.5]


def test_window_pool_drops_the_tail_that_does_not_fill_a_window():
    h = torch.arange(19.0).unsqueeze(1)                                # 19 // 8 = 2 tokens per window, 3 dropped
    assert drllm.window_pool(h)[-1, 0].item() == 14.5


def test_prompts_shorter_than_eight_tokens_repeat_the_last_window():
    h = torch.arange(5.0).unsqueeze(1)
    assert drllm.window_pool(h)[:, 0].tolist() == [0, 1, 2, 3, 4, 4, 4, 4]


@pytest.mark.parametrize("T", [1, 5, 8, 9, 23, 64])
def test_window_pool_matches_the_original(T):
    orig = pytest.importorskip("llm_depth_router.drllm")
    h = torch.randn(T, 4, generator=torch.Generator().manual_seed(T))
    assert torch.equal(drllm.window_pool(h), orig.window_pool(h, 8, pad_to=8))


def test_focal_loss_matches_a_hand_computation():
    logits_, target, alpha = torch.tensor([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), torch.tensor([0, 2]), torch.tensor([1.0, 2.0, 3.0])
    p0 = math.exp(2) / (math.exp(2) + 2)
    p1 = 1 / (2 + math.e)
    expected = (-(1 - p0) ** 2 * math.log(p0) - 3 * (1 - p1) ** 2 * math.log(p1)) / 2
    assert drllm.focal_loss(logits_, target, alpha).item() == pytest.approx(expected, rel=1e-6)


def test_focal_loss_with_gamma_zero_is_class_weighted_cross_entropy():
    g = torch.Generator().manual_seed(0)
    lg, t, a = torch.randn(20, 3, generator=g), torch.randint(0, 3, (20,), generator=g), torch.tensor([.5, 1.0, 1.5])
    ce = torch.nn.functional.cross_entropy(lg, t, reduction="none")
    assert drllm.focal_loss(lg, t, a, gamma=0.0).item() == pytest.approx((a[t] * ce).mean().item(), rel=1e-6)


def test_focal_loss_matches_the_original():
    orig = pytest.importorskip("llm_depth_router.drllm")
    g = torch.Generator().manual_seed(1)
    lg, t, a = torch.randn(30, 3, generator=g), torch.randint(0, 3, (30,), generator=g), torch.tensor([2.0, .3, .7])
    assert torch.equal(drllm.focal_loss(lg, t, a), orig.focal_loss(lg, t, alpha=a, gamma=2.0))


def test_class_weights_by_hand():
    """Effective number (1 - beta^n) / (1 - beta); weights 1 / effective number, normalised to sum to 3."""
    assert drllm.class_weights([1, 1, 2], beta=.5).tolist() == pytest.approx([9 / 8, 9 / 8, 3 / 4])


@pytest.mark.parametrize("counts", [[332, 4848, 2016], [0, 11430, 0], [5, 5, 5]])
def test_class_weights_sum_to_three_and_favour_rare_classes(counts):
    """[332, 4848, 2016]: DeepSeek's few-shot labels; [0, n, 0]: the Gemmas (zero counts clamped to 1, finite)."""
    orig = pytest.importorskip("llm_depth_router.drllm")
    w = drllm.class_weights(counts)
    assert w.sum().item() == pytest.approx(3.0) and torch.isfinite(w).all()
    order = sorted(range(3), key=lambda c: max(1, counts[c]))
    assert w[order[0]] >= w[order[1]] >= w[order[2]]
    assert torch.equal(w, orig.effective_number_weights(counts))


def test_routers_start_with_xavier_weights_and_zero_biases():
    routers = drllm.make_routers(3, 16)
    assert len(routers) == 3 and routers[0](torch.randn(8, 16)).shape == (8, 3)
    assert all(r.linear1.bias.eq(0).all() and r.linear2.bias.eq(0).all() and r.linear1.weight.abs().sum() > 0
               for r in routers)


# ---- forced / routed layer driver ------------------------------------------------------------------------

def test_all_execute_reproduces_the_standard_pass(family_model):
    fam, model, tok = family_model
    ids = ids_for(tok)
    with drllm.Driver(model, counts=[1] * D):
        forced = logits(model, ids)
    with drllm.Driver(model, routers=forced_routers([1] * D)) as drv:
        routed = logits(model, ids)
    assert drv.decisions == [1] * D
    assert torch.equal(forced, logits(model, ids)) and torch.equal(routed, forced)


@pytest.mark.parametrize("counts", [[1, 1, 0, 1, 1, 1], [1, 2, 1, 1, 2, 1], [2, 0, 1, 0, 2, 1]])
def test_skip_and_repeat_decisions_equal_the_program_under_run_program(family_model, counts):
    fam, model, tok = family_model
    ids = ids_for(tok)
    with drllm.Driver(model, counts=counts):
        forced = logits(model, ids)
    with drllm.Driver(model, routers=forced_routers(counts)) as drv:
        routed = logits(model, ids)
    with run_program(model, drllm.labels_to_path(counts)):
        reference = logits(model, ids)
    assert drv.decisions == counts
    assert torch.equal(forced, reference) and torch.equal(routed, reference)


def test_skipping_every_layer_leaves_only_the_embedding_norm_and_head(family_model):
    """The routers may decide 'skip' everywhere; the forward then maps embeddings straight to the logits."""
    fam, model, tok = family_model
    ids = ids_for(tok)
    with drllm.Driver(model, routers=forced_routers([0] * D)) as drv:
        routed = logits(model, ids)
    stack = decoder_stack(model)
    with torch.no_grad():
        reference = model.lm_head(stack.norm(stack.embed_tokens(ids)))[0, -1]
    assert drv.decisions == [0] * D
    assert torch.allclose(routed, reference, atol=1e-5)


def test_repeat_decisions_run_a_layer_twice_in_place_not_a_block_cycle(family_model):
    """Per-layer labels cannot express a block cycle: decisions [.., 2, 2, ..] on layers 2-3 execute
    2,2,3,3, which differs from the block cycle 2,3,2,3 the search may have found."""
    fam, model, tok = family_model
    ids = ids_for(tok)
    with drllm.Driver(model, counts=[1, 1, 2, 2, 1, 1]):
        routed = logits(model, ids)
    with run_program(model, [0, 1, 2, 2, 3, 3, 4, 5]):
        in_place = logits(model, ids)
    with run_program(model, [0, 1, 2, 3, 2, 3, 4, 5]):
        block = logits(model, ids)
    assert torch.equal(routed, in_place) and not torch.allclose(routed, block)


def test_driver_records_every_layers_pooled_input(family_model):
    """Features of every layer, also of layers it then skips (their input is still pooled), in fp16."""
    fam, model, tok = family_model
    ids = ids_for(tok)
    with drllm.Driver(model, counts=[1, 0, 1, 2, 1, 1]) as drv:
        logits(model, ids)
    assert all(f is not None and f.shape == (8, 32) and f.dtype == torch.float16 for f in drv.features)
    with torch.no_grad():
        emb = model.get_input_embeddings()(ids)[0]
    assert torch.equal(drv.features[0], drllm.window_pool(emb).to(torch.float16))   # layer 0 sees the embeddings


def test_driver_restores_the_layers_also_after_an_exception(family_model):
    fam, model, tok = family_model
    ids = ids_for(tok)
    before = logits(model, ids)
    with pytest.raises(RuntimeError):
        with drllm.Driver(model, counts=[0] * D):
            raise RuntimeError("interrupted")
    assert not any("forward" in vars(layer) for layer in decoder_stack(model).layers)
    assert torch.equal(logits(model, ids), before)


def test_driver_features_and_decisions_match_the_original_driver(family_model):
    """Against llm_depth_router.drllm.LayerRouterDriver under the original per-family patch (installed for this
    test only, then removed)."""
    llm_model = pytest.importorskip("llm_depth_router.model")
    orig = pytest.importorskip("llm_depth_router.drllm")
    from dynroute.tests.test_programs import TOKENIZER_NAME
    fam, model, tok = family_model
    ids = ids_for(tok)
    routers = drllm.make_routers(D, 32)
    with torch.no_grad():
        for r in routers:
            r.linear2.weight.mul_(50)                                  # decisions vary with the input
    with drllm.Driver(model, routers=routers) as new:
        logits(model, ids)
    cls = type(decoder_stack(model))
    stock = cls.forward
    try:
        llm_model.apply_ulysses_patch(TOKENIZER_NAME[fam])
        old = orig.LayerRouterDriver(model, mode="routed", routers=routers, capture=True)
        with old:
            logits(model, ids)
    finally:
        cls.forward = stock
        decoder_stack(model).custom_path = None
        for layer in decoder_stack(model).layers:                      # the original leaves bound-method attributes
            vars(layer).pop("forward", None)
    assert new.decisions == old.decisions and torch.equal(torch.stack(new.features), old.feature_block())


# ---- prompts and features ------------------------------------------------------------------------------

@pytest.mark.parametrize("scaffold", ["r1", "qwen3", "none"])
def test_label_prompt_matches_the_original(tiny_qwen3, scaffold):
    """No system prompt and no answer scaffold, only the reasoning-closing prefill (as it ran)."""
    orig = pytest.importorskip("llm_depth_router.drllm")
    _, tok = tiny_qwen3
    q = "Which planet is red?" + drllm.SUFFIX
    text = drllm.label_prompt(tok, q, scaffold)
    assert text == orig.render_label_prompt(tok, q, True, scaffold)
    assert text.endswith(drllm.LABEL_PROMPT[scaffold][0]) and "\\boxed{" not in text


def test_features_are_one_block_per_unique_question(tiny_qwen3):
    model, tok = tiny_qwen3
    rows = [{"question": "Q1" + drllm.SUFFIX, "labels": [1, 1, 0, 1, 2, 1], "dataset": "mmlu_fewshot", "scaffold": "qwen3"},
            {"question": "Q2" + drllm.SUFFIX, "labels": [1] * D, "dataset": "mmlu_fewshot", "scaffold": "qwen3"},
            {"question": "Q1" + drllm.SUFFIX, "labels": [1] * D, "dataset": "mmlu_fewshot", "scaffold": "qwen3"}]
    X, Y, ds = drllm.features(model, tok, rows)
    assert X.shape == (2, D, 8, 32) and X.dtype == torch.float16
    assert Y.tolist() == [[1, 1, 0, 1, 2, 1], [1] * D] and ds == ["mmlu_fewshot"] * 2   # duplicate: first kept


# ---- router training ------------------------------------------------------------------------------------

def separable(n=120, L=2, d=4, seed=0):
    """Features whose class (per layer) is written in feature c of every window: perfectly separable."""
    g = torch.Generator().manual_seed(seed)
    Y = torch.randint(0, 3, (n, L), generator=g)
    X = .1 * torch.randn(n, L, 8, d, generator=g)
    X[torch.arange(n)[:, None], torch.arange(L)[None, :], :, Y] += 3.0
    return X.half(), Y.to(torch.int8)


def test_training_learns_separable_features_and_lowers_the_focal_loss():
    X, Y = separable()
    ds = ["mmlu_fewshot"] * len(X)
    routers, info = drllm.train(X, Y, ds, epochs=30, lr=1e-2, warmup=5, device="cpu")
    assert info["n_train"] == 110 and info["n_eval"] == 10              # first 10 samples of the slice held out
    assert sum(info["class_counts"]) == 110 * 2
    torch.manual_seed(42)
    init = drllm.make_routers(2, 4)                                     # the initial routers of train()

    def loss_acc(rs):
        with torch.no_grad():
            lg = torch.stack([rs[l](X[10:, l].float()).mean(dim=1) for l in range(2)], dim=1)
        y = Y[10:].long()
        return drllm.focal_loss(lg.view(-1, 3), y.view(-1), drllm.class_weights(info["class_counts"])).item(), \
            (lg.argmax(-1) == y).float().mean().item()
    (l0, _), (l1, acc) = loss_acc(init), loss_acc(routers)
    assert l1 < l0 / 10 and acc > .98


def test_training_is_deterministic_for_a_seed():
    X, Y = separable(n=40)
    a, _ = drllm.train(X, Y, ["x"] * 40, epochs=2, warmup=3, device="cpu")
    b, _ = drllm.train(X, Y, ["x"] * 40, epochs=2, warmup=3, device="cpu")
    assert all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))


# ---- routed test arm ------------------------------------------------------------------------------------

def test_answer_decides_once_and_decodes_greedily_under_the_routed_program(tiny_qwen3):
    from dynroute.prompts import render
    from dynroute.selection import exact_match
    model, tok = tiny_qwen3
    decisions = [1, 2, 0, 1, 1, 1]
    prompt = render(tok, "Which planet is red?", "qwen3")
    row = drllm.answer(model, tok, forced_routers(decisions), prompt, "Mars", max_new_tokens=5)
    ids = tok(prompt, return_tensors="pt").input_ids
    with torch.no_grad(), run_program(model, drllm.labels_to_path(decisions)):
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=5, do_sample=False,
                             use_cache=False, pad_token_id=tok.pad_token_id)
    expected = " ".join(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).split("}")[0].split())
    assert row["decisions"] == decisions and row["answer"] == expected
    assert row["correct"] == exact_match(expected, "Mars") and ("ans_conf" in row) == bool(expected)


def test_answer_confidence_scores_the_generated_token_ids(tiny_qwen3, monkeypatch):
    """Tokenisation boundary: Eq. 2 is computed on the generated ids under the routed program (full logits, as
    eval_mmlu.py did), never on a re-encoding of the answer text, which would merge these one-character pieces."""
    model, tok = tiny_qwen3
    decisions = [1, 1, 2, 1, 1, 1]
    prompt = "A: The final answer is \\boxed{"
    pieces = [tok.convert_tokens_to_ids(t) for ch in "Mars}" for t in tok.tokenize(ch)]
    assert pieces != tok.encode("Mars}", add_special_tokens=False)
    gen = torch.tensor([pieces])
    monkeypatch.setattr(model, "generate", lambda input_ids, **kw: torch.cat([input_ids, gen], 1), raising=False)
    row = drllm.answer(model, tok, forced_routers(decisions), prompt, "Mars", max_new_tokens=5)
    ids = tok(prompt, return_tensors="pt").input_ids
    out = torch.cat([ids, gen], 1)
    with torch.no_grad(), run_program(model, drllm.labels_to_path(decisions)):
        lp = torch.log_softmax(model(input_ids=out, use_cache=False).logits[0].float(), -1)
    n0 = ids.shape[1]
    expected = math.exp(sum(lp[n0 - 1 + j, t].item() for j, t in enumerate(pieces)) / len(pieces))
    assert row["answer"] == "Mars" and row["correct"] and row["ans_conf"] == round(expected, 6)
