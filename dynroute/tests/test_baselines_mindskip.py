"""MindSkip / Router-Tuning baseline (dynroute/baselines/mindskip.py; Table 7, Appendix D).

Covers the calibration data and its encoding, the straight-through gate, attaching/detaching the gates, the
Mixture-of-Depths invariants (capacity = share of gates on; a gate that is off removes exactly the attention
sub-layer), the lambda selection rule as it ran, training (only router parameters change) and the frozen-mask
test arm. Original-code references: scripts/baselines/train_mindskip.py and llm_depth_router/mindskip.py."""
import math
import os
import random

import pytest

torch = pytest.importorskip("torch")

from dynroute.baselines import mindskip                                       # noqa: E402
from dynroute.programs import decoder_stack                                    # noqa: E402
from dynroute.tests.conftest import _load                                      # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def last_logits(model, ids):
    with torch.no_grad():
        return model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0, -1]


def ids_for(tok):
    return tok("Q: Which planet is red?\nA: The final answer is \\boxed{", return_tensors="pt").input_ids


def set_router(gates, i, value):
    with torch.no_grad():
        gates[i].router.weight.fill_(value)


def switch_off(gates, off):
    """Pin the masks (as a frozen prompt-pass mask would): layers in `off` gated off, the others on."""
    for i, g in gates.items():
        g.frozen = torch.zeros(1, 1) if i in off else torch.ones(1, 1)


@pytest.fixture
def gated(family_model):
    """(family, model, tok, gates) with gates attached; always detached afterwards."""
    fam, model, tok = family_model
    gates = mindskip.attach(model)
    try:
        yield fam, model, tok, gates
    finally:
        mindskip.detach(model, gates)


# ---- calibration data and encoding ---------------------------------------------------------------------

FIT = [{"id": f"s{s}-fit{i}-ord0", "pid": f"s{s}", "question": f"Q{s}.{i}", "answer": f"A{s}.{i}"}
       for s in range(3) for i in range(4)]


def test_fewshot_calibration_is_one_user_assistant_pair_per_fit_item():
    rows = mindskip.fewshot_calibration(FIT)
    assert sorted(r["id"] for r in rows) == sorted(r["id"] for r in FIT)
    by_id = {r["id"]: r for r in rows}
    for it in FIT:
        assert by_id[it["id"]]["messages"] == [{"role": "user", "content": it["question"]},
                                              {"role": "assistant", "content": it["answer"]}]
        assert by_id[it["id"]]["dataset"] == it["pid"]


def test_fewshot_calibration_is_shuffled_deterministically_with_seed_233():
    """Shuffled so the 50-row validation tail mixes subjects (mindskip_fs_data.py, seed 233)."""
    expected = list(FIT)
    random.Random(233).shuffle(expected)
    assert [r["id"] for r in mindskip.fewshot_calibration(FIT)] == [r["id"] for r in expected]
    assert mindskip.fewshot_calibration(FIT) == mindskip.fewshot_calibration(FIT)


def test_encode_masks_everything_but_the_assistant_turn(tiny_qwen3):
    """Loss only on the assistant tokens, which end with EOS (official Router-Tuning encoding)."""
    _, tok = tiny_qwen3
    msgs = [{"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "4"}]
    ids, labels = mindskip.encode(msgs, tok, 2048)
    text = "<|user|>\nWhat is 2+2?\n<|assistant|>\n4" + tok.eos_token
    assert ids[0].tolist() == tok(text).input_ids                     # literal format, NOT the chat template
    kept = [t for t, lab in zip(ids[0].tolist(), labels[0].tolist()) if lab != -100]
    n_prefix = len(tok("<|user|>\nWhat is 2+2?\n<|assistant|>\n").input_ids)
    assert kept == ids[0, n_prefix:].tolist() and kept[-1] == tok.eos_token_id


def test_encode_without_an_assistant_turn_has_nothing_to_learn(tiny_qwen3):
    _, tok = tiny_qwen3
    assert mindskip.encode([{"role": "user", "content": "hello"}], tok, 2048) is None


def test_encode_truncates_to_the_sequence_length(tiny_qwen3):
    _, tok = tiny_qwen3
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "word " * 200}]
    ids, labels = mindskip.encode(msgs, tok, 32)
    assert ids.shape[1] == labels.shape[1] == 32


def test_encode_retokenises_the_joined_text_as_the_official_code_did(tiny_qwen3):
    """Tokenisation boundary: unlike Eq. 1 scoring (readout.fitness concatenates separately encoded ids), the
    official Router-Tuning encoder tokenises the JOINED text and places the loss boundary at the token count of
    the prefix. Here the assistant text glues onto the prefix's final newline; the kept span is exactly the
    joined tokens after that count (as it ran), not the separately encoded assistant ids."""
    _, tok = tiny_qwen3
    msgs = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "\n\nyes"}]   # stripped -> "yes"
    ids, labels = mindskip.encode(msgs, tok, 2048)
    n_prefix = len(tok("<|user|>\nx\n<|assistant|>\n").input_ids)
    assert (labels[0, :n_prefix] == -100).all() and (labels[0, n_prefix:] != -100).all()


@pytest.mark.parametrize("n_rows", [6])
def test_encode_matches_the_original_train_mindskip(tiny_qwen3, n_rows, monkeypatch):
    monkeypatch.syspath_prepend(os.path.join(REPO, "scripts", "baselines"))
    torch_orig = pytest.importorskip("train_mindskip")
    _, tok = tiny_qwen3
    rows = [{"messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": f"q{i} " * (i + 1)},
                          {"role": "assistant", "content": f"answer {i}"}]} for i in range(n_rows)]
    for seqlen in (2048, 12):
        for r in rows:
            new, old = mindskip.encode(r["messages"], tok, seqlen), torch_orig.encode_with_messages_format(r, tok, seqlen)
            if (old["labels"] != -100).sum() == 0:
                assert new is None
            else:
                assert new[0][0].equal(old["input_ids"]) and new[1][0].equal(old["labels"])


# ---- straight-through gate -----------------------------------------------------------------------------

def test_straight_through_forward_is_hard_and_backward_is_identity():
    x = torch.tensor([-.3, 0.0, .2], requires_grad=True)
    y = mindskip._STE.apply(x)
    assert y.tolist() == [0.0, 1.0, 1.0]                                # threshold at score >= .5 (x >= 0)
    (y * torch.tensor([1.0, 2.0, 3.0])).sum().backward()
    assert x.grad.tolist() == [1.0, 2.0, 3.0]


def test_zero_initialised_gate_starts_on():
    """Zero init -> score exactly .5 -> mask 1 under '>=': an untrained router is the standard pass."""
    g = mindskip.Gate(8).eval()
    assert g.decide(torch.randn(1, 5, 8)).item() == 1.0


@pytest.mark.parametrize("w, mask", [(1.0, 1.0), (-1.0, 0.0)])
def test_gate_decides_on_the_sequence_mean(w, mask):
    g = mindskip.Gate(4).eval()
    with torch.no_grad():
        g.router.weight.fill_(w)
    h = torch.tensor([[[1.0, 1, 1, 1], [3.0, 3, 3, 3]]])               # mean 2 per dimension -> score sigmoid(8 w)
    assert g.decide(h).item() == mask


def test_gate_capacity_loss_in_training_mode_only():
    """Training: relu(capacity - .5) per layer (.5 when the gate is on); eval and frozen masks carry no loss."""
    g = mindskip.Gate(4).train()
    g.decide(torch.ones(1, 3, 4))
    assert g.loss.item() == .5
    g.eval()
    g.decide(torch.ones(1, 3, 4))
    assert g.loss is None
    g.train()
    g.frozen = torch.zeros(1, 1)
    assert g.decide(torch.ones(1, 3, 4)).item() == 0.0 and g.loss is None


@pytest.mark.parametrize("N, layers", [(6, [2, 3, 4]), (28, list(range(13, 27))), (32, list(range(15, 31))),
                                       (60, list(range(29, 59)))])
def test_routed_layers_are_the_deepest_half_except_the_last(N, layers):
    """floor(N/2) layers ending one before the last (official is_mod; e.g. DeepSeek 13-26 in the val_reports)."""
    assert mindskip.routed_layers(N) == layers


# ---- attaching gates, Mixture-of-Depths invariants ----------------------------------------------------------

def test_untrained_gates_leave_the_model_bit_identical(family_model):
    fam, model, tok = family_model
    ids = ids_for(tok)
    before = last_logits(model, ids)
    gates = mindskip.attach(model)
    try:
        assert torch.equal(last_logits(model, ids), before)
    finally:
        mindskip.detach(model, gates)


def test_detach_restores_the_model(family_model):
    fam, model, tok = family_model
    ids = ids_for(tok)
    before = last_logits(model, ids)
    gates = mindskip.attach(model)
    switch_off(gates, list(gates))
    assert not torch.equal(last_logits(model, ids), before)
    mindskip.detach(model, gates)
    assert torch.equal(last_logits(model, ids), before)
    assert not any(hasattr(layer, "mindskip_gate") for layer in decoder_stack(model).layers)
    assert not any(layer._forward_hooks or layer._forward_pre_hooks for layer in decoder_stack(model).layers)


@pytest.mark.parametrize("off", [[], [2], [2, 4], [2, 3, 4]])
def test_capacity_is_the_share_of_gates_on(gated, off):
    fam, model, tok, gates = gated
    switch_off(gates, off)
    last_logits(model, ids_for(tok))
    assert mindskip.capacity(gates) == pytest.approx(1 - len(off) / len(gates), abs=1e-9)


def test_gate_off_removes_exactly_the_attention_sublayer(gated):
    """Mixture-of-Depths invariant: a layer whose gate is off computes residual + MLP(norm(residual)), i.e. its
    attention branch contributes nothing. Reference: the same model with that layer's attention output zeroed."""
    fam, model, tok, gates = gated
    ids = ids_for(tok)
    switch_off(gates, [3])                                              # only layer 3 off
    routed = last_logits(model, ids)
    assert gates[3].mask.item() == 0.0 and all(gates[i].mask.item() == 1.0 for i in gates if i != 3)
    mindskip.detach(model, gates)
    attn = decoder_stack(model).layers[3].self_attn
    h = attn.register_forward_hook(lambda m, a, out: (torch.zeros_like(out[0]),) + tuple(out[1:])
                                   if isinstance(out, tuple) else torch.zeros_like(out))
    try:
        reference = last_logits(model, ids)
    finally:
        h.remove()
    gates.update(mindskip.attach(model))                                # the fixture detaches again
    assert torch.equal(routed, reference)


def test_gates_match_the_original_llm_depth_router_mindskip(gated):
    """Same logits and masks as the original hook implementation for the same random router weights."""
    orig = pytest.importorskip("llm_depth_router.mindskip")
    fam, model, tok, gates = gated
    ids = ids_for(tok)
    g = torch.Generator().manual_seed(1)
    W = {i: torch.randn(1, model.config.hidden_size, generator=g) * 3 for i in gates}
    with torch.no_grad():
        for i in gates:
            gates[i].router.weight.copy_(W[i])
    new, new_masks = last_logits(model, ids), [gates[i].mask.item() for i in gates]
    state = mindskip.state(gates, model)
    mindskip.detach(model, gates)
    ctl = orig.attach_mindskip(model)
    try:
        ctl.load_routers(state)                                         # also: our routers.pt format loads there
        old = last_logits(model, ids)
        assert torch.equal(new, old) and [ctl.gates[i].last_mask.item() for i in ctl.layer_indices] == new_masks
    finally:
        ctl.detach()
        gates.update(mindskip.attach(model))


def test_router_state_round_trip(gated, tmp_path):
    fam, model, tok, gates = gated
    for i in gates:
        set_router(gates, i, float(i))
    path = tmp_path / "routers.pt"
    torch.save(mindskip.state(gates, model), path)
    meta = torch.load(path)["meta"]
    assert meta["layer_indices"] == list(gates) and meta["n_layers"] == 6 and meta["format"] == "mindskip.v1"
    for i in gates:
        set_router(gates, i, 0.0)
    mindskip.load(gates, path)
    assert all(gates[i].router.weight.eq(float(i)).all() for i in gates)


# ---- lambda selection (frozen rule, as it ran) -----------------------------------------------------------

def rep(lam, cap, ce):
    return {"lambda": lam, "realized_capacity": cap, "val_ce": ce}


def test_selection_takes_the_lowest_validation_ce_inside_the_band():
    reps = [rep(.001, .45, 2.0), rep(.01, .55, 1.5), rep(.1, .8, 1.0)]
    assert mindskip.select(reps)["lambda"] == .01                      # .1 has lower CE but is out of band


@pytest.mark.parametrize("caps, chosen", [((.8283, .7994, .653), .1),   # DeepSeek transfer (stored val_reports)
                                          ((.6013, .6453, .7107), .001),  # Gemma-26B few-shot
                                          ((.30, .35, .68), .01)])       # below the band counts too
def test_selection_falls_back_to_the_capacity_closest_to_one_half(caps, chosen):
    """No lambda in [.4, .6]: the run closest to .5 is taken (as it ran; Appendix D states only the band)."""
    reps = [rep(lam, c, 1.0 + k) for k, (lam, c) in enumerate(zip(mindskip.LAMBDAS, caps))]
    assert mindskip.select(reps)["lambda"] == chosen


def test_selection_band_edges_are_inclusive():
    assert mindskip.select([rep(.001, .4, 3.0), rep(.1, .61, 1.0)])["lambda"] == .001
    assert mindskip.select([rep(.001, .6, 3.0), rep(.1, .39, 1.0)])["lambda"] == .001


# ---- training ------------------------------------------------------------------------------------------

@pytest.fixture
def fresh_qwen2():
    """A tiny model of our own (training freezes the backbone and leaves gates attached)."""
    return _load("qwen2")


def calib_rows(n):
    return [{"messages": [{"role": "user", "content": f"Name the colour number {i}."},
                          {"role": "assistant", "content": f"Colour {i} is blue."}]} for i in range(n)]


def test_one_router_step_lowers_the_objective_and_touches_only_routers(fresh_qwen2):
    """Router-Tuning: CE + lambda * capacity term; one SGD step on the routers (straight-through gradient) lowers
    the objective, and every backbone parameter is bit-identical afterwards (no gradient reaches it)."""
    model, tok = fresh_qwen2
    for p in model.parameters():
        p.requires_grad_(False)
    backbone = {k: v.clone() for k, v in model.state_dict().items()}
    gates = mindskip.attach(model)
    ids, labels = mindskip.encode(calib_rows(1)[0]["messages"], tok, 2048)
    opt = torch.optim.SGD([g.router.weight for g in gates.values()], lr=50.0)

    def objective():
        ce = model(input_ids=ids, labels=labels, use_cache=False).loss
        return ce.float() + 10.0 * sum(g.loss for g in gates.values())
    model.train()
    before = objective()
    before.backward()
    assert all(g.router.weight.grad is not None and g.router.weight.grad.abs().sum() > 0 for g in gates.values())
    assert all(p.grad is None for p in model.parameters() if not any(p is g.router.weight for g in gates.values()))
    opt.step()
    with torch.no_grad():
        after = objective()
    model.eval()
    assert after.item() < before.item()
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in backbone.items())
    mindskip.detach(model, gates)


def test_train_holds_out_the_tail_and_counts_the_trailing_update(fresh_qwen2):
    """7 rows, 2 for validation, batch 2: updates after micro-steps 2 and 4 plus the trailing partial window = 3
    (train_mindskip.py flushes the remainder). Only router weights change."""
    model, tok = fresh_qwen2
    backbone = {k: v.clone() for k, v in model.state_dict().items()}
    gates, report = mindskip.train(model, tok, calib_rows(7), .1, max_samples=7, val_samples=2, global_bs=2,
                                   seqlen=64, lr=1e-1)
    try:
        assert report["updates"] == 3 and report["val_samples"] == 2
        assert 0 <= report["realized_capacity"] <= 1 and report["val_ce"] > 0
        assert any(g.router.weight.abs().sum() > 0 for g in gates.values())      # routers moved from zero
        assert all(torch.equal(v, model.state_dict()[k]) for k, v in backbone.items())
        assert not model.training
    finally:
        mindskip.detach(model, gates)


# ---- frozen-mask test arm -------------------------------------------------------------------------------

def test_answer_row_reports_the_prompt_pass_routing(gated):
    """One prompt pass decides the mask, which stays frozen for decoding and is released afterwards;
    the row's capacity and skip list agree with each other; 'correct' is the run-time exact match."""
    from dynroute.prompts import render
    from dynroute.selection import exact_match
    fam, model, tok, gates = gated
    gates[3].frozen = torch.zeros(1, 1)                                 # layer 3 off; the others decide (zero init: on)
    prompt = render(tok, "Which planet is red?", "plain")
    torch.manual_seed(0)
    row = mindskip.answer(model, tok, gates, prompt, "Mars", dict(temperature=.6, top_p=.95), max_new_tokens=5)
    assert row["skip_layers"] == [3]
    assert row["mindskip_capacity"] == round(1 - 1 / len(gates), 4)
    assert row["correct"] == exact_match(row["answer"], "Mars")
    assert ("ans_conf" in row) == bool(row["answer"]) and 0 < row.get("ans_conf", 1) <= 1
    assert all(g.frozen is None for g in gates.values())
    gates[3].frozen = torch.zeros(1, 1)                                 # same routing and seed -> same row
    torch.manual_seed(0)
    assert mindskip.answer(model, tok, gates, prompt, "Mars", dict(temperature=.6, top_p=.95), max_new_tokens=5) == row


def test_answer_confidence_scores_the_generated_token_ids(gated, monkeypatch):
    """Tokenisation boundary: Eq. 2 is computed on the GENERATED ids, never on a re-tokenisation of the answer
    text. The generated ids here spell 'Mars}' in pieces that a joint re-encoding would merge."""
    fam, model, tok, gates = gated
    prompt = "A: The final answer is \\boxed{"
    render_ids = tok(prompt, return_tensors="pt").input_ids
    pieces = [tok.convert_tokens_to_ids(t) for ch in "Mars}" for t in tok.tokenize(ch)]     # one id per character
    assert pieces != tok.encode("Mars}", add_special_tokens=False)       # joint encoding would differ
    gen = torch.tensor([pieces])
    monkeypatch.setattr(model, "generate", lambda input_ids, **kw: torch.cat([input_ids, gen], 1), raising=False)
    row = mindskip.answer(model, tok, gates, prompt, "Mars", {}, max_new_tokens=5)
    out = torch.cat([render_ids, gen], 1)
    with torch.no_grad():
        lp = torch.log_softmax(model(input_ids=out, use_cache=False).logits[0].float(), -1)
    n0 = render_ids.shape[1]
    expected = math.exp(sum(lp[n0 - 1 + j, t].item() for j, t in enumerate(pieces)) / len(pieces))
    assert row["answer"] == "Mars" and row["correct"]
    assert row["ans_conf"] == round(expected, 6)                       # rows store 6 decimals
