"""The composite routing and program-selection rules of the tables, on small hand-built banks
(dynroute/tables/mmlu7.py, table5.py, ladders.py; paper Appendix B "Selection variants", "Bagging", Appendix E).

  demonstration-gated regime   per subject Direct or CoT by the median demonstration fitness of the standard pass
  stable-candidate Program     per subject, the candidate winning most leave-one-demonstration-out folds
  ConfSwitch {Direct,CoT,Vote15}   the Vote15 answer enters the switch with its most confident voter's confidence
  ladder rung                  Direct / Program / sVote10 / ConfSwitch / Margin / oracles on a toy checkpoint
"""
import gzip
import json

import pytest

from dynroute.tables import mmlu7


def put_arm(bank_dir, name, rows):
    with gzip.open(bank_dir / f"{name}.jsonl.gz", "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def put_search(bank_dir, name, searches):
    with gzip.open(bank_dir / f"{name}.json.gz", "wt") as f:
        json.dump(searches, f)


def row(q, answer, conf=None, gt="Paris"):
    return {"id": q, "answer": answer, "gt": gt, "ans_conf": conf}


# ---- demonstration-gated regime: "median demonstration fitness of the identity program" ------------------------

D = 4
IDENTITY = list(range(D))


@pytest.fixture
def toy_depth(monkeypatch):
    monkeypatch.setitem(mmlu7.DEPTH, "toy", D)


def test_median_fitness_comes_from_the_identity_evidence_pass_when_there_is_one(bank_dir, toy_depth):
    put_arm(bank_dir, "toy_mmlu_idev", [{"id": f"a-fit{i}-ord0", "p_gold": p} for i, p in enumerate([.1, .2, .9])])
    assert mmlu7.demo_fitness_median("toy", {}) == {"a": .2}


def test_median_fitness_otherwise_comes_from_the_identity_entry_of_the_search(bank_dir, toy_depth):
    S = {"a": {"full_reward": .5, "top": [{"path": [0, 1, 1, 2, 3], "p_gold_items": [.9] * 3},
                                          {"path": IDENTITY, "p_gold_items": [.1, .3, .8]}]}}
    assert mmlu7.demo_fitness_median("toy", S) == {"a": .3}              # the median, not the mean (.4)


def test_median_fitness_falls_back_to_the_mean_reward_when_the_identity_is_not_in_the_top_10(bank_dir, toy_depth):
    S = {"a": {"full_reward": .45, "top": [{"path": [0, 1, 1, 2, 3], "p_gold_items": [.9] * 3}]}}
    assert mmlu7.demo_fitness_median("toy", S) == {"a": .45}


def test_a_program_that_drops_the_last_layers_is_not_the_identity(bank_dir, toy_depth):
    """[0, 1, 2] equals range(len(path)), which the original check accepted; it skips layer 3."""
    S = {"a": {"full_reward": .45, "top": [{"path": [0, 1, 2], "p_gold_items": [.9] * 3}]}}
    assert mmlu7.demo_fitness_median("toy", S) == {"a": .45}


def gate_arms():
    """Direct right and CoT wrong on subject a; the reverse on subject b."""
    A = {"direct": {}, "cot": {}}
    for s, direct_right in (("a", True), ("b", False)):
        A["direct"][f"{s}-test0"] = row(f"{s}-test0", "Paris" if direct_right else "Lyon")
        A["cot"][f"{s}-test0"] = row(f"{s}-test0", "Lyon" if direct_right else "Paris")
    return A


def test_gate_answers_with_direct_where_the_median_fitness_reaches_theta():
    A, med = gate_arms(), {"a": .6, "b": .2}
    assert mmlu7.demo_gate(A, med, .6) == {"a-test0": True, "b-test0": True}     # inclusive: .6 >= .6 -> Direct
    assert mmlu7.demo_gate(A, med, .62) == {"a-test0": False, "b-test0": True}   # a now below -> CoT


def test_gate_at_the_ends_of_the_grid_is_always_direct_or_always_cot():
    A, med = gate_arms(), {"a": .6, "b": .2}
    assert mmlu7.demo_gate(A, med, 0) == {"a-test0": True, "b-test0": False}     # Direct everywhere
    assert mmlu7.demo_gate(A, med, 1) == {"a-test0": False, "b-test0": True}     # CoT everywhere


# ---- stable-candidate Program -----------------------------------------------------------------------------------

def stable_pick(*fitness):
    """Run stable_candidate on one subject whose candidate k has per-demonstration fitness fitness[k] (a list) or
    only a mean reward (a float); return the index of the candidate it answers with."""
    S = {"a": {"top": [{"p_gold_items": f} if isinstance(f, list) else {"reward": f} for f in fitness]}}
    only_right = lambda k: [{"a-test0": row("a-test0", "Paris" if j == k else "Lyon")} for j in range(len(fitness))]
    picks = [k for k in range(len(fitness)) if mmlu7.stable_candidate(S, only_right(k))["a-test0"]]
    assert len(picks) == 1
    return picks[0]


def test_a_candidate_best_on_every_demonstration_is_chosen():
    assert stable_pick([.5] * 10, [.9] * 10, [.7] * 10) == 1


def test_leave_one_out_can_overrule_the_arg_max():
    """Candidate 0 has the larger mean (.360 vs .356) but candidate 1 wins 6 of the 10 leave-one-out folds."""
    c0, c1 = [.6] * 6 + [0.] * 4, [.3] * 6 + [.44] * 4
    assert sum(c0) / 10 > sum(c1) / 10
    assert stable_pick(c0, c1) == 1


def test_equal_fold_wins_go_to_the_larger_total_fitness():
    c0, c1 = [.6] * 5 + [0.] * 5, [.3] * 5 + [.29] * 5                  # 5 folds each; totals 3.0 vs 2.95
    assert stable_pick(c0, c1) == 0


def test_equal_wins_and_totals_go_to_the_candidate_that_won_the_first_fold():
    """Not to the earlier candidate: candidate 1 wins folds 0-4, candidate 0 folds 5-9."""
    assert stable_pick([.6] * 5 + [0.] * 5, [0.] * 5 + [.6] * 5) == 1


def test_a_candidate_stored_without_per_demonstration_fitness_competes_with_its_mean_reward():
    assert stable_pick(.5, [.4] * 10) == 0


# ---- ConfSwitch {Direct, CoT, Vote15} (Table 5) --------------------------------------------------------------------

def switch_vote15(direct, cot, members, weights=None):
    """direct, cot: (answer, conf); members: [(answer, conf)]; one query of subject a, gold Paris."""
    from dynroute.tables.table5 import conf_switch_vote15
    q = "a-test0"
    A = {"direct": {q: row(q, *direct)}, "cot": {q: row(q, *cot)}}
    arms = [{q: row(q, *m)} for m in members]
    w = {"a": weights or {m: 1.0 for m in range(len(members))}}
    return conf_switch_vote15(A, arms, w)[q]


def test_vote15_enters_the_switch_with_its_most_confident_voter():
    """Paris wins the vote 2:1 and carries .8 (its best voter), beating Direct .7 and CoT .75; the .95 of the
    losing Lyon voter plays no role."""
    assert switch_vote15(("Lyon", .7), ("Lyon", .75), [("Paris", .2), ("Paris", .8), ("Lyon", .95)])


def test_vote15_is_not_chosen_when_a_reasoning_arm_is_more_confident():
    assert not switch_vote15(("Lyon", .7), ("Lyon", .85), [("Paris", .2), ("Paris", .8), ("Lyon", .95)])


def test_confidence_ties_in_the_vote15_switch_go_to_the_alphabetically_larger_answer():
    """As run (max over (confidence, answer) pairs): not the CoT > Direct > Program order of ConfSwitch."""
    assert not switch_vote15(("Lyon", .1), ("Rome", .8), [("Paris", .8)])      # 'rome' > 'paris'
    assert switch_vote15(("Lyon", .1), ("Berlin", .8), [("Paris", .8)])        # 'paris' > 'berlin'


def test_an_arm_without_confidence_is_left_out_of_the_vote15_switch():
    """Unlike ConfSwitch, where a missing confidence counts as 0 and CoT would win the tie at 0."""
    assert switch_vote15(("Paris", 0.0), ("", None), [])


def test_a_vote_whose_voters_have_no_confidence_is_left_out():
    assert switch_vote15(("Paris", .3), ("Lyon", .2), [("Lyon", None), ("Lyon", None)])


def test_the_vote15_switch_without_any_candidate_is_wrong():
    assert not switch_vote15(("", None), ("", None), [("", None)])


def test_vote15_weights_decide_the_vote_before_confidences_matter():
    """One heavy member outvotes two light ones; the winner then carries its own confidence (.3)."""
    assert switch_vote15(("Lyon", .2), ("Lyon", .25), [("Paris", .3), ("Lyon", .9), ("Lyon", .9)],
                         weights={0: 3.0, 1: 1.0, 2: 1.0})


# ---- one ladder rung (Tables 8/9) on a toy checkpoint ---------------------------------------------------------------

@pytest.fixture
def toy_rung(bank_dir):
    """Five subjects x two queries, OLMo depth 32.
       Direct: wrong on test0 (conf .5), right on test1 (conf .85).
       Candidate 0 ("Program"): right on test0, wrong on test1 (conf .9 on both).
       Candidate 3: right on test1 only (conf .1).  Others: wrong (conf .1).
       The search's top-1 is the standard pass on subject s0 only; elsewhere it is a program that drops layer 31.
       Second draw (lean retest of the first-draw hits): candidate 0 repeats its hits, Direct and candidate 3 do not."""
    subs, tag = [f"s{i}" for i in range(5)], "ol_toy"
    qs = [f"{s}-test{j}" for s in subs for j in range(2)]
    put_arm(bank_dir, f"{tag}_direct", [row(q, "Paris", .85) if q.endswith("test1") else row(q, "Lyon", .5) for q in qs])
    for k in range(10):
        right = {0: "test0", 3: "test1"}.get(k)
        conf = .9 if k == 0 else .1
        put_arm(bank_dir, f"{tag}_cand_k{k}", [row(q, "Paris" if right and q.endswith(right) else "Lyon", conf) for q in qs])
    def path(s, k):
        if k == 0:
            return list(range(32)) if s == "s0" else list(range(31))
        return [0] * k + list(range(32))                                 # lower-ranked programs: cycles of layer 0
    put_search(bank_dir, f"{tag}_mcts", {s: {"full_reward": .5, "top": [
        {"path": path(s, k), "p_gold_items": [.9 if k == 0 else .5] * 10} for k in range(10)]} for s in subs})
    put_arm(bank_dir, f"{tag}_direct_r2", [row(q, "Lyon", .5) for q in qs if q.endswith("test1")])
    put_arm(bank_dir, f"{tag}_cand_k0_r2", [row(q, "Paris", .9) for q in qs if q.endswith("test0")])
    put_arm(bank_dir, f"{tag}_cand_k3_r2", [row(q, "Lyon", .1) for q in qs if q.endswith("test1")])
    return tag


def test_toy_rung_every_column(toy_rung):
    from dynroute.tables.ladders import rung
    out = rung(toy_rung)
    expected = {
        "Direct": .5, "Program": .5,
        "sVote10": .5,          # test0: Paris .9x.9 = .81 > Lyon 9 x .5x.1 = .45; test1: Paris .05 < Lyon 1.21
        "ConfSwitch": .5,       # over Direct and Program only: Program (.9 > .5, .9 > .85) everywhere
        "Margin": 1.0,          # Direct default; with tau = .1 or .2 Program takes test0 (.9 >= .5 + tau) but
                                # not test1 (.9 < .85 + tau): every fold picks such a tau
        "conf.": .675,          # median confidence of the standard pass: (.5 + .85) / 2
        "identity": 1,          # the search's top-1 is the full standard pass on s0 only
        "hinds.": 1.0,          # candidate 0 on test0; Direct and candidate 3 on test1
        "transf.": .5,          # only candidate 0's hits repeat in the second draw
        "luck": .5, "transf. - Direct": 0.0,
    }
    assert {k: out[k] for k in expected} == pytest.approx(expected)
    assert .5 <= out["null"] <= 1.0 and "Vote15" not in out          # no bagged members on this rung
