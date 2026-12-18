"""Selection rules over answer arms (dynroute/selection.py; paper §3.3-3.4, Appendix B).

Arms are built by hand: a few queries in two subjects, rows with an answer, the gold and a confidence. Voting
scenarios follow common self-consistency test cases (unit weights = plain majority, earliest answer wins ties,
answers are normalised before they are compared, one confident vote can outweigh several weak ones)."""
import random

import pytest

from dynroute import selection as S


def row(answer, gt="Paris", conf=None, correct=None):
    r = {"answer": answer, "gt": gt, "ans_conf": conf}
    if correct is not None:
        r["correct"] = correct
    return r


# ---- answer matching -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("raw, norm", [
    ("  Paris ", "paris"), ("'Paris'", "paris"), ('"Paris."', "paris"), ("[Paris]", "paris"),
    ("New   York", "new york"), ("", ""), (None, ""),
])
def test_normalize_strips_whitespace_quotes_brackets_period_and_case(raw, norm):
    assert S.normalize(raw) == norm


def test_exact_match_ignores_all_whitespace_but_not_case():
    """The run-time `correct` field (compare_programs --exact_match): whitespace-insensitive, case-sensitive."""
    assert S.exact_match("New  York", "NewYork")
    assert not S.exact_match("paris", "Paris")
    assert not S.exact_match("", "")                       # an empty answer is never correct


def test_ok_accepts_either_the_runtime_flag_or_the_normalised_match():
    assert S.ok(row("paris."))                             # normalised match
    assert S.ok(row("Lyon", correct=True))                 # run-time flag
    assert not S.ok(row("Lyon"))
    assert not S.ok(row("", gt=""))                        # empty answer vs empty gold is not a hit
    assert not S.ok(None)


def test_subject_of_test_and_fit_ids():
    assert S.subject("high_school_physics-test12-ord0") == "high_school_physics"
    assert S.subject("anatomy-fit3-ord0") == "anatomy"


# ---- macro accuracy --------------------------------------------------------------------------------------------

def test_macro_is_the_mean_of_per_subject_accuracies_not_of_queries():
    hit = {"a-test0": True, "a-test1": True, "a-test2": True, "a-test3": False, "b-test0": False}
    assert S.macro(hit) == pytest.approx((3 / 4 + 0 / 1) / 2)


def test_macro_can_be_restricted_to_subjects():
    hit = {"a-test0": True, "b-test0": False}
    assert S.macro(hit, {"a"}) == 1.0


def test_macro_is_summed_exactly_so_equal_rules_tie_exactly():
    """Cross-fitting breaks ties between parameters; the sum must not depend on the order of subjects."""
    subs = [f"s{i}" for i in range(49)]
    hit = {f"{s}-test{j}": (i * 7 + j) % 3 == 0 for i, s in enumerate(subs) for j in range(20)}
    shuffled = dict(random.Random(0).sample(list(hit.items()), len(hit)))
    assert S.macro(hit) == S.macro(shuffled)


# ---- ConfSwitch, Margin ----------------------------------------------------------------------------------------

def arms_for(q_confs):
    """q_confs: {query: (direct_conf, direct_ok, cot_conf, cot_ok, pp_conf, pp_ok)}"""
    A = {"direct": {}, "cot": {}, "pp": {}}
    for q, (cd, od, cc, oc, cp, op) in q_confs.items():
        for name, c, o in (("direct", cd, od), ("cot", cc, oc), ("pp", cp, op)):
            A[name][q] = row("Paris" if o else "Lyon", conf=c)
    return A


def test_conf_switch_takes_the_most_confident_arm():
    A = arms_for({"a-test0": (.5, False, .9, True, .2, False), "a-test1": (.95, True, .4, False, .3, False)})
    assert S.conf_switch(A) == {"a-test0": True, "a-test1": True}


def test_conf_switch_breaks_ties_cot_then_direct_then_program():
    A = arms_for({"a-test0": (.7, False, .7, True, .7, False),     # all tie -> CoT
                  "a-test1": (.7, True, .1, False, .7, False)})     # Direct and Program tie -> Direct
    assert S.conf_switch(A) == {"a-test0": True, "a-test1": True}


def test_two_arm_conf_switch_ignores_the_third_arm():
    A = arms_for({"a-test0": (.5, False, .1, False, .99, True)})
    assert S.conf_switch(A, ["direct", "cot"]) == {"a-test0": False}


def test_margin_switches_only_when_the_challenger_beats_the_default_by_tau():
    A = arms_for({"a-test0": (.80, True, .70, False, .10, False)})
    assert S.margin(A, "cot", ["direct", "pp"], .05)["a-test0"] is True       # .80 >= .70 + .05
    assert S.margin(A, "cot", ["direct", "pp"], .2)["a-test0"] is False       # .80 <  .70 + .2


def test_margin_at_tau_zero_gives_ties_to_the_challenger():
    """As it ran (>=): a challenger with equal confidence takes the query at tau = 0."""
    A = arms_for({"a-test0": (.7, True, .7, False, .1, False)})
    assert S.margin(A, "cot", ["direct", "pp"], 0)["a-test0"] is True


def test_margin_prefers_the_first_listed_challenger_on_equal_confidence():
    A = arms_for({"a-test0": (.9, True, .1, False, .9, False)})
    assert S.margin(A, "cot", ["direct", "pp"], 0)["a-test0"] is True


# ---- cross-fitting ---------------------------------------------------------------------------------------------

def subjects_hits(good_param):
    """A rule whose parameter `good_param` is right on every query and every other value is wrong."""
    def hits_of(g):
        return {f"s{i}-test{j}": g == good_param for i in range(10) for j in range(3)}
    return hits_of


def test_crossfit_finds_the_parameter_that_is_best_on_training_folds():
    acc, chosen = S.crossfit(subjects_hits(.01))
    assert acc == 1.0 and chosen == [.01] * 5


def test_crossfit_picks_the_lowest_parameter_on_ties():
    acc, chosen = S.crossfit(lambda g: {f"s{i}-test0": True for i in range(10)})
    assert chosen == [0] * 5


def test_crossfit_never_uses_the_held_out_subjects_labels():
    """No leakage: changing only held-out subjects' outcomes cannot change the parameter chosen for them.
    Subjects are dealt round-robin over sorted names, so fold 0 holds s0 and s5."""
    def hits_of(g, flip):
        h = {f"s{i}-test0": g == .1 for i in range(10)}
        if flip:                                         # fold-0 subjects now favour a different parameter
            h.update({"s0-test0": g == .5, "s5-test0": g == .5})
        return h
    _, a = S.crossfit(lambda g: hits_of(g, False))
    _, b = S.crossfit(lambda g: hits_of(g, True))
    assert a[0] == b[0] == .1


# ---- rank-calibrated switch, confidence-weighted vote ------------------------------------------------------------

def test_rank_switch_compares_percentiles_not_raw_confidences():
    """Direct's confidences are all high, CoT's all low: raw ConfSwitch would always pick Direct, the
    rank-calibrated rule picks the arm whose confidence is high *for that arm*."""
    qs = [f"a-test{i}" for i in range(4)]
    A = {"direct": {q: row("Paris" if i == 0 else "Lyon", conf=.90 + .01 * i) for i, q in enumerate(qs)},
         "cot": {q: row("Paris" if i == 0 else "Lyon", conf=.10 + .01 * (3 - i)) for i, q in enumerate(qs)},
         "pp": {q: row("Lyon", conf=.5) for q in qs}}
    pick_cot_first = S.rank_switch(A)
    assert pick_cot_first["a-test0"] is True                 # CoT has its highest percentile on query 0


def test_conf_vote_adds_confidences_of_equal_normalised_answers():
    A = {"direct": {"a-test0": row("paris.", conf=.3)}, "cot": {"a-test0": row("Lyon", conf=.5)},
         "pp": {"a-test0": row(" Paris", conf=.3)}}
    assert S.conf_vote(A)["a-test0"] is True                 # Paris .6 beats Lyon .5


def test_conf_vote_falls_back_to_cot_on_a_tie():
    A = {"direct": {"a-test0": row("Paris", conf=.5)}, "cot": {"a-test0": row("Lyon", conf=.5)},
         "pp": {"a-test0": row("", conf=0)}}
    assert S.conf_vote(A)["a-test0"] is False                # tie -> CoT's (wrong) answer


# ---- weighted votes (Vote15, soft-Vote15, soft-Vote10) ----------------------------------------------------------

def members_of(answers, confs=None):
    confs = confs or [1.0] * len(answers)
    return [{"a-test0": row(a, conf=c)} for a, c in zip(answers, confs)]


def test_vote_with_unit_weights_is_plain_majority():
    members = members_of(["Lyon", "Paris", "Paris"])
    assert S.vote(members, {"a-test0": "Paris"}, lambda s, m: 1.0) == {"a-test0": True}


def test_vote_ties_go_to_the_earliest_member():
    members = members_of(["Lyon", "Paris"])
    assert S.vote(members, {"a-test0": "Paris"}, lambda s, m: 1.0) == {"a-test0": False}


def test_vote_normalises_answers_before_counting():
    members = members_of(["Paris.", " paris", "Lyon"])
    assert S.vote(members, {"a-test0": "Paris"}, lambda s, m: 1.0)["a-test0"] is True


def test_one_heavy_member_can_outvote_several_light_ones():
    members = members_of(["Paris", "Lyon", "Lyon"])
    w = lambda s, m: 3.0 if m == 0 else 1.0
    assert S.vote(members, {"a-test0": "Paris"}, w)["a-test0"] is True


def test_soft_vote_multiplies_by_confidence_and_missing_confidence_follows_the_soft_default():
    members = members_of(["Paris", "Lyon", "Lyon"], confs=[.9, .3, None])
    gold = {"a-test0": "Paris"}
    assert S.vote(members, gold, lambda s, m: 1.0, soft=0.0)["a-test0"] is True    # .9 vs .3 + 0
    assert S.vote(members, gold, lambda s, m: 1.0, soft=1.0)["a-test0"] is False   # .9 vs .3 + 1


def test_empty_answers_and_missing_members_do_not_vote():
    members = [{"a-test0": row("")}, {}, {"a-test0": row("Paris")}]
    assert S.vote(members, {"a-test0": "Paris"}, lambda s, m: 1.0)["a-test0"] is True


def test_vote_with_no_valid_answer_is_wrong():
    assert S.vote([{"a-test0": row("")}], {"a-test0": "Paris"}, lambda s, m: 1.0)["a-test0"] is False


# ---- oracles and the independence null -------------------------------------------------------------------------

def test_oracle_per_query_is_correct_if_any_arm_is():
    A = {"x": {"a-test0": row("Lyon"), "a-test1": row("Paris")}, "y": {"a-test0": row("Paris"), "a-test1": row("Lyon")}}
    assert S.oracle_query(A) == {"a-test0": True, "a-test1": True}


def test_oracle_per_subject_picks_the_best_single_arm_per_subject():
    A = {"x": {"a-test0": row("Paris"), "a-test1": row("Lyon"), "b-test0": row("Lyon")},
         "y": {"a-test0": row("Lyon"), "a-test1": row("Lyon"), "b-test0": row("Paris")}}
    assert S.oracle_subject(A) == pytest.approx((.5 + 1.0) / 2)


def test_transferable_oracle_needs_the_same_arm_right_in_both_draws():
    d1 = [{"a-test0": row("Paris"), "a-test1": row("Paris")}, {"a-test0": row("Lyon"), "a-test1": row("Lyon")}]
    d2 = [{"a-test0": row("Paris")}, {"a-test1": row("Paris")}]        # lean retest: only some rows re-drawn
    assert S.transferable(d1, d2) == {"a-test0": True, "a-test1": False}


def test_independence_null_is_deterministic_and_keeps_each_arms_accuracy():
    qs = [f"a-test{i}" for i in range(10)] + [f"b-test{i}" for i in range(10)]
    arms = [{q: row("Paris" if i % k == 0 else "Lyon") for i, q in enumerate(qs)} for k in (2, 3, 5)]
    v1, v2 = S.independence_null(arms), S.independence_null(arms)
    assert v1 == v2
    assert max(S.macro(S.arm_hits(a)) for a in arms) <= v1 <= 1.0


def test_independence_null_of_identical_arms_exceeds_their_oracle():
    """Identical arms are perfectly correlated: their oracle is one arm's accuracy, while independent arms
    with the same accuracy would cover more queries. This is the paper's 'hindsight below the null' finding."""
    qs = [f"a-test{i}" for i in range(20)]
    arm = {q: row("Paris" if i < 6 else "Lyon") for i, q in enumerate(qs)}
    arms = [arm] * 5
    assert S.macro(S.oracle_query({str(i): a for i, a in enumerate(arms)})) == pytest.approx(.3)
    assert S.independence_null(arms) > .5
