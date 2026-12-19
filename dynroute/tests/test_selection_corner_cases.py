"""Corner cases of the selection rules (dynroute/selection.py) against their descriptions in the paper
(§3.3 "Confidence-based selection", §3.4 "Oracles", Appendix B "Selection variants" and "Bagging").

Each test builds a few queries by hand, states the description it checks, and asserts which arm answers.
Cases where the code follows the run rather than the wording of the paper say so ("as run"). The last
section checks properties that must hold on ANY arms, over many random arms with frequent confidence
ties and missing values.

How often the corner cases occur in the stored arms of the seven models (980 queries each):
  - CoT has no answer and no confidence on 1 (ds), 5 (lm8) and 7 (q35) queries; Direct and Program always have one.
  - Direct and Program have equal confidence on 64-969 queries per model (the Program is often the standard pass);
    CoT ties the best challenger on 25 (q3), 167 (gm26) and 462 (gm31) queries, where the CoT-default
    Margin rule at tau = 0 hands the query to the challenger.
  - Every bagging member has a weight for every subject, and every member answer has a confidence."""
import random

import pytest

from dynroute import selection as S


def row(answer, conf=None, gt="Paris", correct=None):
    r = {"answer": answer, "gt": gt, "ans_conf": conf}
    if correct is not None:
        r["correct"] = correct
    return r


def three_arms(direct, cot, pp, q="a-test0"):
    """One query; each argument is (answer, confidence)."""
    return {name: {q: row(*a)} for name, a in (("direct", direct), ("cot", cot), ("pp", pp))}


def picked(rule_hits, q="a-test0"):
    return rule_hits[q]


# ---- ConfSwitch: "the arm of highest confidence, ties broken in the fixed order CoT > Direct > Program" -----------

def test_a_missing_confidence_counts_as_zero():
    """A CoT chain that never produced an answer has no confidence; it cannot win against a confident arm."""
    A = three_arms(direct=("Paris", .3), cot=("", None), pp=("Lyon", .2))
    assert picked(S.conf_switch(A)) is True


def test_when_no_arm_has_a_confidence_cot_answers():
    A = three_arms(direct=("Paris", None), cot=("Lyon", None), pp=("Paris", None))
    assert picked(S.conf_switch(A)) is False


def test_a_missing_cot_confidence_ties_with_a_zero_confidence_and_cot_answers():
    """As run: None and 0.0 are the same confidence, so the tie order applies."""
    A = three_arms(direct=("Paris", 0.0), cot=("", None), pp=("Lyon", 0.0))
    assert picked(S.conf_switch(A)) is False


@pytest.mark.parametrize("names", [["direct", "cot", "pp"], ["pp", "direct", "cot"], ["cot", "pp", "direct"]])
def test_the_tie_order_does_not_depend_on_the_order_the_arms_are_listed(names):
    A = three_arms(direct=("Lyon", .8), cot=("Paris", .8), pp=("Lyon", .8))
    assert picked(S.conf_switch(A, names)) is True                       # CoT, however listed


def test_direct_beats_program_on_a_tie_when_cot_is_not_an_arm():
    A = three_arms(direct=("Paris", .8), cot=("Lyon", .99), pp=("Lyon", .8))
    assert picked(S.conf_switch(A, ["pp", "direct"])) is True


def test_an_arm_outside_the_tie_order_loses_ties_to_the_three_main_arms():
    A = three_arms(direct=("Lyon", .8), cot=("Lyon", .1), pp=("Paris", .8))
    A["vote"] = {"a-test0": row("Lyon", .8)}
    assert picked(S.conf_switch(A, ["vote", "pp"])) is True              # Program before "vote"


def test_a_one_arm_switch_is_that_arm():
    A = three_arms(direct=("Paris", .1), cot=("Lyon", .9), pp=("Lyon", .9))
    assert S.conf_switch(A, ["direct"]) == S.arm_hits(A["direct"])


# ---- Margin: "a challenger takes the query only if its confidence exceeds the default's by tau" ------------------

def test_margin_at_tau_zero_switches_on_equal_confidence():
    """As run, '>=': at tau = 0 an equally confident challenger takes the query (the paper says 'exceeds')."""
    A = three_arms(direct=("Paris", .8), cot=("Lyon", .8), pp=("Lyon", .1))
    assert picked(S.margin(A, "cot", ["direct", "pp"], 0)) is True
    assert picked(S.margin(A, "cot", ["direct", "pp"], .001)) is False


def test_margin_without_a_default_confidence_hands_the_query_to_any_challenger_at_tau_zero():
    """CoT without an answer has no confidence; at tau = 0 even a challenger without a confidence takes over."""
    A = three_arms(direct=("Paris", None), cot=("", None), pp=("Lyon", None))
    assert picked(S.margin(A, "cot", ["direct", "pp"], 0)) is True       # Direct, the first challenger
    assert picked(S.margin(A, "cot", ["direct", "pp"], .1)) is False     # 0 < 0 + .1: the empty CoT stays


def test_margin_compares_only_the_most_confident_challenger():
    """The second challenger is never consulted, even if it alone would clear the margin with a right answer."""
    A = three_arms(direct=("Lyon", .9), cot=("Rome", .5), pp=("Paris", .85))
    assert picked(S.margin(A, "cot", ["direct", "pp"], .2)) is False     # Direct (.9) is chosen and is wrong


def test_direct_default_margin_with_program_as_only_challenger_never_uses_cot():
    """Routing without reasoning (Table 6 'Margin, Direct default, Program')."""
    A = three_arms(direct=("Lyon", .5), cot=("Paris", 1.0), pp=("Lyon", .4))
    for tau in S.TAU_GRID:
        assert picked(S.margin(A, "direct", ["pp"], tau)) is False


def test_margin_switches_on_fewer_queries_as_tau_grows():
    """Default always wrong, challengers always right: the hits are exactly the switched queries."""
    rng = random.Random(0)
    qs = [f"a-test{i}" for i in range(200)]
    A = {"cot": {q: row("Lyon", rng.random()) for q in qs},
         "direct": {q: row("Paris", rng.random()) for q in qs}, "pp": {q: row("Paris", rng.random()) for q in qs}}
    switched = [{q for q, h in S.margin(A, "cot", ["direct", "pp"], t).items() if h} for t in S.TAU_GRID]
    assert all(later <= earlier for earlier, later in zip(switched, switched[1:]))
    assert switched[-1] < switched[0]


# ---- cross-fitting: "tau chosen by 5-fold cross-fitting over subjects ..., ties toward the lowest tau" ----------

def test_folds_deal_sorted_subject_names_round_robin():
    """Names are sorted as strings, as in the original scorer ('s10' before 's2')."""
    assert S.folds(["s2", "s10", "s1"]) == {"s1": 0, "s10": 1, "s2": 2}


def test_49_subjects_make_four_folds_of_ten_and_one_of_nine():
    sizes = sorted(list(S.folds([f"subject{i}" for i in range(49)]).values()).count(f) for f in range(5))
    assert sizes == [9, 10, 10, 10, 10]


def test_the_grids_are_ascending_so_the_first_best_value_is_the_lowest():
    assert S.TAU_GRID == [0, .001, .002, .005, .01, .02, .05, .1, .2, .5]
    from dynroute.tables.mmlu7 import THETA_GRID
    assert THETA_GRID == sorted(THETA_GRID) and (THETA_GRID[0], THETA_GRID[-1], len(THETA_GRID)) == (0, 1, 51)


def test_crossfit_of_a_parameter_free_rule_is_its_accuracy_with_the_lowest_parameter():
    hits = {f"s{i}-test{j}": (i + j) % 3 == 0 for i in range(10) for j in range(4)}
    acc, chosen = S.crossfit(lambda g: hits)
    assert acc == S.macro(hits) and chosen == [0] * 5


def test_each_held_out_subject_is_scored_with_the_parameter_chosen_without_it():
    rng = random.Random(1)
    subs = [f"s{i}" for i in range(12)]
    table = {g: {f"{s}-test{j}": rng.random() < .5 for s in subs for j in range(4)} for g in S.TAU_GRID}
    acc, chosen = S.crossfit(table.get)
    fold = S.folds(subs)
    for f in range(5):
        train = {s for s in subs if fold[s] != f}
        assert chosen[f] == max(S.TAU_GRID, key=lambda g: S.macro(table[g], train))
    assert acc == S.macro({q: table[chosen[fold[S.subject(q)]]][q] for q in table[0]})


# ---- rank-calibrated: "per-arm confidence percentiles instead of raw confidences" --------------------------------

def test_rank_switch_ties_at_equal_percentiles_go_to_cot():
    """Program's five confidences are distinct (percentiles .1 .3 .5 .7 .9); Direct's and CoT's are constant
    (percentile .5 everywhere). Program answers where it is above the median of its own confidences only; on
    the middle query all three tie at .5 and CoT answers. Raw ConfSwitch would never pick Program (.9 > .5)."""
    qs = [f"a-test{i}" for i in range(5)]
    A = {"pp": {q: row("Paris", .1 * (i + 1)) for i, q in enumerate(qs)},
         "direct": {q: row("Lyon", .9) for q in qs}, "cot": {q: row("Lyon", .9) for q in qs}}
    assert [S.rank_switch(A)[q] for q in qs] == [False, False, False, True, True]
    assert not any(S.conf_switch(A).values())


def test_rank_switch_with_constant_confidences_is_always_cot():
    qs = [f"a-test{i}" for i in range(6)]
    A = {a: {q: row("Paris" if a == "cot" else "Lyon", c) for q in qs} for a, c in (("direct", .9), ("cot", .2), ("pp", .7))}
    assert all(S.rank_switch(A).values())


def test_rank_switch_is_unchanged_by_any_increasing_rescaling_of_one_arms_confidences():
    """Percentiles depend only on each arm's ordering: squaring or shrinking Direct's confidences changes nothing."""
    rng = random.Random(2)
    qs = [f"s{i % 4}-test{i}" for i in range(80)]
    A = {a: {q: row(rng.choice(["Paris", "Lyon"]), rng.choice([.1, .3, .5, .7, .9, 1.0])) for q in qs}
         for a in ("direct", "cot", "pp")}
    ref = S.rank_switch(A)
    for f in (lambda c: c ** 2, lambda c: .01 * c):
        B = dict(A, direct={q: dict(r, ans_conf=f(r["ans_conf"])) for q, r in A["direct"].items()})
        assert S.rank_switch(B) == ref


# ---- confidence-weighted vote: "over the arms' answers, CoT on ties" --------------------------------------------

def test_conf_vote_with_no_answer_at_all_falls_back_to_cot():
    A = three_arms(direct=("", None), cot=("", None), pp=("", None))
    assert picked(S.conf_vote(A)) is False


def test_conf_vote_a_single_answer_wins_even_without_a_confidence():
    A = three_arms(direct=("Paris", None), cot=("", None), pp=("", None))
    assert picked(S.conf_vote(A)) is True


def test_conf_vote_answers_with_zero_total_confidence_tie_and_cot_answers():
    A = three_arms(direct=("Paris", 0.0), cot=("", None), pp=("Lyon", 0.0))
    assert picked(S.conf_vote(A)) is False


def test_conf_vote_splits_answers_that_differ_in_inner_whitespace():
    """Normalisation collapses but keeps inner spaces: 'New York' and 'NewYork' are different votes (although
    each is a correct answer by the run-time exact match), so the more confident wrong answer wins."""
    gt = "New York"
    A = {"direct": {"a-test0": row("New York", .4, gt=gt)}, "pp": {"a-test0": row("NewYork", .4, gt=gt)},
         "cot": {"a-test0": row("Boston", .5, gt=gt)}}
    assert S.ok(A["pp"]["a-test0"]) is False and S.exact_match("NewYork", gt)   # 'correct' flag absent here
    assert picked(S.conf_vote(A)) is False


def test_conf_vote_counts_a_winning_answer_as_right_if_any_of_its_voters_is():
    gt = "New York"
    A = {"direct": {"a-test0": row("NewYork", .9, gt=gt, correct=True)},     # run-time exact match: right
         "cot": {"a-test0": row("Boston", .5, gt=gt)}, "pp": {"a-test0": row("", None, gt=gt)}}
    assert picked(S.conf_vote(A)) is True


# ---- weighted votes (Vote15 / soft-Vote15 / soft-Vote10) ---------------------------------------------------------

def test_a_subject_without_weights_is_decided_by_its_first_members_answer():
    """Members of weight 0 still cast (zero) votes, and ties go to the earliest member (does not occur in the
    stored data: every member has a weight for every subject)."""
    members = [{"a-test0": row(a)} for a in ("Paris", "Lyon", "Lyon")]
    assert S.vote(members, {"a-test0": "Paris"}, lambda s, m: 0.0) == {"a-test0": True}


def test_soft_vote_without_confidences_and_a_zero_default_is_decided_by_the_first_member():
    members = [{"a-test0": row(a)} for a in ("Paris", "Lyon", "Lyon")]
    assert S.vote(members, {"a-test0": "Paris"}, lambda s, m: 1.0, soft=0.0) == {"a-test0": True}
    assert S.vote(members, {"a-test0": "Paris"}, lambda s, m: 1.0, soft=1.0) == {"a-test0": False}


def test_votes_are_scored_by_normalised_match_only():
    """Unlike the arms (selection.ok), a vote is right only if the winning normalised answer equals the
    normalised gold; the run-time whitespace-insensitive match is not consulted."""
    members = [{"a-test0": row("NewYork", gt="New York", correct=True)}]
    assert S.ok(members[0]["a-test0"])
    assert S.vote(members, {"a-test0": "New York"}, lambda s, m: 1.0) == {"a-test0": False}
    assert S.vote([{"a-test0": row("paris")}], {"a-test0": "Paris."}, lambda s, m: 1.0) == {"a-test0": True}


# ---- oracles and the Transferable Oracle -----------------------------------------------------------------------

def test_transferable_oracle_does_not_combine_different_arms_across_draws():
    d1 = [{"a-test0": row("Paris")}, {"a-test0": row("Lyon")}]
    d2 = [{"a-test0": row("Lyon")}, {"a-test0": row("Paris")}]
    assert S.transferable(d1, d2) == {"a-test0": False}


def test_independence_null_of_one_arm_is_that_arms_accuracy():
    """Shuffling within subjects keeps each subject's accuracy, and with one arm there is nothing to combine."""
    qs = [f"{s}-test{i}" for s in "abc" for i in range(7)]
    arm = {q: row("Paris" if (i * 5) % 3 else "Lyon") for i, q in enumerate(qs)}
    assert S.independence_null([arm]) == pytest.approx(S.macro(S.arm_hits(arm)), abs=1e-12)


def test_independence_null_of_arms_that_are_always_right_or_always_wrong():
    qs = [f"a-test{i}" for i in range(5)]
    assert S.independence_null([{q: row("Paris") for q in qs}] * 3) == 1.0
    assert S.independence_null([{q: row("Lyon") for q in qs}] * 3) == 0.0


# ---- properties on random arms ---------------------------------------------------------------------------------

def random_arms(seed, n_sub=5, n_q=8):
    """Three arms with answers from a small set (incl. empty and a variant spelling) and confidences from a
    coarse grid incl. None, so that ties and missing values are frequent."""
    rng = random.Random(seed)
    qs = [f"s{s}-test{i}" for s in range(n_sub) for i in range(n_q)]
    pick = lambda: row(rng.choice(["Paris", "paris.", "Lyon", "Rome", ""]), rng.choice([None, 0.0, .3, .5, .5, .8, 1.0]))
    return {a: {q: pick() for q in qs} for a in ("direct", "cot", "pp")}


SEEDS = range(25)


@pytest.mark.parametrize("seed", SEEDS)
def test_every_rule_over_three_arms_is_right_only_where_some_arm_is(seed):
    """Pointwise: a rule that only chooses among the arms cannot be right where all three are wrong."""
    A = random_arms(seed)
    oracle = S.oracle_query(A)
    rules = [S.conf_switch(A), S.conf_switch(A, ["direct", "cot"]), S.rank_switch(A), S.conf_vote(A)]
    rules += [S.margin(A, d, ch, t) for t in S.TAU_GRID for d, ch in (("cot", ["direct", "pp"]), ("direct", ["cot", "pp"]), ("direct", ["pp"]))]
    for hits in rules:
        assert all(oracle[q] for q, h in hits.items() if h)


@pytest.mark.parametrize("seed", SEEDS)
def test_margin_with_a_tau_above_every_possible_gap_is_its_default_arm(seed):
    A = random_arms(seed)
    assert S.margin(A, "cot", ["direct", "pp"], 1.01) == S.arm_hits(A["cot"])
    assert S.margin(A, "direct", ["pp"], 1.01) == S.arm_hits(A["direct"])


@pytest.mark.parametrize("seed", SEEDS)
def test_cot_default_margin_at_tau_zero_differs_from_confswitch_only_where_cot_ties_the_best_challenger(seed):
    """Both pick the most confident arm; on a tie with CoT, ConfSwitch keeps CoT and Margin (>=) switches."""
    A = random_arms(seed)
    m, c = S.margin(A, "cot", ["direct", "pp"], 0), S.conf_switch(A)
    for q in m:
        if m[q] != c[q]:
            assert S.conf(A["cot"][q]) == max(S.conf(A["direct"][q]), S.conf(A["pp"][q]))


@pytest.mark.parametrize("seed", SEEDS)
def test_two_arm_confswitch_equals_a_zero_margin_with_the_tie_winner_as_challenger(seed):
    """{Direct, Program}: ConfSwitch gives ties to Direct; Margin with Program default and Direct challenging at
    tau = 0 does the same."""
    A = random_arms(seed)
    assert S.conf_switch(A, ["direct", "pp"]) == S.margin(A, "pp", ["direct"], 0)


@pytest.mark.parametrize("seed", SEEDS)
def test_oracle_order_best_arm_then_best_arm_per_subject_then_any_arm_per_query(seed):
    A = random_arms(seed)
    best_arm = max(S.macro(S.arm_hits(a)) for a in A.values())
    assert best_arm <= S.oracle_subject(A) + 1e-12
    assert S.oracle_subject(A) <= S.macro(S.oracle_query(A)) + 1e-12


@pytest.mark.parametrize("seed", SEEDS)
def test_transferable_oracle_is_within_the_hindsight_oracle_so_luck_is_never_negative(seed):
    A, B = random_arms(seed), random_arms(seed + 1000)
    names = ["direct", "cot", "pp"]
    transf = S.transferable([A[a] for a in names], [B[a] for a in names])
    hinds = S.oracle_query(A)
    assert all(hinds[q] for q, h in transf.items() if h)
    assert S.macro(hinds) - S.macro(transf) >= 0
