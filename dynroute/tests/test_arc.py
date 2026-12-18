"""Textual ARC-AGI-1 (dynroute/arc.py): bed construction, forced-choice letter scoring, CoT letter extraction,
the program pool, per-task fitting and the Vote15 recipe of Table 2.

Reference code that produced the paper's numbers: prep_arc.py / prep_arc_fitdemos.py (bed), arc_mc.py
(scoring, CoT extraction), generate_mcts.py, analyze_arc_mcts.py, make_arc_pool.py, verify_arc_programs.py
(pool), analyze_fitdemos.py and the Aug-20 arc_ensemble.py (fitting, vote; verbatim copy in
dynroute/checks/check_arc_vote.py)."""
import json
import random
import re

import pytest

from dynroute import arc, bank
from dynroute.programs import identity

OPT = re.compile(r"^([A-H])\. (\[\[.*\]\])$", re.M)


def options(q):
    return dict(OPT.findall(q))


def task(gold, test_in, demos):
    """A synthetic ARC task in the public JSON layout."""
    return {"train": [{"input": a, "output": b} for a, b in demos], "test": [{"input": test_in, "output": gold}]}


GOLD = [[1, 2, 0], [0, 2, 1], [3, 0, 0]]
TASK = task(GOLD, [[0, 1, 2], [2, 1, 0], [0, 0, 3]],
            [([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[2, 0, 0], [0, 2, 0], [0, 0, 2]]),
             ([[3, 3, 0], [0, 0, 0], [1, 1, 1]], [[1, 1, 1], [0, 3, 0], [2, 0, 2]]),
             ([[0, 0, 0], [1, 1, 1], [2, 2, 2]], [[2, 2, 2], [1, 1, 1], [0, 0, 0]])])
TASKS = [("aaaa0001", TASK), ("aaaa0002", task([[5, 6], [6, 5]], [[6, 5], [5, 6]], [([[1, 2], [2, 1]], [[2, 1], [1, 2]]),
                                                                                    ([[3, 4], [4, 3]], [[4, 3], [3, 4]])]))]


# ---- distractors ---------------------------------------------------------------------------------------------

def test_distractors_are_three_distinct_grids_none_equal_to_the_gold():
    dis = arc.distractors(GOLD, TASK["test"][0]["input"], [d["output"] for d in TASK["train"]], random.Random(0))
    grids = [json.dumps(g) for g, _ in dis]
    assert len(dis) == 3 and len(set(grids)) == 3 and json.dumps(GOLD) not in grids


FAMILY = {"flip_h": 0, "flip_v": 0, "rot180": 0, "transpose": 0, "rot90": 0, "swap_colors": 1, "recolor": 1,
          "corrupt": 2, "corrupt2": 2, "copy_input": 3, "demo_output": 3}


@pytest.mark.parametrize("seed", range(5))
def test_distractors_take_one_per_family_before_any_family_gives_a_second(seed):
    """Round-robin over the generator families keeps the options from being eliminable by one trick."""
    dis = arc.distractors(GOLD, TASK["test"][0]["input"], [], random.Random(seed))
    assert len({FAMILY[k] for _, k in dis}) == 3


def test_tight_recolour_only_uses_colours_of_the_task_palette():
    """--tight_distractors: a recoloured option must not be eliminable by an alien colour."""
    for s in range(20):
        g = arc._recolor(GOLD, random.Random(s), palette=[0, 1, 2, 3, 7])
        assert {v for row in g for v in row} <= {0, 1, 2, 3, 7}


def test_corruption_changes_at_most_cap_cells_to_colours_already_present():
    big = [[(r * 7 + c) % 3 for c in range(10)] for r in range(10)]
    out = arc._corrupt(big, random.Random(1), frac=.12, cap=4)
    diff = [(r, c) for r in range(10) for c in range(10) if out[r][c] != big[r][c]]
    assert 1 <= len(diff) <= 4 and {v for row in out for v in row} <= {0, 1, 2}


def test_single_colour_grid_cannot_be_swapped_or_corrupted():
    assert arc._swap_colors([[4, 4], [4, 4]]) is None and arc._corrupt([[4, 4]], random.Random(0)) is None


# ---- the bed --------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def items():
    return arc.bed("evaluation", TASKS)


def test_every_ordering_shows_the_gold_exactly_once_under_its_answer_letter(items):
    for it, (_, t) in zip(items, TASKS):
        gold = str(t["test"][0]["output"])
        for v in it["variants"] + it["verify_variants"]:
            opts = options(v["question"])
            assert list(opts) == ["A", "B", "C", "D"]
            assert opts[v["answer"]] == gold and list(opts.values()).count(gold) == 1


def test_the_three_selection_orderings_put_the_gold_in_three_different_slots(items):
    """k=3 consistency: a constant-letter program must score exactly 0 (§4.2)."""
    for it in items:
        assert len({v["answer"] for v in it["variants"]}) == 3


def test_held_out_orderings_are_disjoint_from_the_selection_orderings(items):
    """verify_variants are the 'held-out orderings' of the lucky-guess control (Appendix C)."""
    for it in items:
        sel = {tuple(options(v["question"]).values()) for v in it["variants"]}
        held = [tuple(options(v["question"]).values()) for v in it["verify_variants"]]
        assert len(held) == 3 and not sel & set(held) and len(set(held)) == 3


def test_item_fields_and_ids_follow_the_data_files(items):
    it = items[0]
    assert it["id"] == "arc1e-aaaa0001" and it["task_id"] == "aaaa0001" and it["n_demos"] == 3
    assert it["question"] == it["variants"][0]["question"] and it["answer"] == it["variants"][0]["answer"]
    assert arc.bed("training", TASKS)[0]["id"] == "arc1t-aaaa0001"


def test_bed_is_deterministic_for_a_seed_and_changes_with_the_seed(items):
    assert arc.bed("evaluation", TASKS) == items
    assert arc.bed("evaluation", TASKS, seed=18) != items


@pytest.mark.parametrize("side, kept", [(14, True), (15, False)])
def test_tasks_with_any_grid_over_200_cells_are_dropped(side, kept):
    """--max_cells 200: 14x14 = 196 cells is kept, 15x15 = 225 is dropped (262/400 and 177/400 tasks survive)."""
    g = [[(r + c) % 4 for c in range(side)] for r in range(side)]
    t = task(GOLD, [[0]], [(g, GOLD), (GOLD, GOLD)])
    assert bool(arc.bed("evaluation", [("x", t)])) == kept


def test_task_without_three_distinct_distractors_is_dropped():
    """A 1x1 single-colour gold only admits a recolouring: the task cannot become a 4-way question."""
    assert arc.bed("evaluation", [("x", task([[1]], [[1]], [([[1]], [[1]]), ([[1]], [[1]])]))]) == []


def test_question_renders_grids_as_python_lists_with_lettered_options():
    q = arc.question([([[1]], [[2]])], [[3]], [[[4]], [[5]]])
    assert "Example Input 1: [[1]]\nExample Output 1: [[2]]" in q and "New Input: [[3]]" in q
    assert "A. [[4]]\nB. [[5]]" in q and q.endswith("Answer with the letter (A, or B) of the correct output matrix.")


def test_banked_beds_satisfy_the_invariants():
    """The stored 3-demonstration beds (data/arc1-{train,eval}-mc.jsonl): 262 + 177 tasks, 1317 orderings."""
    beds = bank.rows("arc_bed_train") + bank.rows("arc_bed_eval")
    if not beds:
        pytest.skip("bank not available")
    assert len(beds) == 439 and sum(len(b["variants"]) for b in beds) == 1317
    for b in beds:
        gold = options(b["variants"][0]["question"])[b["variants"][0]["answer"]]
        for v in b["variants"] + b["verify_variants"]:
            assert list(options(v["question"]).values()).count(gold) == 1 and options(v["question"])[v["answer"]] == gold
        assert not {tuple(options(v["question"]).values()) for v in b["variants"]} & \
            {tuple(options(v["question"]).values()) for v in b["verify_variants"]}


# ---- fit items (leave one demonstration out) -----------------------------------------------------------------

def test_fit_items_pose_each_demonstration_in_turn_with_the_others_as_context():
    fit = arc.fit_items(TASKS, {"aaaa0001"})
    assert [f["id"] for f in fit] == [f"arc1e-aaaa0001-fit{i}" for i in range(3)]
    for i, f in enumerate(fit):
        q = f["variants"][0]["question"]
        assert f"New Input: {TASK['train'][i]['input']}" in q and q.count("Example Input") == 2 and f["n_ctx_demos"] == 2
        assert options(q)[f["variants"][0]["answer"]] == str(TASK["train"][i]["output"])


def test_fit_items_have_eight_orderings_with_the_gold_twice_in_every_slot():
    for f in arc.fit_items(TASKS, {"aaaa0001", "aaaa0002"}):
        assert sorted(v["answer"] for v in f["variants"]) == list("AABBCCDD")


def test_fit_items_cap_at_four_demonstrations_and_need_at_least_two():
    demos = [([[i, 0], [0, i]], [[0, i], [i, 1]]) for i in range(1, 7)]
    assert len(arc.fit_items([("six", task([[1]], [[1]], demos))], {"six"})) == 4
    assert arc.fit_items([("one", task(GOLD, [[0]], demos[:1]))], {"one"}) == []


# ---- letter scoring on a tiny model (DeepSeek tokenizer and chat template) ------------------------------------

@pytest.fixture(scope="module")
def tiny_r1():
    from .conftest import _load
    return _load("qwen2")


def test_option_letters_are_single_distinct_tokens(tiny_r1):
    """The readout takes ONE position: each letter must be one token on its own (A-D = ids 32-35 for this
    tokenizer, as arc_mc.letter_token_ids found), and the ids must differ."""
    _, tok = tiny_r1
    ids = arc.letter_ids(tok)
    assert ids == [32, 33, 34, 35]
    assert all(tok.encode(L, add_special_tokens=False) == [i] for L, i in zip("ABCD", ids))


def test_r1_prompt_ends_with_the_answer_scaffold_and_contains_the_question_once(tiny_r1):
    """Chat template with the generation prompt, then '</think>' closed and 'The final answer is \\boxed{'."""
    from dynroute.prompts import render
    _, tok = tiny_r1
    q = arc.bed("evaluation", TASKS)[0]["question"]
    p = render(tok, q, "r1")
    assert p.endswith("<think>\n</think>\n\nThe final answer is \\boxed{") and p.count("<think>") == 1
    assert p.count(q) == 1 and q + "\n\nGive the final answer directly." in p


def test_forced_choice_reads_the_last_prompt_position_and_returns_a_distribution(tiny_r1):
    """Probabilities = softmax over the four letter logits at the position after the scaffold (no re-tokenised
    prompt + letter); they sum to 1 and the chosen letter is their arg-max."""
    import torch
    from dynroute.prompts import render
    model, tok = tiny_r1
    q = arc.bed("evaluation", TASKS)[0]["question"]
    L, probs = arc.forced_choice(model, tok, q, identity(6))
    with torch.no_grad():
        row = model(input_ids=tok(render(tok, q, "r1"), return_tensors="pt").input_ids, use_cache=False).logits[0, -1]
    ref = torch.softmax(row[arc.letter_ids(tok)].double(), 0).tolist()
    assert sum(probs) == pytest.approx(1, abs=1e-9) and probs == pytest.approx(ref, abs=1e-6)
    assert L == "ABCD"[probs.index(max(probs))]


def test_forced_choice_depends_on_the_program(tiny_r1):
    model, tok = tiny_r1
    q = arc.bed("evaluation", TASKS)[0]["question"]
    assert arc.forced_choice(model, tok, q, identity(6))[1] != arc.forced_choice(model, tok, q, [0, 1, 2, 1, 2, 3, 4, 5])[1]


def _variants_against(model, tok, q, wrong_at):
    """Three orderings of the same question whose 'gold' is the model's own pick except at `wrong_at`."""
    L, _ = arc.forced_choice(model, tok, q, identity(6))
    other = "ABCD"[("ABCD".index(L) + 1) % 4]
    return [{"question": q, "answer": other if i == wrong_at else L} for i in range(3)]


def test_score_stops_at_the_first_miss_only_without_full_evidence(tiny_r1):
    """As it ran: plain passes short-circuit (picks and golds end at the first miss, 'A|C'), evidence passes
    (--full_evidence) score every ordering and keep P(gold) per ordering."""
    model, tok = tiny_r1
    q = arc.bed("evaluation", TASKS)[0]["question"]
    v = _variants_against(model, tok, q, wrong_at=0)
    short, full = arc.score(model, tok, v, identity(6)), arc.score(model, tok, v, identity(6), full=True)
    assert len(short["picks"]) == 1 and short["answer"] == short["picks"][0] + "|" + v[0]["answer"]
    assert full["answer"] == "".join(full["picks"]) + "|" + "".join(x["answer"] for x in v)
    assert len(full["picks"]) == 3 and len(full["p_gold_all"]) == 3 and not short["correct"] and not full["correct"]


def test_score_is_correct_only_if_every_ordering_is_right(tiny_r1):
    model, tok = tiny_r1
    q = arc.bed("evaluation", TASKS)[0]["question"]
    assert arc.score(model, tok, _variants_against(model, tok, q, wrong_at=9), identity(6))["correct"]
    assert not arc.score(model, tok, _variants_against(model, tok, q, wrong_at=2), identity(6))["correct"]


def test_cot_arm_budget_forces_an_answer_when_the_chain_never_commits(tiny_r1):
    """A random tiny model never writes \\boxed{}: every ordering ends in the forced choice (n_forced = 3)."""
    model, tok = tiny_r1
    v = arc.bed("evaluation", TASKS)[0]["variants"]
    out = arc.score_cot(model, tok, v, identity(6), budget=3)
    assert out["n_forced"] == 3 and all(p in "ABCD" for p in out["picks"])


# ---- CoT letter extraction ------------------------------------------------------------------------------------

Q = "Which...\nA. [[1, 2], [3, 4]]\nB. [[4, 3], [2, 1]]\nC. [[0]]\nD. [[9, 9]]\n\nAnswer with the letter"


@pytest.mark.parametrize("resp, letter", [
    ("so \\boxed{B}", "B"),
    ("\\boxed{(c)}", "C"),
    ("first \\boxed{A} then \\boxed{D}", "D"),                       # the LAST box counts
    ("\\boxed{[[4,3],[2,1]]}", "B"),                                  # a grid answer is matched to its option
    ("\\boxed{A} ... \\boxed{[[7, 7]]}", "A"),                        # an unmatched grid falls back to earlier boxes
    ("\\boxed{\\text{B}}", ""),                                       # as it ran: \text{} is not unwrapped
    ("\\boxed{\\frac{1}{2}}", ""),                                    # nested braces are balanced, no letter
    ("... so the answer is C.", "C"),                                 # trailing standalone letter
    ("no answer here", ""),
])
def test_cot_letter_matches_the_original_extractor(resp, letter):
    """Same result as arc_mc.extract_letter_cot (the CoT arm that ran)."""
    assert arc._cot_letter(resp, Q) == letter
    arc_mc = pytest.importorskip("arc_mc")
    assert arc_mc.extract_letter_cot(resp, Q) == letter


# ---- the program pool -------------------------------------------------------------------------------------------

def test_motif_programs_are_56_distinct_non_standard_programs_on_28_layers():
    progs = arc.motif_programs()
    assert len(progs) == 56 and len({tuple(p) for p in progs}) == 56
    assert all(p != list(range(28)) and set(p) <= set(range(28)) for p in progs)
    assert arc.motif_programs()[0] == [0, 0] + list(range(1, 28))           # M000 = layer 0 twice


@pytest.mark.parametrize("rid, path", [
    ("M027", list(range(19)) + [15, 16, 17, 18] + list(range(19, 28))),  # cycle over 15-18 (Appendix C, .446)
    ("M030", list(range(19)) + [16, 17, 18] + list(range(19, 28))),      # cycle over 16-18 (most chosen)
    ("M047", [0, 1, 2, 1, 2] + list(range(3, 18)) + [16, 17] + list(range(18, 28))),
])
def test_named_motif_programs_are_the_cycles_the_paper_describes(rid, path):
    assert arc.motif_programs()[int(rid[1:])] == path


def test_kind_names_cycles_skips_and_both():
    D = 28
    assert [arc.kind(p) for p in (list(range(D)), [0, 0] + list(range(1, D)), list(range(1, D)),
                                  [0, 0] + list(range(2, D)))] == ["full", "loop", "skip", "mix"]


def test_discovered_counts_valid_programs_over_tasks_and_excludes_the_standard_pass():
    """routes_arc.json: most frequent search-valid programs; ties keep first-seen order; identity never listed."""
    full, a, b, c = list(range(28)), [0, 0] + list(range(1, 28)), [1, 1] + list(range(2, 28)) + [0], list(range(1, 28))
    found = arc.discovered([[(full, True), (b, True), (a, False)], [(c, True), (a, True)], [(a, True), (full, True)]], n=2)
    assert [r["id"] for r in found] == ["full", "A000", "A001"]
    assert found[1]["path"] == a and found[1]["n_problems"] == 2 and found[2]["path"] == b
    assert all(r["path"] != full for r in found[1:])


def test_pool_drops_discovered_duplicates_of_motif_programs_and_renumbers():
    motif0, new = arc.motif_programs()[0], [0] + list(range(2, 28))
    p = arc.pool([{"id": "full", "path": list(range(28))}, {"id": "A000", "type": "loop", "path": motif0},
                  {"id": "A001", "type": "skip", "path": new}])
    assert len(p) == 58 and p[-1] == {"id": "A000", "type": "skip", "path": new}
    assert len({tuple(r["path"]) for r in p}) == len(p) and sum(r["path"] == list(range(28)) for r in p) == 1


def test_banked_pool_is_rebuilt_from_the_banked_search_programs():
    """95 programs = 56 motif-designed + 39 searched (Appendix C says 57 + 39: its 57 counts the standard pass)."""
    s = bank.searches("arc_mcts_arc_mc")
    if not s:
        pytest.skip("bank not available")
    found = arc.discovered([[(p, c) for p, _, c in v["evaluated"]] for v in s.values()])
    assert found == bank.searches("arc_routes_arc")
    pool = arc.pool(found)
    assert [(r["id"], r["path"]) for r in pool] == [(r["id"], r["path"]) for r in bank.searches("arc_pool_arc_oneshot")]
    assert (sum(r["id"][0] == "M" for r in pool), sum(r["id"][0] == "A" for r in pool)) == (56, 39)


def test_verify_sample_takes_three_valid_and_two_invalid_programs_per_task_without_identity():
    """verify_arc_programs.py --n_null 2: a SAMPLE of the search-valid programs is re-scored (333 of 657)."""
    full = list(range(28))
    progs = [[i, i] + [l for l in full if l != i] for i in range(10)]
    S = [(f"t{k}", [(full, True)] + [(p, j % 2 == 0) for j, p in enumerate(progs)]) for k in range(5)]
    todo = arc.verify_sample(S)
    for k in range(5):
        mine = [(g, p) for pid, g, p in todo if pid == f"t{k}"]
        assert sum(g == "discovered" for g, _ in mine) == 3 and sum(g == "null" for g, _ in mine) == 2
        assert all(p != full for _, p in mine)
    assert todo == arc.verify_sample(S)


def test_search_task_replays_the_banked_training_search(monkeypatch):
    """search_task (generate_mcts.py --task arc_mc settings) proposes exactly the programs the original search
    evaluated on training task 0, given the same correctness answers."""
    s = bank.searches("arc_mcts_arc_mc")
    if not s:
        pytest.skip("bank not available")
    item = bank.rows("arc_bed_train")[0]
    ran = s[item["id"]]["evaluated"]
    ok = {tuple(p): c for p, _, c in ran}
    monkeypatch.setattr(arc, "score", lambda model, tok, variants, path: {"correct": ok[tuple(path)]})
    ev = arc.search_task(None, None, item, 0)
    assert [e["path"] for e in ev] == [p for p, _, _ in ran]
    assert ev[0]["reward"] == pytest.approx((1.0 if ran[0][2] else 0.0) - .2)          # standard pass first


# ---- fitting (Program) ------------------------------------------------------------------------------------------

def test_evidence_collects_p_gold_per_task_route_item_and_ordering():
    ev = arc.evidence([{"id": "arc1e-t1-fit0", "route_id": "M001", "p_gold_all": [.1, .2]},
                       {"id": "arc1e-t1-fit1", "route_id": "M001", "p_gold_all": [.3]}])
    assert ev == {("t1", "M001"): {("arc1e-t1-fit0", 0): .1, ("arc1e-t1-fit0", 1): .2, ("arc1e-t1-fit1", 0): .3}}


def cells(**means):
    """route -> 2 fit items x 2 orderings with the given value everywhere."""
    return {r: {(f"i{i}", o): v for i in range(2) for o in range(2)} for r, v in means.items()}


def test_select_takes_the_route_with_the_highest_mean_gold_probability():
    assert arc.select(cells(full=.9, A000=.3, M001=.6), ["M001", "A000"]) == "M001"


def test_select_breaks_ties_by_the_first_route_in_sorted_order():
    """analyze_fitdemos.select: routes iterated in sorted order with a strict '>'."""
    assert arc.select(cells(M002=.5, A001=.5, M001=.5), ["M002", "M001", "A001"]) == "A001"


def test_select_can_restrict_to_the_first_items_and_orderings():
    c = cells(A=.5, B=.4)
    c["B"][("i0", 0)] = .7                           # B wins only if just the first ordering of the first item counts
    assert arc.select(c, ["A", "B"]) == "A" and arc.select(c, ["A", "B"], n_items=1, n_ord=1) == "B"


# ---- Vote15 (the .540 recipe) ------------------------------------------------------------------------------------

def vote_cells(winner, n_items=3):
    return {r: {(f"i{i}", o): (.9 if r == winner else .2) for i in range(n_items) for o in range(8)}
            for r in ("A000", "M001", "full")}


def test_vote15_follows_a_dominant_program():
    """When one program wins every half, all 15 members pick it: the vote is that program's answer."""
    c = vote_cells("M001")
    assert arc.vote15("t", c, {"A000": "BBB|ABC", "M001": "ABC|ABC"})
    assert not arc.vote15("t", c, {"A000": "ABC|ABC", "M001": "ABD|ABC"})


def test_vote15_checks_only_the_orderings_the_first_programs_record_reached():
    """As it ran (Aug-20 arc_ensemble.py): golds are read from A000's short-circuited record. A000 missed the
    first ordering, so only ordering 0 is checked and M001's later mistakes go unnoticed."""
    c = vote_cells("M001")
    assert arc.vote15("t", c, {"A000": "B|A", "M001": "ADD|ABC"})
    assert not arc.vote15("t", c, {"A000": "ABC|ABC", "M001": "ADD|ABC"})


def test_vote15_members_without_a_pick_for_an_ordering_do_not_vote_on_it():
    """A member whose record has no pick for an ordering is absent from its tally; an ordering nobody voted
    on is a miss."""
    c = vote_cells("M001")
    assert arc.vote15("t", c, {"A000": "A|A", "M001": "A|A"})
    assert not arc.vote15("t", c, {"A000": "ABC|ABC", "M001": "A|A"})        # nobody votes on orderings 1, 2


def test_vote15_matches_the_original_script_on_the_banked_60_task_data():
    """Per-task identical to the verbatim arc_ensemble.py, on complete and on truncated test records."""
    from dynroute.checks.check_arc_vote import original, truncate
    fit, rows = bank.rows("arc_fit60"), bank.rows("arc_test60")
    if not rows:
        pytest.skip("bank not available")
    ev = arc.evidence(fit)
    for ans in (lambda a: a, truncate):
        test = {(r["id"].split("-")[1], r["route_id"]): (*ans(r["answer"]).split("|"), r["correct"]) for r in rows}
        tasks, _, _, VOTE = original(ev, test)
        for t in tasks[:20]:
            mine = arc.vote15(t, {r: c for (tt, r), c in ev.items() if tt == t},
                              {r: f"{test[(t, r)][0]}|{test[(t, r)][1]}" for (tt, r) in test if tt == t})
            assert int(mine) == VOTE[t]


def test_vote15_is_deterministic_per_task():
    c = {r: {(f"i{i}", o): random.Random(f"{r}{i}{o}").random() for i in range(3) for o in range(8)}
         for r in ("A000", "M001", "M002", "full")}
    ans = {"A000": "ABC|ABC", "M001": "ABD|ABC", "M002": "BBC|ABC"}
    assert len({arc.vote15("t1", c, ans) for _ in range(3)}) == 1


# ---- guessing baseline ---------------------------------------------------------------------------------------------

def test_lex_guess_picks_the_lexicographically_smallest_option_string():
    q = lambda gold_letter, opts: {"question": "\n".join(f"{L}. {o}" for L, o in zip("ABCD", opts)), "answer": gold_letter}
    smallest_is_gold = {"variants": [q("B", ["[[2]]", "[[0]]", "[[3]]", "[[1]]"]), q("D", ["[[2]]", "[[3]]", "[[1]]", "[[0]]"])]}
    assert arc.lex_guess(smallest_is_gold)
    assert not arc.lex_guess({"variants": [q("A", ["[[2]]", "[[0]]", "[[3]]", "[[1]]"])]})


def test_lex_guess_scores_22_percent_on_the_evaluation_split():
    """The 'strongest content-based guessing rule 22%' of §4.2 (Table 2 prints .200)."""
    ev = bank.rows("arc_bed_eval")
    if not ev:
        pytest.skip("bank not available")
    assert sum(map(arc.lex_guess, ev)) == 39 and len(ev) == 177
