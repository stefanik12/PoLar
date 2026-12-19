"""Program search (dynroute/search.py; paper §3.2 "Search", Appendix B).

Rewards are synthetic functions of the program, so the tests run without a model. Scenarios follow common
MCTS test practice: the evaluation budget is respected, every program obeys the action-space constraints,
a seed fixes the search, UCT picks the child the formula says, backpropagation adds one visit to every node on
the path. The original implementation (generate_mcts.MCTS) is the regression reference."""
import math
import random
import zlib

import pytest

from dynroute.search import MCTS, Node, task_seed

D = 28


def synthetic(seed=0):
    """Smooth in the program length plus a per-program pseudo-random term; meta mimics the real searches."""
    def reward(path):
        h = zlib.crc32((str(seed) + str(path)).encode()) / 2 ** 32
        return .5 * h + .5 * (1 - abs(len(path) - 30) / 30), {"answer": ""}
    return reward


def search(rollouts=120, seed=0, **kw):
    m = MCTS(D, synthetic(seed), rollouts, seed=seed, **kw)
    return m, m.run()


# ---- budget, ordering, determinism -------------------------------------------------------------------------------

def test_evaluates_exactly_the_budgeted_number_of_distinct_programs():
    m, ranked = search(rollouts=150)
    paths = [tuple(r["path"]) for r in m.evaluated]
    assert len(paths) == 150 == len(set(paths)) == len(ranked)


def test_the_standard_pass_is_evaluated_first():
    m, _ = search()
    assert m.evaluated[0]["path"] == list(range(D))


def test_results_are_ranked_by_reward():
    _, ranked = search()
    rewards = [r["reward"] for r in ranked]
    assert rewards == sorted(rewards, reverse=True)


def test_same_seed_same_search_different_seed_different_search():
    a = [r["path"] for r in search(seed=3)[0].evaluated]
    b = [r["path"] for r in search(seed=3)[0].evaluated]
    c = [r["path"] for r in search(seed=4)[0].evaluated]
    assert a == b and a != c


def test_each_record_carries_the_program_statistics_and_meta():
    m, _ = search(rollouts=20)
    r = m.evaluated[5]
    assert r["len"] == len(r["path"]) and r["n_distinct"] == len(set(r["path"]))
    assert r["n_repeat"] == r["len"] - r["n_distinct"] and r["answer"] == ""


# ---- the action space ----------------------------------------------------------------------------------------------

def blocks(path):
    """Decompose a program into (start, k, passes) runs of the original layer order, as the actions build it."""
    out, i = [], 0
    while i < len(path):
        for k in range(4, 0, -1):
            blk = path[i:i + k]
            if blk == list(range(path[i], path[i] + k)):
                r = 1
                while path[i + r * k:i + (r + 1) * k] == blk:
                    r += 1
                if r > 1:
                    out.append((path[i], k, r))
                    i += r * k
                    break
        else:
            out.append((path[i], 1, 1))
            i += 1
    return out


def test_every_program_respects_the_action_space():
    """Layers appear in non-decreasing order of blocks; cycles of <= 4 layers with <= 2 extra passes;
    at least D/2 distinct layers; executed length <= 1.5 D (paper Appendix B)."""
    m, _ = search(rollouts=300, seed=1)
    for r in m.evaluated:
        p = r["path"]
        assert len(set(p)) >= D // 2
        assert len(p) <= round(1.5 * D)
        assert sorted(set(p)) == sorted(set(p), key=p.index)          # first occurrences in layer order
        for start, k, passes in blocks(p):
            assert k <= 4 and passes <= 3


def test_legal_actions_at_the_root():
    m = MCTS(D, synthetic(), 1)
    acts = m.actions(0, 0, 0)
    assert acts[0] == ("keep", 1, 0)
    assert {a for a in acts if a[0] == "skip"} == {("skip", k, 0) for k in range(1, 5)}
    assert {a for a in acts if a[0] == "rep"} == {("rep", k, r) for k in range(1, 5) for r in (1, 2)}


def test_skips_are_illegal_when_too_few_layers_would_remain():
    m = MCTS(D, synthetic(), 1)
    # at the last layer with only D/2 - 1 layers kept, skipping it would leave too few distinct layers
    assert not [a for a in m.actions(D - 1, D // 2 - 1, D // 2 - 1) if a[0] == "skip"]


def test_repeats_are_illegal_beyond_the_length_cap():
    m = MCTS(D, synthetic(), 1)
    cap = round(1.5 * D)
    assert not [a for a in m.actions(D - 4, cap - 4, D - 4) if a[0] == "rep"]


def test_degenerate_rollouts_cost_no_evaluation():
    """A rollout that would keep fewer than D/2 layers gets reward 0 without calling the model."""
    calls = []

    def reward(path):
        calls.append(path)
        return 0.0, {}
    m = MCTS(D, reward, 60, p_skip=.9, seed=0)
    m.run()
    assert all(len(set(p)) >= D // 2 for p in calls)


# ---- UCT selection and backpropagation ------------------------------------------------------------------------------

def test_uct_selects_the_child_with_the_highest_upper_confidence_bound():
    m = MCTS(D, synthetic(), 1, explore_eps=0, c_uct=1.4)
    root = Node(0, (), 0, None, [])
    a, b, c = (m.child(root, act) for act in [("keep", 1, 0), ("skip", 1, 0), ("rep", 1, 1)])
    root.N = 10
    a.N, a.W = 5, 4.0          # mean .8
    b.N, b.W = 4, 2.0          # mean .5
    c.N, c.W = 1, .4           # mean .4, but tried once: the largest exploration bonus
    ucb = {n: n.W / n.N + 1.4 * math.sqrt(math.log(root.N + 1) / n.N) for n in (a, b, c)}
    assert m.select(root) is max(ucb, key=ucb.get)


def test_an_unvisited_child_is_always_tried_first():
    m = MCTS(D, synthetic(), 1, explore_eps=0)
    root = Node(0, (), 0, None, [])
    a, b = m.child(root, ("keep", 1, 0)), m.child(root, ("skip", 1, 0))
    root.N, a.N, a.W = 5, 5, 5.0
    assert m.select(root) is b


def test_backpropagation_adds_every_rollout_reward_along_its_path():
    """After the search, the root has received every rollout's reward once, and no node has more visits
    recorded below it than it has itself (each rollout adds one visit to every node on its path)."""
    m = MCTS(D, synthetic(), 80, seed=0)
    got, evaluate = [], m.evaluate
    m.evaluate = lambda path: got.append(evaluate(path)) or got[-1]
    m.run()
    rollout_rewards = got[1:]                            # the first call is the standard-pass seed, not backpropagated
    assert m.root.W == pytest.approx(sum(rollout_rewards))
    assert m.root.N >= len(rollout_rewards)

    def check(node):
        assert node.N >= sum(ch.N for ch in node.children.values())
        for ch in node.children.values():
            check(ch)
    check(m.root)


# ---- which program the search selects ("Program" = its top-1) ------------------------------------------------------

def test_on_equal_reward_the_standard_pass_ranks_first():
    """The standard pass is evaluated first and the ranking is a stable sort: a program must be strictly better
    to replace it (so 'search prefers the standard pass' counts ties toward the standard pass)."""
    m = MCTS(D, lambda path: (.5, {}), 60, seed=0)
    ranked = m.run()
    assert ranked[0]["path"] == list(range(D))
    assert [r["path"] for r in ranked] == [r["path"] for r in m.evaluated]   # all tied: evaluation order


def test_a_program_better_by_any_margin_replaces_the_standard_pass():
    ident = list(range(D))
    m = MCTS(D, lambda path: (.5 + 1e-12 * (path != ident), {}), 60, seed=0)
    ranked = m.run()
    assert ranked[0]["path"] != ident and ranked[-1]["path"] == ident


def test_programs_with_fewer_than_half_the_layers_never_reach_the_ranking():
    """Their rollouts are backed up with reward 0 but not evaluated, even if the reward function would love them."""
    m = MCTS(D, lambda path: (1.0 - len(set(path)) / D, {}), 120, p_skip=.9, seed=0)
    assert all(len(set(r["path"])) >= D // 2 for r in m.run())


# ---- regression against the original implementation ------------------------------------------------------------

@pytest.mark.parametrize("depth, seed", [(24, 0), (28, 1), (32, 2), (36, 3)])
def test_identical_to_the_original_generate_mcts(depth, seed):
    """Same programs in the same order as the search that produced every fitted program in the paper."""
    original = pytest.importorskip("generate_mcts")
    reward = synthetic(seed)
    o = original.MCTS(depth, reward, 300, p_skip=.12, p_loop=.15, min_layers=max(1, depth // 2), max_k=4, max_r=2,
                      explore_eps=.2, rng=random.Random(seed))
    o.run(seed_paths=[list(range(depth))])
    n = MCTS(depth, reward, 300, seed=random.Random(seed))
    n.run()
    assert [r["path"] for r in o.evaluated] == [r["path"] for r in n.evaluated]


def test_task_seed_is_deterministic_per_subject():
    """Searches after the audit seed with 13 + crc32(subject) % 100000 (search.task_seed)."""
    a, b = task_seed("anatomy").random(), task_seed("anatomy").random()
    assert a == b != task_seed("astronomy").random()
    assert task_seed("anatomy", 14).random() != a        # bagging members use 13 + m
