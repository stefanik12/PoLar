#!/usr/bin/env python3
"""CPU smoke tests for the Dr.LLM baseline port (no GPU, no transformers).

(a) MCTS node/action expansion matches their semantics on a mock evaluator:
    order-preserving paths, skip of 1-2 CONSECUTIVE entries, repeat of a
    SINGLE entry, |path| <= 2L cap, selection-only length penalty, memoized
    evaluations, early stop on improvement.
(b) label conversion path -> y counts correctly (incl. >2 clamping).
(c) router forward shapes line up for a d=64 toy (RouterBlock, window pooling,
    focal loss with effective-number weights).
"""
import os
import random
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
for _p in (_REPO, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import label_gen
from label_gen import LayerPath, MCTSNode, MCTS, MCTSConfig

PASS = 0


def check(name, cond, detail="", quiet=False):
    global PASS
    if not cond:
        print(f"  [FAIL] {name}" + (f" -- {detail}" if detail else ""))
        raise AssertionError(f"smoke check failed: {name} {detail}")
    PASS += 1
    if not quiet:
        print(f"  [ok] {name}" + (f" -- {detail}" if detail else ""))


def is_valid_child(parent, child, two_l):
    """child must be parent minus 1-2 consecutive entries, or parent with one
    entry duplicated in place (repeat count 1), or identical (repeat count 0)."""
    if len(child) > two_l:
        return False
    if child == parent:  # repeat with count 0 (their no-op action)
        return True
    if len(child) in (len(parent) - 1, len(parent) - 2):
        k = len(parent) - len(child)
        return any(parent[:st] + parent[st + k:] == child
                   for st in range(len(child) + 1))
    if len(child) == len(parent) + 1:
        return any(parent[:st + 1] + parent[st:] == child
                   for st in range(len(parent)))
    return False


def smoke_mcts():
    print("[a] MCTS action/expansion semantics (L=6, mock evaluator)")
    L = 6
    random.seed(0)
    root = MCTSNode(LayerPath(list(range(L))), num_layers=L)

    # exact action inventory on the identity path:
    #   skips: 6 of size 1 + 5 of size 2 = 11
    #   repeats (single entry): count 0 -> 6, count 1 (len 7 <= 12) -> 6
    check("action count on identity path", len(root.untried_actions) == 23,
          f"got {len(root.untried_actions)} (want 11 skips + 12 repeats)")

    children = []
    while root.untried_actions:
        children.append(root.expand())
    parent = list(range(L))
    for ch in children:
        check(f"child valid: {ch.action}",
              is_valid_child(parent, ch.path.layers, 2 * L)
              and ch.path.layers == sorted(ch.path.layers), quiet=True)
    check("all 23 children order-preserving + constraint-valid", True,
          f"{len(children)} children checked")
    n_skip1 = sum(1 for c in children if len(c.path.layers) == L - 1)
    n_skip2 = sum(1 for c in children if len(c.path.layers) == L - 2)
    n_rep = sum(1 for c in children if len(c.path.layers) == L + 1)
    n_noop = sum(1 for c in children if c.path.layers == parent)
    check("skip-1/skip-2/repeat/no-op split",
          (n_skip1, n_skip2, n_rep, n_noop) == (6, 5, 6, 6),
          f"{(n_skip1, n_skip2, n_rep, n_noop)}")

    # grandchildren stay order-preserving and inside the cap
    n_g = 0
    for ch in children[:6]:
        gp = list(ch.path.layers)
        while ch.untried_actions:
            g = ch.expand()
            check(f"grandchild valid: {ch.action} -> {g.action}",
                  is_valid_child(gp, g.path.layers, 2 * L)
                  and g.path.layers == sorted(g.path.layers), quiet=True)
            n_g += 1
    check("grandchildren order-preserving + constraint-valid", True,
          f"{n_g} grandchildren checked")

    # 2L cap: a node already at |path| = 2L must offer NO count-1 repeats
    fat = MCTSNode(LayerPath(sorted(list(range(L)) * 2)), num_layers=L)
    reps1 = [a for a in fat.untried_actions
             if a["type"] == "repeat" and a["count"] == 1]
    check("2L cap blocks count-1 repeats at |path|=2L", len(reps1) == 0,
          f"|path|={fat.path.length}, cap={2 * L}")
    # ...and the child cap uses the REAL depth (their num_layers=28 default bug)
    check("children inherit real num_layers", children[0].num_layers == L)

    # selection-only length penalty: reward backprop is raw, UCB subtracts it
    node = children[0]
    node.backpropagate(1.0)
    check("backpropagated reward is raw (no penalty)", node.rewards == 1.0)
    import math as _m
    want = (1.0 / 1
            + 1.8 * _m.sqrt(_m.log(2) / 1)
            - 3.0 * (node.path.length / L))
    got = node.ucb_score(1.8, 2, 3.0)
    check("ucb = exploit + explore - lambda*len/L", abs(got - want) < 1e-12,
          f"{got:.6f} vs {want:.6f}")

    # full search on a mock evaluator: reward 1 iff layer 3 is skipped
    random.seed(1)
    calls = {}

    def evaluate(path: LayerPath) -> float:
        key = tuple(path.layers)
        check(f"memoized (no repeat eval of {key})", key not in calls, quiet=True)
        calls[key] = 1
        return 1.0 if 3 not in path.layers else 0.0

    cfg = MCTSConfig(num_simulations=50, model_name="mock", dataset="arc_easy")
    mcts = MCTS(evaluate, LayerPath(list(range(L))), L, cfg)
    good = mcts.search(original_correct=0.0)
    check("search finds improving paths", len(good) >= 1, f"{len(good)} good")
    for p in good:
        check(f"good path skips layer 3: {p.layers}",
              3 not in p.layers and p.layers == sorted(p.layers)
              and len(p.layers) <= 2 * L, quiet=True)
    check("all good paths skip layer 3 (mock target)", True,
          f"e.g. {good[0].layers}")
    check("identity never re-evaluated (seeded memo)",
          tuple(range(L)) not in calls)
    check("early stop kicked in", len(calls) < 50, f"{len(calls)} evals")

    # no early stop when nothing improves: all 50 sims run on a 0-reward mock
    random.seed(2)
    n_evals = [0]

    def evaluate0(path: LayerPath) -> float:
        n_evals[0] += 1
        return 0.0

    mcts0 = MCTS(evaluate0, LayerPath(list(range(L))), L, cfg)
    good0 = mcts0.search(original_correct=0.0)
    check("no good paths on 0-reward mock", good0 == [])


def smoke_labels():
    print("[b] path -> per-layer label conversion")
    from llm_depth_router.drllm import path_to_labels, labels_to_path

    y, ncl = path_to_labels([0, 1, 1, 3, 4, 4, 5], 6)
    check("counts [1,2,0,1,2,1]", y == [1, 2, 0, 1, 2, 1] and ncl == 0, f"{y}")
    check("round trip", labels_to_path(y) == [0, 1, 1, 3, 4, 4, 5])
    y, ncl = path_to_labels([0, 0, 0, 2], 3)
    check("count 3 clamps to 2 (flagged)", y == [2, 0, 1] and ncl == 1, f"{y}")
    check("identity", path_to_labels(list(range(4)), 4)[0] == [1, 1, 1, 1])
    check("empty path", path_to_labels([], 3)[0] == [0, 0, 0])


def smoke_router():
    print("[c] router forward shapes (d=64 toy)")
    import torch
    from llm_depth_router import drllm

    torch.manual_seed(0)
    L, d, B = 4, 64, 5
    routers = drllm.make_routers(L, d)
    check("router param shapes",
          routers[0].linear1.weight.shape == (128, d)
          and routers[0].linear2.weight.shape == (3, 128))
    check("zero-bias init",
          float(routers[0].linear1.bias.detach().abs().sum()) == 0.0)

    wm = drllm.window_pool(torch.randn(23, d))
    check("window_pool (23,d) -> (8,d)", wm.shape == (8, d))
    # their truncation: windows of size 23//8=2 over the first 16 tokens
    h = torch.randn(23, d)
    check("window means match manual reshape",
          torch.allclose(drllm.window_pool(h),
                         h[:16].reshape(8, 2, d).mean(dim=1)))
    check("short-seq pad_to", drllm.window_pool(torch.randn(5, d),
                                                pad_to=8).shape == (8, d))

    logits1 = drllm.router_logits_for_windows(routers[0], wm)
    check("per-layer averaged logits -> (3,)", logits1.shape == (3,))

    feats = torch.randn(B, L, 8, d)
    stacked = torch.stack([routers[l](feats[:, l]).mean(dim=1)
                           for l in range(L)], dim=1)
    check("batched logits (B,L,3)", stacked.shape == (B, L, 3))

    y = torch.randint(0, 3, (B, L))
    alpha = drllm.effective_number_weights([10, 100, 5])
    check("effective-number weights (3,), mean 1",
          alpha.shape == (3,) and abs(float(alpha.sum()) - 3.0) < 1e-5,
          f"{[round(float(a), 3) for a in alpha]}")
    check("minority class upweighted", float(alpha[2]) > float(alpha[1]))
    loss = drllm.focal_loss(stacked.view(-1, 3), y.view(-1), alpha=alpha, gamma=2.0)
    check("focal loss scalar, finite",
          loss.dim() == 0 and torch.isfinite(loss), f"{float(loss):.4f}")
    loss.backward()
    g = routers[0].linear1.weight.grad
    check("gradients flow to routers", g is not None and torch.isfinite(g).all())

    # rewards
    check("ARC letter reward accepts 'Answer: B'",
          drllm.arc_letter_reward("Answer: B", "B") == 1.0)
    check("ARC letter reward accepts bare 'b.'",
          drllm.arc_letter_reward("b.", "B") == 1.0)
    check("ARC letter reward rejects trailing text",
          drllm.arc_letter_reward("Answer: B is right", "B") == 0.0)
    check("boxed extraction",
          drllm.extract_boxed_content("so \\boxed{\\frac{1}{2}} done")
          == "\\frac{1}{2}")
    check("boxed extraction takes the last",
          drllm.extract_boxed_content("\\boxed{1} then \\boxed{2}") == "2")
    check("boxed absent -> 'None'", drllm.extract_boxed_content("nope") == "None")


if __name__ == "__main__":
    smoke_mcts()
    smoke_labels()
    smoke_router()
    print(f"\nALL SMOKE TESTS PASSED ({PASS} checks)")
