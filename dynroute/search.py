"""Program search (paper §3.2 "Search", Appendix B "Program search").

Monte-Carlo tree search over programs, following the block actions of Li et al.: walking the layers
bottom-up, each step either keeps the next layer, skips the next k layers, or runs the next k layers
and then r more times (a cycle). Each search evaluates `rollouts` distinct programs (300 in the paper),
the standard pass first; the reward of a program is its fitness R (Eq. 1, see `readout.fitness`).

Constraints (paper values): k <= 4 layers per block, r <= 2 extra passes, at least D/2 distinct layers
kept, executed length <= 1.5 D. Rollouts complete a partial program with a sparse random policy
(skip a block with p_skip = .12, cycle a block with p_loop = .15, otherwise keep). Selection is UCT
(c = 1.4) with a random child taken with probability explore_eps = .2.

This is a line-by-line re-implementation of `generate_mcts.MCTS` (the code that ran); the random
draws happen in the same order, so the same seed yields the same programs (checks/check_search.py).
"""
import math
import random
import zlib


class Node:
    def __init__(self, cursor, path, n_kept, parent, untried):
        self.cursor, self.path, self.n_kept, self.parent = cursor, path, n_kept, parent
        self.untried, self.children, self.N, self.W = untried, {}, 0, 0.0


class MCTS:
    def __init__(self, D, reward_fn, rollouts=300, p_skip=.12, p_loop=.15, max_k=4, max_r=2,
                 explore_eps=.2, c_uct=1.4, seed=0):
        self.D, self.reward_fn, self.rollouts = D, reward_fn, rollouts
        self.p_skip, self.p_loop, self.max_k, self.max_r = p_skip, p_loop, max_k, max_r
        self.eps, self.c = explore_eps, c_uct
        self.min_layers, self.max_len = max(1, D // 2), max(D, round(1.5 * D))
        self.rng = seed if isinstance(seed, random.Random) else random.Random(seed)
        self.cache, self.evaluated = {}, []          # path -> reward; evaluation records in order

    # ---- action space -------------------------------------------------------------------------
    def actions(self, cursor, length, n_kept):
        """Legal block actions at layer `cursor`: keep / skip k / repeat k layers r extra times."""
        rem = self.D - cursor
        acts = [("keep", 1, 0)]
        acts += [("skip", k, 0) for k in range(1, min(self.max_k, rem) + 1) if n_kept + rem - k >= self.min_layers]
        acts += [("rep", k, r) for k in range(1, min(self.max_k, rem) + 1) for r in range(1, self.max_r + 1)
                 if length + k * (r + 1) + rem - k <= self.max_len]
        return acts

    def child(self, node, action):
        op, k, r = action
        c = node.cursor
        if op == "keep":
            path, n_kept, cursor = node.path + (c,), node.n_kept + 1, c + 1
        elif op == "skip":
            path, n_kept, cursor = node.path, node.n_kept, c + k
        else:
            path, n_kept, cursor = node.path + tuple(range(c, c + k)) * (r + 1), node.n_kept + k, c + k
        untried = self.actions(cursor, len(path), n_kept) if cursor < self.D else []
        node.children[action] = Node(cursor, path, n_kept, node, untried)
        return node.children[action]

    # ---- the four MCTS steps ------------------------------------------------------------------
    def select(self, node):
        kids = list(node.children.values())
        if self.eps > 0 and self.rng.random() < self.eps:
            return self.rng.choice(kids)
        score = lambda ch: 1e17 if ch.N == 0 else ch.W / ch.N + self.c * math.sqrt(math.log(node.N + 1) / ch.N)
        return max(kids, key=score)                  # first of equal scores, as in the original loop

    def rollout(self, node):
        """Finish the program from `node` with the sparse random policy."""
        cursor, path, n_kept = node.cursor, list(node.path), node.n_kept
        while cursor < self.D:
            rem, u = self.D - cursor, self.rng.random()
            if u < self.p_skip:
                ks = [k for k in range(1, min(self.max_k, rem) + 1) if n_kept + rem - k >= self.min_layers]
                if ks:
                    cursor += self.rng.choice(ks)
                    continue
            elif u < self.p_skip + self.p_loop:
                cand = [(k, r) for k in range(1, min(self.max_k, rem) + 1) for r in range(1, self.max_r + 1)
                        if len(path) + k * (r + 1) + rem - k <= self.max_len]
                if cand:
                    k, r = self.rng.choice(cand)
                    path += list(range(cursor, cursor + k)) * (r + 1)
                    n_kept, cursor = n_kept + k, cursor + k
                    continue
            path.append(cursor)
            n_kept, cursor = n_kept + 1, cursor + 1
        return tuple(path)

    def evaluate(self, path):
        if path not in self.cache:
            reward, meta = self.reward_fn(list(path))
            self.cache[path] = reward
            self.evaluated.append({"path": list(path), "len": len(path), "n_distinct": len(set(path)),
                                   "n_repeat": len(path) - len(set(path)), "reward": float(reward), **(meta or {})})
        return self.cache[path]

    def run(self):
        self.evaluate(tuple(range(self.D)))          # the standard pass is always evaluated first
        root = self.root = Node(0, (), 0, None, self.actions(0, 0, 0))   # kept for inspection
        while len(self.evaluated) < self.rollouts:
            node = root
            while not node.untried and node.children and node.cursor < self.D:
                node = self.select(node)
            if node.untried and node.cursor < self.D:
                node = self.child(node, node.untried.pop(self.rng.randrange(len(node.untried))))
            path = self.rollout(node)
            reward = 0.0 if len(set(path)) < self.min_layers else self.evaluate(path)
            while node is not None:                  # backpropagate
                node.N, node.W, node = node.N + 1, node.W + reward, node.parent
        return sorted(self.evaluated, key=lambda r: -r["reward"])


def task_seed(task, seed=13):
    """Per-task RNG of the fitted searches (bbm_mcts.py). Early runs salted the seed per process
    (irreproducible but unbiased, Appendix B); the final runs use this deterministic form."""
    return random.Random(seed + zlib.crc32(task.encode()) % 100000)
