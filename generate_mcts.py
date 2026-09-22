#!/usr/bin/env python3
"""
Offline MCTS discovery of valid program-of-layers (PoLar) execution paths.

This produces the ``merged_mcts_samples.json`` supervision files that
``run_polar.py`` consumes (see README "Supervision Format" / "Expected Data
Layout"). For each problem we search over *layer programs* -- subsets of the
base model's decoder layers executed in order -- and record which programs
still produce a correct answer (``final_valid_transitions``) and which do not
(``final_invalid_transitions``).

Search space
------------
A program is a decision, for each original layer index ``0..D-1`` taken in
order, to KEEP or SKIP that layer. The executed path is the ordered list of
kept indices, e.g. ``[0, 1, 2, 4, 5, ...]`` (layer 3 skipped). Size-1 KEEP/SKIP
segments span the entire skip/keep program space and are always parseable by
``polar.data.parse_path_to_seg_and_ops`` (max_pack>=1), so the emitted paths
train cleanly.

Repeat (layer looping) IS searched when ``--p_loop > 0``: block actions repeat a
contiguous segment of ``k`` layers ``r`` extra times (k, r <= 4 by default),
following the paper's CoLa action space. This relies on the loop-safe KV cache in
``llm_depth_router/patches/qwen2.py`` (per-path-position cache slots), which is
always enabled here and is byte-identical to vanilla on the identity path.

Correctness
-----------
The model is run with the discovered custom path via
``llm_depth_router.model.setup_custom_path`` and generates a full response;
the answer is extracted and compared to the reference with
``dart_math.eval.EvaluatorMath`` (the same evaluator the release uses).

Sharding
--------
Problems are trivially data-parallel. Launch one process per GPU with distinct
``--shard_id``/``--num_shards`` (problem i goes to shard ``i % num_shards``),
each writing ``merged_mcts_samples.shard{k}.json``; then run ``--merge`` to
combine them into the final ``merged_mcts_samples.json``.
"""

import argparse
import glob
import json
import math
import os
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

# ----------------------------------------------------------------------------
# Problem I/O
# ----------------------------------------------------------------------------

def load_problems(path: str) -> List[Dict[str, Any]]:
    """Load problems from a .jsonl (one object per line) or .json (list) file."""
    problems: List[Dict[str, Any]] = []
    with open(path, "r") as f:
        if path.endswith(".jsonl"):
            for line in f:
                line = line.strip()
                if line:
                    problems.append(json.loads(line))
        else:
            data = json.load(f)
            problems = data if isinstance(data, list) else data.get("samples", list(data.values()))
    return problems


def problem_fields(p: Dict[str, Any], idx: int) -> Tuple[str, str, str]:
    """Return (problem_id, question, gt_answer_string)."""
    pid = str(p.get("id", p.get("problem_id", idx)))
    q = p.get("question") or p.get("problem") or p.get("prompt") or ""
    gt = p.get("answer")
    if gt is None:
        gt = p.get("gt_ans") or p.get("ground_truth") or ""
    return pid, str(q), str(gt)


# ----------------------------------------------------------------------------
# Answer checking (dart_math evaluator, run synchronously)
# ----------------------------------------------------------------------------

_WORKER_EV = None


def _check_worker(gt: str, resp: str) -> Tuple[bool, str]:
    """Runs in a Pebble worker process; killed (not signalled) on timeout."""
    global _WORKER_EV
    if _WORKER_EV is None:
        from dart_math.eval import EvaluatorMath

        # use_orig_eq_for_olympiadbench=False -> plain math eq (no dataset/query needed).
        _WORKER_EV = EvaluatorMath(strict_extract=False, use_orig_eq_for_olympiadbench=False)
    try:
        ans = str(_WORKER_EV.extract_ans(resp))
    except Exception:
        return False, ""
    if not ans:
        return False, ans
    try:
        return bool(_WORKER_EV.eq(str(gt), ans)), ans
    except Exception:
        return False, ans


class AnswerChecker:
    """dart_math evaluator with a HARD per-call timeout via a worker process.

    Degenerate skip/loop programs emit pathological strings on which dart_math's
    extraction regexes / sympy ``eq`` can spin forever AT C LEVEL (uninterruptible
    by Python signal handlers); with greedy decoding a plain restart regenerates
    the same string, livelocking the shard. Pebble kills and respawns the worker
    on timeout, so any slow check just scores as incorrect. The worker never
    touches CUDA, so forking the CUDA parent is safe.
    """

    def __init__(self, timeout_s: int = 15):
        from pebble import ProcessPool

        self._pool = ProcessPool(max_workers=1)
        self.timeout_s = int(timeout_s)

    def is_correct(self, gt: str, resp: str) -> Tuple[bool, str]:
        fut = self._pool.schedule(_check_worker, args=(str(gt), str(resp)),
                                  timeout=self.timeout_s)
        try:
            return fut.result()
        except Exception:      # TimeoutError, ProcessExpired, ...
            return False, ""


# ----------------------------------------------------------------------------
# Model wrapper (HF transformers + layer-path monkeypatch)
# ----------------------------------------------------------------------------

ANSWER_PREFILL = "</think>\n\nThe final answer is \\boxed{"  # forces an immediate boxed answer
PM_SCAFFOLDS = {  # immediate-mode (prefill, chat-template kwargs) per model family
    "r1": (ANSWER_PREFILL, {}),
    "qwen3": ("The final answer is \\boxed{", {"enable_thinking": False}),
    "qwen3_5": ("The final answer is \\boxed{", {"enable_thinking": False}),
    # --- baseline roster families, mirrored from compare_programs.py's immediate
    # scaffold table (SC_PREFILL / SC_IMM_TEMPLATE_KW) ---
    "gemma4": ("The final answer is \\boxed{", {}),          # Gemma-4-26B/31B-it
    # Ministral-3-Reasoning thinks inside [THINK]...[/THINK]; an EMPTY thought
    # block is the exact analogue of R1's "</think>" immediate scaffold.
    "ministral3": ("[THINK][/THINK]The final answer is \\boxed{", {}),
    "ministral3_sys": ("The final answer is \\boxed{", {}),  # direct answer via system prompt
    "plain": ("The final answer is \\boxed{", {}),           # Llama-3.1 / Olmo-3 / Apertus instruct
    "raw": ("The final answer is \\boxed{", {}),             # base ckpts: NO chat template (see _build_inputs)
    "smollm3": ("The final answer is \\boxed{", {"enable_thinking": False}),
}


class PathModel:
    """Loads the base LLM once and generates answers under a custom layer path."""

    def __init__(self, model_path: str, device: str = "cuda", max_new_tokens: int = 32768,
                 temperature: float = 0.6, top_p: float = 0.95, immediate: bool = False,
                 choice_letters: Optional[str] = None, scaffold="r1"):
        import torch
        from llm_depth_router.model import get_model, get_tokenizer

        self.torch = torch
        self.model_path = model_path
        self.device = device
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.immediate = bool(immediate)
        # Forced-choice mode: answer by argmax over these option letters in a single
        # forward pass (see arc_mc.choose_letter) instead of decoding tokens.
        self.choice_letters = choice_letters or None
        # Fail fast on an unknown scaffold: a silent fallback to the r1 prefill
        # (the old `.get(..., PM_SCAFFOLDS["r1"])`) closes a <think> block that a
        # non-R1 model never opened and poisons every pool it generates.
        if scaffold not in PM_SCAFFOLDS:
            raise KeyError(
                f"Unknown scaffold {scaffold!r}; known: {sorted(PM_SCAFFOLDS)}. "
                "Refusing to fall back to the 'r1' prefill."
            )
        self.scaffold = scaffold

        self.tokenizer = get_tokenizer(model_path)
        self.model = get_model(model_path, device=device)
        self.model.eval()
        # Per-path-position KV-cache slots: required for paths with repeated
        # ("looped") layer indices, a no-op side effect for monotonic paths.
        self.model.model.loop_safe = True
        _c = self.model.config
        # multimodal wrappers (Ministral/Mistral3, Gemma-4) nest it under text_config
        self.depth = int(getattr(_c, "num_hidden_layers", 0)
                         or _c.text_config.num_hidden_layers)
        self.letter_ids = None
        if self.choice_letters:
            import arc_mc
            self.letter_ids = arc_mc.letter_token_ids(self.tokenizer, self.choice_letters)

    def _build_inputs(self, question: str):
        if self.immediate:
            instruction = question + "\n\nGive the final answer directly."
        else:
            instruction = (
                question
                + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
            )
        messages = [{"role": "user", "content": instruction}]
        scaffold = getattr(self, "scaffold", "r1")
        if scaffold not in PM_SCAFFOLDS:
            # No silent fallback to the r1 prefill (see __init__).
            raise KeyError(f"Unknown scaffold {scaffold!r}; known: {sorted(PM_SCAFFOLDS)}")
        prefill, tkw = PM_SCAFFOLDS[scaffold]
        kw = dict(tkw) if self.immediate else {}
        if scaffold == "raw":
            # base checkpoints without a chat template: plain-text continuation
            # (mirrors compare_programs.py's raw branch)
            text = instruction + "\n\n"
        else:
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, **kw
            )
        if self.immediate:
            # Close <think> and prefill the boxed scaffold: the model's next tokens
            # ARE the answer (single-step direct-response prediction, no reasoning).
            text = text + prefill
        return self.tokenizer([text], return_tensors="pt").to(self.model.device)

    def generate(self, question: str, path: List[int]) -> str:
        from llm_depth_router.model import setup_custom_path

        setup_custom_path(self.model, path)
        inputs = self._build_inputs(question)
        gen_kwargs = dict(
            max_new_tokens=self.max_new_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        # transformers 5.x preallocates hybrid sliding/global cache layers per
        # ORIGINAL layer index; loop-safe position remapping overruns and
        # type-mismatches them on non-identity paths. Cache-free execution is
        # exact under the patch (mirrors compare_programs.py). Under tf 4.x the
        # release's loop-safe qwen2 cache patch is kept (validated byte-identical).
        if path != list(range(self.depth)):
            import transformers
            if int(str(transformers.__version__).split(".")[0]) >= 5:
                gen_kwargs["use_cache"] = False
        if self.temperature and self.temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=self.temperature, top_p=self.top_p)
        else:
            gen_kwargs.update(do_sample=False)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, **gen_kwargs)
        new_tokens = out[0][inputs.input_ids.shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)


# ----------------------------------------------------------------------------
# MCTS over layer programs: block actions keep / skip-k / repeat-k-block r times
# (k, r in {1..max_k/max_r}), following the paper's CoLa search space.
# ----------------------------------------------------------------------------

# Action encoding: ("keep", 1, 0) | ("skip", k, 0) | ("rep", k, r)
# "rep" emits the block [cursor, cursor+k) a total of (r+1) times (r extra copies).


class _Node:
    __slots__ = ("cursor", "kept", "n_kept", "parent", "action", "children", "N", "W", "untried")

    def __init__(self, cursor: int, kept: Tuple[int, ...], n_kept: int, parent, action, untried):
        self.cursor = cursor          # next original layer index to decide (0..D)
        self.kept = kept              # executed indices emitted so far (may contain repeats)
        self.n_kept = n_kept          # count of DISTINCT original layers kept so far
        self.parent = parent
        self.action = action          # action taken from parent to reach this node
        self.children: Dict[Tuple[str, int, int], "_Node"] = {}
        self.N = 0
        self.W = 0.0
        self.untried = untried        # legal actions not yet expanded


class MCTS:
    """UCT search over keep/skip-k/repeat-k,r block programs; records validity."""

    def __init__(self, depth: int, evaluate_fn, num_rollouts: int, *, c_uct: float = 1.4,
                 p_skip: float = 0.15, p_loop: float = 0.0, min_layers: int = 1,
                 max_k: int = 4, max_r: int = 4, max_exec_ratio: float = 1.5,
                 explore_eps: float = 0.1, rng: Optional[random.Random] = None,
                 log_fn=None, on_eval=None):
        self.D = depth
        self.evaluate = evaluate_fn          # path(List[int]) -> (reward float, meta dict)
        self.num_rollouts = int(num_rollouts)
        self.c_uct = float(c_uct)
        self.p_skip = float(p_skip)
        self.p_loop = float(p_loop)          # rollout-policy prob of a repeat action (0 = skip/keep only)
        self.min_layers = max(1, int(min_layers))
        self.max_k = max(1, int(max_k))
        self.max_r = max(0, int(max_r))
        self.max_exec = max(depth, int(round(float(max_exec_ratio) * depth)))
        self.explore_eps = float(explore_eps)  # prob of picking a random child in selection
        self.rng = rng or random.Random(0)
        self.log = log_fn or (lambda *a, **k: None)
        self.on_eval = on_eval               # optional callback(rec) after each NEW eval (for checkpointing)
        self.cache: Dict[Tuple[int, ...], float] = {}   # path -> reward
        self.evaluated: List[Dict[str, Any]] = []       # ordered eval records
        self.n_evals = 0

    def _legal_actions(self, cursor: int, path_len: int, n_kept: int):
        """Enumerate legal block actions at a state."""
        acts = [("keep", 1, 0)]
        remaining = self.D - cursor
        # skip k layers, as long as min_layers distinct kept layers stay reachable
        for k in range(1, min(self.max_k, remaining) + 1):
            if n_kept + (remaining - k) >= self.min_layers:
                acts.append(("skip", k, 0))
        # repeat a block of k layers r extra times, within the executed-length cap
        if self.p_loop > 0 or self.max_r > 0:
            for k in range(1, min(self.max_k, remaining) + 1):
                for r in range(1, self.max_r + 1):
                    if path_len + k * (r + 1) + (remaining - k) <= self.max_exec:
                        acts.append(("rep", k, r))
        return acts

    def preload(self, records: List[Dict[str, Any]]) -> int:
        """Seed the cache/evaluated with previously-computed evals so a resumed
        run does not regenerate them. Records are {path, reward, ...}."""
        n = 0
        for rec in records:
            try:
                path = tuple(rec["path"])
            except (KeyError, TypeError):
                continue
            if path in self.cache:
                continue
            self.cache[path] = float(rec["reward"])
            self.evaluated.append(rec)
            self.n_evals += 1
            n += 1
        if n:
            self.log(f"    [resume] preloaded {n} cached eval(s) (n_evals={self.n_evals}/{self.num_rollouts})")
        return n

    def _apply(self, node: _Node, action: Tuple[str, int, int]) -> _Node:
        op, k, r = action
        c = node.cursor
        if op == "keep":
            kept = node.kept + (c,)
            n_kept = node.n_kept + 1
            cursor = c + 1
        elif op == "skip":
            kept = node.kept
            n_kept = node.n_kept
            cursor = c + k
        else:  # rep: emit block (r+1) times total
            block = tuple(range(c, c + k))
            kept = node.kept + block * (r + 1)
            n_kept = node.n_kept + k
            cursor = c + k
        untried = self._legal_actions(cursor, len(kept), n_kept) if cursor < self.D else []
        return _Node(cursor, kept, n_kept, node, action, untried)

    def _uct_child(self, node: _Node) -> _Node:
        # Paper-style random exploration: with prob explore_eps pick a random child.
        kids = list(node.children.values())
        if self.explore_eps > 0 and self.rng.random() < self.explore_eps:
            return self.rng.choice(kids)
        best, best_score = None, -1e18
        for child in kids:
            if child.N == 0:
                score = 1e17
            else:
                exploit = child.W / child.N
                explore = self.c_uct * math.sqrt(math.log(node.N + 1) / child.N)
                score = exploit + explore
            if score > best_score:
                best, best_score = child, score
        return best

    def _rollout_policy(self, node: _Node) -> Tuple[int, ...]:
        """Complete a partial program to a terminal path with a sparse-edit policy."""
        cursor, kept, n_kept = node.cursor, list(node.kept), node.n_kept
        while cursor < self.D:
            remaining = self.D - cursor
            u = self.rng.random()
            # skip a block (respecting min_layers reachability)
            if u < self.p_skip:
                kmax = min(self.max_k, remaining)
                ks = [k for k in range(1, kmax + 1)
                      if n_kept + (remaining - k) >= self.min_layers]
                if ks:
                    cursor += self.rng.choice(ks)
                    continue
            # repeat a block (respecting the executed-length cap)
            elif u < self.p_skip + self.p_loop:
                kmax = min(self.max_k, remaining)
                cand = [(k, r) for k in range(1, kmax + 1) for r in range(1, self.max_r + 1)
                        if len(kept) + k * (r + 1) + (remaining - k) <= self.max_exec]
                if cand:
                    k, r = self.rng.choice(cand)
                    kept.extend(list(range(cursor, cursor + k)) * (r + 1))
                    n_kept += k
                    cursor += k
                    continue
            kept.append(cursor)
            n_kept += 1
            cursor += 1
        return tuple(kept)

    def _evaluate_path(self, path: Tuple[int, ...]) -> float:
        if path in self.cache:
            return self.cache[path]
        reward, meta = self.evaluate(list(path))
        self.cache[path] = reward
        self.n_evals += 1
        n_rep = len(path) - len(set(path))
        rec = {"path": list(path), "len": len(path), "n_distinct": len(set(path)),
               "n_repeat": n_rep, "reward": float(reward)}
        rec.update(meta or {})
        self.evaluated.append(rec)
        if self.on_eval is not None:
            self.on_eval(rec)            # persist immediately so nothing is lost on a crash/timeout
        self.log(f"    [eval {self.n_evals}/{self.num_rollouts}] len={len(path)} rep={n_rep} "
                 f"reward={reward:.3f} ans={meta.get('answer') if meta else ''!r}")
        return reward

    def _backprop(self, node: _Node, reward: float) -> None:
        while node is not None:
            node.N += 1
            node.W += reward
            node = node.parent

    def run(self, seed_paths: Optional[List[List[int]]] = None) -> None:
        # Seed the cache with any explicitly provided paths (e.g. the full path).
        for sp in (seed_paths or []):
            if self.n_evals >= self.num_rollouts:
                return
            self._evaluate_path(tuple(sp))

        root = _Node(0, tuple(), 0, None, None, self._legal_actions(0, 0, 0))
        while self.n_evals < self.num_rollouts:
            node = root
            # 1) Selection
            while not node.untried and node.children and node.cursor < self.D:
                node = self._uct_child(node)
            # 2) Expansion
            if node.untried and node.cursor < self.D:
                action = node.untried.pop(self.rng.randrange(len(node.untried)))
                node = self._apply(node, action)
                node.parent.children[action] = node
            # 3) Simulation
            path = self._rollout_policy(node)
            if len(set(path)) < self.min_layers:
                # Degenerate; do not spend budget, just backprop 0.
                self._backprop(node, 0.0)
                continue
            reward = self._evaluate_path(path)
            # 4) Backpropagation
            self._backprop(node, reward)


# ----------------------------------------------------------------------------
# Per-problem driver
# ----------------------------------------------------------------------------

def process_problem(pm: PathModel, checker: AnswerChecker, pid: str, question: str, gt: str,
                    *, num_rollouts: int, min_layers: int, p_skip: float, p_loop: float,
                    max_k: int, max_r: int, max_exec_ratio: float, explore_eps: float,
                    length_penalty: float, seed: int, extra_seed_paths: Optional[List[List[int]]] = None,
                    save_responses_path: Optional[str], ckpt_path: Optional[str], log_fn,
                    variants: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
    D = pm.depth
    full_path = list(range(D))
    rng = random.Random(seed)
    resp_sink = open(save_responses_path, "a") if save_responses_path else None

    # Resume: load any evals checkpointed for this problem in a prior run.
    prior: List[Dict[str, Any]] = []
    if ckpt_path and os.path.exists(ckpt_path):
        with open(ckpt_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    prior.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # tolerate a torn last line from a hard kill
    if ckpt_path:
        # problem ids can be path-like (e.g. rebuilt DART "MATH/train/prealgebra/513.json"),
        # so the per-problem checkpoint needs its parent directories created
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    ckpt_sink = open(ckpt_path, "a") if ckpt_path else None

    def on_eval(rec: Dict[str, Any]) -> None:
        if ckpt_sink is not None:
            ckpt_sink.write(json.dumps(rec) + "\n")
            ckpt_sink.flush()
            os.fsync(ckpt_sink.fileno())

    def evaluate(path: List[int]) -> Tuple[float, Dict[str, Any]]:
        if variants is not None:
            # Forced choice: one prefill per variant, no decoding. Correct only if the
            # program picks the gold under EVERY option ordering, which is what keeps
            # lucky guesses out of the supervision (see arc_mc.score_variants).
            import arc_mc
            correct, ans, _ = arc_mc.score_variants(
                pm, variants, path, pm.choice_letters, pm.letter_ids)
            resp = ans
        else:
            resp = pm.generate(question, path)
            # In immediate mode the boxed "{" lives in the prefill; restore it for extraction.
            scored = ("\\boxed{" + resp) if pm.immediate else resp
            correct, ans = checker.is_correct(gt, scored)
        if resp_sink is not None:
            resp_sink.write(json.dumps({"id": pid, "path": path, "answer": ans,
                                        "correct": correct, "response": resp}) + "\n")
            resp_sink.flush()
        # Paper-style compactness incentive: correct minus a length-proportional
        # penalty. Small enough that a correct path always outranks an incorrect one.
        reward = (1.0 if correct else 0.0) - length_penalty * (len(path) / D)
        return reward, {"answer": ans, "correct": bool(correct)}

    mcts = MCTS(D, evaluate, num_rollouts=num_rollouts, p_skip=p_skip, p_loop=p_loop,
                min_layers=min_layers, max_k=max_k, max_r=max_r,
                max_exec_ratio=max_exec_ratio, explore_eps=explore_eps,
                rng=rng, log_fn=log_fn, on_eval=on_eval)
    if prior:
        mcts.preload(prior)   # cached paths won't be regenerated
    # Seed with the full-depth path (baseline first), then any transferred seed
    # programs, then spend the remaining budget on fresh tree search.
    # (Already-evaluated paths were preloaded above and cost nothing.)
    mcts.run(seed_paths=[full_path] + [list(p) for p in (extra_seed_paths or [])])

    if resp_sink is not None:
        resp_sink.close()
    if ckpt_sink is not None:
        ckpt_sink.close()

    # Validity is answer correctness (the reward itself carries the length penalty).
    correct_by_path = {tuple(r["path"]): bool(r.get("correct", r["reward"] >= 1.0))
                       for r in mcts.evaluated}
    valid, invalid = [], []
    for path in mcts.cache:
        (valid if correct_by_path.get(path, False) else invalid).append(list(path))
    initial_score = 1.0 if correct_by_path.get(tuple(full_path), False) else 0.0

    return {
        "id": pid,
        "question": question,
        "gt_ans": str(gt),
        "answer": gt,
        "initial_score": initial_score,
        "initial_transition": full_path,
        "final_valid_transitions": valid,
        "final_invalid_transitions": invalid,
        "mcts_stats": {
            "depth": D,
            "n_eval": mcts.n_evals,
            "n_valid": len(valid),
            "n_invalid": len(invalid),
            "num_rollouts": num_rollouts,
        },
        "evaluated": mcts.evaluated,
    }


# ----------------------------------------------------------------------------
# Output paths / merge
# ----------------------------------------------------------------------------

def diff_dir(data_root: str, model_path: str, target_diff: int) -> str:
    return os.path.join(os.path.abspath(os.path.expanduser(data_root)),
                        model_path.strip("/"), f"dart-math-diff-{int(target_diff)}")


def shard_path(base_dir: str, shard_id: int) -> str:
    return os.path.join(base_dir, f"merged_mcts_samples.shard{shard_id}.json")


def merged_path(base_dir: str) -> str:
    return os.path.join(base_dir, "merged_mcts_samples.json")


def do_merge(base_dir: str, log_fn) -> str:
    shard_files = sorted(glob.glob(os.path.join(base_dir, "merged_mcts_samples.shard*.json")))
    if not shard_files:
        raise FileNotFoundError(f"No shard files found in {base_dir}")
    by_id: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for sf in shard_files:
        with open(sf) as f:
            payload = json.load(f)
        for s in payload.get("samples", []):
            sid = str(s.get("id"))
            if sid not in by_id:
                order.append(sid)
            by_id[sid] = s  # later shard wins on collision (shards are disjoint anyway)
        log_fn(f"[merge] {sf}: {len(payload.get('samples', []))} samples")
    samples = [by_id[sid] for sid in order]
    out = merged_path(base_dir)
    with open(out, "w") as f:
        json.dump({"samples": samples}, f)
    n_valid = sum(len(s.get("final_valid_transitions", [])) for s in samples)
    log_fn(f"[merge] wrote {len(samples)} samples ({n_valid} total valid transitions) -> {out}")
    return out


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_path", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
    ap.add_argument("--problems", default="data/aimo-2026-reference.jsonl",
                    help="Input .jsonl/.json of problems.")
    ap.add_argument("--data_root", default="./data",
                    help="Root of the {data_root}/{model_path}/dart-math-diff-N/ layout.")
    ap.add_argument("--target_diff", type=int, default=1,
                    help="Difficulty bucket to write under (these problems are not DART-Math "
                         "stratified; a single bucket is used).")
    # search
    ap.add_argument("--num_rollouts", type=int, default=64, help="Path evaluations per problem.")
    ap.add_argument("--min_layers", type=int, default=None,
                    help="Minimum kept layers in any evaluated path (default: ceil(0.5*D)).")
    ap.add_argument("--p_skip", type=float, default=0.15, help="Rollout skip probability per step.")
    ap.add_argument("--p_loop", type=float, default=0.0,
                    help="Rollout repeat probability per step (0 disables repeat actions).")
    ap.add_argument("--max_k", type=int, default=4, help="Max block size for skip/repeat actions.")
    ap.add_argument("--max_r", type=int, default=4, help="Max extra repetitions of a repeated block.")
    ap.add_argument("--max_exec_ratio", type=float, default=1.5,
                    help="Cap on executed length as a multiple of the original depth.")
    ap.add_argument("--explore_eps", type=float, default=0.1,
                    help="Probability of picking a random child during selection.")
    ap.add_argument("--length_penalty", type=float, default=0.0,
                    help="Reward penalty per executed-length/depth (e.g. 0.2 favors compact paths).")
    ap.add_argument("--seed_paths_file", default=None,
                    help="JSON list of layer paths to evaluate FIRST on every problem (after the "
                         "full path, within --num_rollouts). Use to transfer programs that worked "
                         "on another dataset before spending budget on fresh search.")
    # generation
    ap.add_argument("--max_new_tokens", type=int, default=32768)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--task", default="math", choices=["math", "arc_mc"],
                    help="'arc_mc' = multiple-choice textual ARC (prep_arc.py): forced "
                         "single-forward-pass choice over option letters, letter-match "
                         "scoring, and consistency across the stored option orderings.")
    ap.add_argument("--choice_letters", default="ABCD",
                    help="option letters for --task arc_mc")
    ap.add_argument("--mc_consistency", type=int, default=3,
                    help="how many stored option-order variants must ALL be answered "
                         "correctly for a program to count as correct (1 = no "
                         "consistency requirement; guessing then passes at 1/n_options)")
    ap.add_argument("--scaffold", default="r1", choices=list(PM_SCAFFOLDS),
                    help="immediate-mode prompt scaffold family; must match the model "
                         "(r1 closes <think>, qwen3/qwen3_5 disable thinking).")
    ap.add_argument("--immediate", action="store_true",
                    help="Direct-response prediction: close <think> and prefill the boxed "
                         "scaffold so the model answers in a single step. Pair with a small "
                         "--max_new_tokens (e.g. 16) and --temperature 0 for a deterministic reward.")
    # sharding / infra
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None, help="Only process the first N problems.")
    ap.add_argument("--save_responses", action="store_true",
                    help="Also dump full generations to responses.shard{k}.jsonl (large).")
    ap.add_argument("--merge", action="store_true",
                    help="Merge existing shard files into merged_mcts_samples.json and exit.")
    return ap


def main(argv=None):
    args = build_argparser().parse_args(argv)
    log = lambda *a: print(*a, flush=True)

    base_dir = diff_dir(args.data_root, args.model_path, args.target_diff)
    os.makedirs(base_dir, exist_ok=True)

    if args.merge:
        do_merge(base_dir, log)
        return

    problems = load_problems(args.problems)
    if args.limit is not None:
        problems = problems[: args.limit]
    # Deterministic shard assignment by problem index.
    shard = [(i, p) for i, p in enumerate(problems) if i % args.num_shards == args.shard_id]
    log(f"[shard {args.shard_id}/{args.num_shards}] {len(shard)} of {len(problems)} problems | "
        f"model={args.model_path} device={args.device}")

    arc_mode = args.task == "arc_mc"
    pm = PathModel(args.model_path, device=args.device, max_new_tokens=args.max_new_tokens,
                   temperature=args.temperature, top_p=args.top_p,
                   immediate=args.immediate or arc_mode,
                   choice_letters=args.choice_letters if arc_mode else None,
                   scaffold=args.scaffold)
    if arc_mode:
        import arc_mc
        checker = arc_mc.MCChecker()
        log(f"[task] arc_mc forced choice over {args.choice_letters!r} "
            f"(token ids {pm.letter_ids}) | consistency k={args.mc_consistency}")
    else:
        checker = AnswerChecker()
    log(f"[model] loaded {args.model_path} depth={pm.depth} immediate={pm.immediate}")

    min_layers = args.min_layers if args.min_layers is not None else math.ceil(0.5 * pm.depth)
    extra_seed_paths = None
    if args.seed_paths_file:
        extra_seed_paths = json.load(open(args.seed_paths_file))
        log(f"[seeds] {len(extra_seed_paths)} transferred seed paths from {args.seed_paths_file}")
    resp_path = None
    if args.save_responses:
        resp_path = os.path.join(base_dir, f"responses.shard{args.shard_id}.jsonl")
        # NB: opened in append mode by process_problem so responses survive a resume.

    # Per-rollout checkpoints (path->reward), keyed by problem id so resume works
    # even if --num_shards changes between runs.
    ckpt_dir = os.path.join(base_dir, "ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)

    # Problem-level resume: keep already-completed problems from a prior shard file.
    prior_done: Dict[str, Dict[str, Any]] = {}
    sp_file = shard_path(base_dir, args.shard_id)
    if os.path.exists(sp_file):
        try:
            for s in json.load(open(sp_file)).get("samples", []):
                prior_done[str(s.get("id"))] = s
        except (json.JSONDecodeError, OSError):
            pass

    samples: List[Dict[str, Any]] = []
    for i, p in shard:
        pid, question, gt = problem_fields(p, i)
        prev = prior_done.get(str(pid))
        if prev is not None and int(prev.get("mcts_stats", {}).get("n_eval", 0)) >= args.num_rollouts:
            log(f"\n=== problem idx={i} id={pid}: already complete "
                f"({prev['mcts_stats']['n_eval']} evals) -> skipping ===")
            samples.append(prev)
            with open(sp_file, "w") as f:
                json.dump({"samples": samples}, f)
            continue
        variants = None
        if arc_mode:
            import arc_mc
            variants = arc_mc.problem_variants(p, question, gt, args.mc_consistency)
        log(f"\n=== problem idx={i} id={pid} gt={gt!r} ===")
        rec = process_problem(
            pm, checker, pid, question, gt, variants=variants,
            num_rollouts=args.num_rollouts, min_layers=min_layers, p_skip=args.p_skip,
            p_loop=args.p_loop, max_k=args.max_k, max_r=args.max_r,
            max_exec_ratio=args.max_exec_ratio, explore_eps=args.explore_eps,
            length_penalty=args.length_penalty, extra_seed_paths=extra_seed_paths,
            seed=args.seed + i, save_responses_path=resp_path,
            ckpt_path=os.path.join(ckpt_dir, f"{pid}.jsonl"), log_fn=log,
        )
        st = rec["mcts_stats"]
        log(f"--- idx={i} id={pid}: initial_score={rec['initial_score']} "
            f"valid={st['n_valid']} invalid={st['n_invalid']} evals={st['n_eval']}")
        samples.append(rec)
        # Persist incrementally so a crash mid-shard does not lose completed problems.
        with open(sp_file, "w") as f:
            json.dump({"samples": samples}, f)

    out = shard_path(base_dir, args.shard_id)
    log(f"\n[shard {args.shard_id}] wrote {len(samples)} samples -> {out}")
    if args.num_shards == 1:
        do_merge(base_dir, log)


if __name__ == "__main__":
    sys.exit(main())
