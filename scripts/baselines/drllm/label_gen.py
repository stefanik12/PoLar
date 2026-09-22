#!/usr/bin/env python3
"""Dr.LLM (arXiv:2510.12773) label generation: their MCTS over layer paths,
ported from the official data_generation.py onto OUR execution engine
(llm_depth_router.model get_model + setup_custom_path, loop_safe repeats,
use_cache=False for non-identity paths).

Search semantics are theirs, verbatim:
  actions      skip 1-2 CONSECUTIVE entries anywhere; repeat a SINGLE entry
               0 or 1 extra times (SKIP_SIZE=[1,2], REPEAT_SIZE=[1],
               REPEAT_COUNT=[0,1]); |path| <= 2L
  selection    UCB c=1.8 minus lambda=3.0 * len(path)/L (the length penalty
               exists ONLY in selection, never in the backed-up reward),
               eps-random child pick with p=0.1
  simulation   N_s simulations (spec: 50) with their early-stop rules
               (any reward > original_correct, or a solving path shorter by
               >= 2 layers found), memoized path evaluations
  rewards      ARC: their full-string letter regex on a 10-token greedy
               continuation (2 tokens for base models); DART: boxed extraction
               + mathruler-equivalent grading on 15 tokens
  data         ARC-Easy train (quota 400) + ARC-Challenge train (600) +
               DART-Math pool levels 1-5 (200/400/600/800/1000); their
               >=30%-improved replacement loop (target_accuracy=0.30)

Fix over the released code: their MCTSNode children were constructed with the
default num_layers=28, so the 2L cap was wrong for every other depth; the cap
here always uses the real model depth.

Outputs per (dataset, shard):
  <out>/<dataset>_results.shard{K}of{N}.json   their JSON schema
  <out>/labels.<dataset>.shard{K}of{N}.jsonl   question -> per-layer y in {0,1,2}
  <out>/ckpt.<dataset>.shard{K}of{N}.jsonl     append-only per-question resume
                                               log (fsync'd; replayed on rerun)
"""
import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
for _p in (_REPO, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import prompts  # scripts/baselines/drllm/prompts.py (verbatim theirs)

SKIP_SIZE = [1, 2]     # theirs, verbatim
REPEAT_SIZE = [1]
REPEAT_COUNT = [0, 1]

DATASET_QUOTAS = {     # frozen spec: 4k samples per model
    "arc_easy": 400,
    "arc_challenge": 600,
    "dart-1": 200,
    "dart-2": 400,
    "dart-3": 600,
    "dart-4": 800,
    "dart-5": 1000,
}
TARGET_ACCURACY = 0.30  # their >=30% improved-cases replacement threshold
CKPT_VERSION = 1        # per-question resume checkpoint schema


@dataclass
class MCTSConfig:
    num_simulations: int = 50       # frozen spec N_s (their default was 200)
    exploration_constant: float = 1.8
    length_penalty: float = 3.0     # lambda, selection-only
    random_prob: float = 0.1
    model_name: str = ""
    dataset: str = "arc_easy"


# ---------------------------------------------------------------------------
# their LayerPath / MCTSNode / MCTS, verbatim semantics (pure python)
# ---------------------------------------------------------------------------

class LayerPath:
    def __init__(self, layers: List[int]):
        self.layers = layers
        self.length = len(layers)
        self.unique_layers = len(set(layers))

    def copy(self):
        return LayerPath(self.layers.copy())

    def skip_layers(self, start_idx: int, num_layers: int) -> "LayerPath":
        new_layers = self.layers[:start_idx] + self.layers[start_idx + num_layers:]
        return LayerPath(new_layers)

    def repeat_layers(self, start_idx: int, num_layers: int, repeats: int) -> "LayerPath":
        segment = self.layers[start_idx:start_idx + num_layers]
        repeated_segment = segment * (repeats + 1)
        new_layers = (self.layers[:start_idx]
                      + repeated_segment
                      + self.layers[start_idx + num_layers:])
        return LayerPath(new_layers)

    def __str__(self):
        return f"LayerPath(layers={self.layers}, length={self.length})"

    def __hash__(self):
        return hash(tuple(self.layers))

    def __eq__(self, other):
        return isinstance(other, LayerPath) and self.layers == other.layers


class MCTSNode:
    def __init__(self, path: LayerPath, parent: Optional["MCTSNode"] = None,
                 action: str = "", num_layers: int = 28):
        self.path = path
        self.parent = parent
        self.action = action
        self.children: List["MCTSNode"] = []
        self.visits = 0
        self.rewards = 0.0
        self.num_layers = num_layers
        self.untried_actions = self._generate_possible_actions()

    def _generate_possible_actions(self) -> List[Dict[str, Any]]:
        actions = []
        path_len = len(self.path.layers)
        for start in range(path_len):
            for skip_size in SKIP_SIZE:
                if start + skip_size <= path_len:
                    actions.append({"type": "skip", "start": start, "size": skip_size})
        for start in range(path_len):
            for repeat_size in REPEAT_SIZE:
                for repeat_count in REPEAT_COUNT:
                    if start + repeat_size <= path_len:
                        additional_layers = repeat_size * repeat_count
                        if len(self.path.layers) + additional_layers <= self.num_layers * 2:
                            actions.append({"type": "repeat", "start": start,
                                            "size": repeat_size, "count": repeat_count})
        random.shuffle(actions)
        return actions

    def is_fully_expanded(self) -> bool:
        return len(self.untried_actions) == 0

    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def expand(self) -> "MCTSNode":
        if not self.untried_actions:
            return self
        action = self.untried_actions.pop()
        if action["type"] == "skip":
            new_path = self.path.skip_layers(action["start"], action["size"])
            action_desc = f"skip_{action['size']}_at_{action['start']}"
        else:  # repeat
            new_path = self.path.repeat_layers(action["start"], action["size"], action["count"])
            action_desc = f"repeat_{action['size']}_x{action['count']}_at_{action['start']}"
        # their code omitted num_layers here (defaulted to 28) -> broken 2L cap
        # on any other depth; pass the real depth through.
        child = MCTSNode(new_path, parent=self, action=action_desc,
                         num_layers=self.num_layers)
        self.children.append(child)
        return child

    def ucb_score(self, exploration_constant: float, total_visits: int,
                  length_penalty: float) -> float:
        if self.visits == 0:
            return float("inf")
        exploitation = self.rewards / self.visits
        exploration = exploration_constant * math.sqrt(math.log(total_visits) / self.visits)
        penalty = length_penalty * (self.path.length / self.num_layers)
        return exploitation + exploration - penalty

    def best_child(self, exploration_constant: float, total_visits: int,
                   length_penalty: float) -> "MCTSNode":
        return max(self.children,
                   key=lambda child: child.ucb_score(exploration_constant, total_visits,
                                                     length_penalty))

    def backpropagate(self, reward: float):
        self.visits += 1
        self.rewards += reward
        if self.parent:
            self.parent.backpropagate(reward)


class MCTS:
    """Their MCTS.search, verbatim control flow; the evaluator is injected."""

    def __init__(self, evaluate_fn, default_path: LayerPath, num_layers: int,
                 config: MCTSConfig):
        self.evaluate = evaluate_fn  # (path: LayerPath) -> reward float
        self.default_path = default_path
        self.num_layers = num_layers
        self.config = config

    def select_node(self, node: MCTSNode, total_visits: int) -> MCTSNode:
        while not node.is_leaf():
            if random.random() < self.config.random_prob:
                node = random.choice(node.children)
            else:
                node = node.best_child(self.config.exploration_constant,
                                       total_visits, self.config.length_penalty)
        return node

    def search(self, original_correct: float) -> List[LayerPath]:
        root = MCTSNode(self.default_path.copy(), num_layers=self.num_layers)
        evaluated_paths: Dict[LayerPath, float] = {}
        # the identity path is deterministic (greedy) and already evaluated for
        # original_correct -- seed the memo so sim 0 does not redo it.
        evaluated_paths[self.default_path] = float(original_correct)
        best_length = len(self.default_path.layers)
        for simulation in range(self.config.num_simulations):
            node = self.select_node(root, simulation + 1)
            if not node.is_fully_expanded() and node.visits > 0:
                node = node.expand()
            if node.path in evaluated_paths:
                reward = evaluated_paths[node.path]
            else:
                reward = self.evaluate(node.path)
                evaluated_paths[node.path] = reward
            if reward > 0.5 and node.path.length < best_length:
                best_length = node.path.length
            node.backpropagate(reward)
            if reward > original_correct or (
                    reward > 0.5 and best_length + 2 <= self.default_path.length):
                break
        good_paths = [p for p, r in evaluated_paths.items() if r > 0.5]
        return good_paths


# ---------------------------------------------------------------------------
# path evaluation on OUR engine
# ---------------------------------------------------------------------------

class PathEvaluator:
    """Their MCTSModel/evaluate_path on top of llm_depth_router."""

    def __init__(self, model_path: str, device: str, is_instruct: bool,
                 scaffold: str, grader_timeout: int = 15):
        import torch
        from llm_depth_router.model import get_model, get_tokenizer, setup_custom_path
        from llm_depth_router import drllm

        self.torch = torch
        self.drllm = drllm
        self.setup_custom_path = setup_custom_path
        self.model_path = model_path
        self.is_instruct = bool(is_instruct)
        self.scaffold = scaffold
        self.tokenizer = get_tokenizer(model_path)
        self.model = get_model(model_path, device=device).eval()
        self.model.model.loop_safe = True  # correct repeat execution
        cfg = self.model.config
        self.num_layers = int(getattr(cfg, "num_hidden_layers", 0)
                              or cfg.text_config.num_hidden_layers)
        self.default_path = LayerPath(list(range(self.num_layers)))
        self.grader = drllm.MathGrader(timeout_s=grader_timeout)
        self._prompt_cache: Dict[str, Any] = {}
        self.n_evals = 0

    def _inputs(self, query: str):
        cached = self._prompt_cache.get(query)
        if cached is not None:
            return cached
        text = self.drllm.render_label_prompt(self.tokenizer, query,
                                              self.is_instruct, self.scaffold)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        self._prompt_cache = {query: inputs}  # one-entry cache (per-sample reuse)
        return inputs

    def generate_with_path(self, query: str, path: LayerPath,
                           max_new_tokens: int = 10) -> str:
        self.setup_custom_path(self.model, path.layers)
        inputs = self._inputs(query)
        input_len = inputs.input_ids.shape[1]
        gk = dict(max_new_tokens=max_new_tokens, do_sample=False,
                  pad_token_id=self.tokenizer.pad_token_id
                  or self.tokenizer.eos_token_id,
                  min_length=input_len + 2)
        if path.layers != self.default_path.layers:
            # transformers 5.15.1 DynamicCache preallocates one slot per
            # ORIGINAL layer; looped/reordered paths overrun it. Cache-free
            # execution is exact under the patches.
            gk["use_cache"] = False
        with self.torch.no_grad():
            out = self.model.generate(**inputs, **gk)
        self.n_evals += 1
        new_tokens = out[0][input_len:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def evaluate_path(self, input_text: str, correct_answer: str,
                      path: LayerPath, dataset: str) -> Tuple[float, str]:
        """Their reward logic, verbatim (data_generation.py evaluate_path)."""
        is_dart = "dart" in dataset
        max_new_tokens = 15 if is_dart else (10 if self.is_instruct else 2)
        raw_response = self.generate_with_path(input_text, path,
                                               max_new_tokens=max_new_tokens)
        if is_dart:
            # their HACK: base-model few-shot prompt ends mid-'\boxed{'
            if "boxed" in input_text and not self.is_instruct:
                raw_response = "\\boxed{" + raw_response
            pred_answer = self.drllm.extract_boxed_content(raw_response.strip())
            return float(self.grader.grade(pred_answer, correct_answer)), raw_response
        return self.drllm.arc_letter_reward(raw_response, correct_answer), raw_response


# ---------------------------------------------------------------------------
# data prep (their prepare_arc_data, verbatim)
# ---------------------------------------------------------------------------

def prepare_data(dataset_name: str, is_instruct: bool) -> List[Dict[str, Any]]:
    from datasets import load_dataset

    random.seed(42)  # theirs: fixed data seed
    if dataset_name == "arc_easy":
        dataset = load_dataset("allenai/ai2_arc", "ARC-Easy", split="train")
    elif dataset_name == "arc_challenge":
        dataset = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train")
    elif "dart" in dataset_name:
        level = int(dataset_name.split("-")[-1])
        dataset = load_dataset("hkust-nlp/dart-math-pool-math", split="train")
        dataset = dataset.filter(lambda x: x["query_metadata"]["level"] == level,
                                 num_proc=8)
    else:
        raise ValueError(f"unknown dataset {dataset_name}")

    def prepare_arc_sample(item):
        question = item["question"]
        choices = item["choices"]
        answer_key = item["answerKey"]
        choices_text = (prompts.format_choices(choices["text"]) if is_instruct
                        else prompts.format_choices_base(choices["text"]))
        prompt_template = (prompts.answer_letter_long if is_instruct
                           else prompts.answer_letter_base)
        input_text = prompt_template.format(question=question, choices_text=choices_text)
        labels = choices["label"]
        correct_idx = labels.index(answer_key)
        answer_key = chr(65 + correct_idx)
        return {"input": input_text, "correct": answer_key}

    def prepare_dart_sample(item):
        question = item["query"]
        answer_key = item["gt_ans"]
        prompt_template = (prompts.answer_math if is_instruct
                           else prompts.answer_math_base)
        input_text = prompt_template.format(question=question)
        return {"input": input_text, "correct": answer_key}

    prepare_func = prepare_dart_sample if "dart" in dataset_name else prepare_arc_sample
    return [prepare_func(item) for item in dataset]


# ---------------------------------------------------------------------------
# their worker_evaluate loop (quota + >=30% improved replacement), per shard,
# plus our per-question resume checkpoint (walltime kills lose nothing)
# ---------------------------------------------------------------------------

def _rng_state_to_json(state) -> List[Any]:
    version, internal, gauss_next = state
    return [int(version), [int(v) for v in internal], gauss_next]


def _rng_state_from_json(obj) -> Tuple[Any, ...]:
    version, internal, gauss_next = obj
    return (int(version), tuple(int(v) for v in internal), gauss_next)


def _ckpt_read(path: str, log) -> Tuple[Optional[Dict[str, Any]],
                                        List[Dict[str, Any]]]:
    """(meta, per-question records in qidx order, first occurrence wins).

    Every complete record was flush()+fsync()ed, so at most the LAST line can
    be torn by a kill; unparseable lines are dropped and their questions are
    simply re-searched.
    """
    meta: Optional[Dict[str, Any]] = None
    recs: List[Dict[str, Any]] = []
    seen, n_bad = set(), 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except ValueError:
                n_bad += 1
                continue
            if "_meta" in d:
                meta = d["_meta"]
                continue
            if not isinstance(d.get("qidx"), int):
                n_bad += 1
                continue
            if d["qidx"] in seen:
                continue
            seen.add(d["qidx"])
            recs.append(d)
    if n_bad:
        log(f"  [ckpt] dropped {n_bad} unparseable line(s) from {path}")
    recs.sort(key=lambda d: d["qidx"])
    return meta, recs


def _accumulate(local: Dict[str, Any], rec: Dict[str, Any],
                required_samples: int) -> Tuple[bool, bool]:
    """Fold ONE question outcome into `local`, exactly as their loop body does.

    Returns (stop_slice, kept).  Pure: no model calls, no RNG, no I/O -- so
    replaying the recorded outcomes in qidx order rebuilds `local` (including
    the >=required_samples replace-first-non-improved regime) bit-for-bit.
    """
    local["visited_samples"] += 1
    if not rec["mcts_correct"]:  # their is_train branch: keep solvable only
        return False, False
    if not rec["improved"] and len(local["improved_cases"]) >= required_samples:
        return False, False
    if len(local["improved_cases"]) < required_samples:
        local["original_correct"].append(rec["original_correct"])
        local["mcts_correct"].append(rec["mcts_correct"])
        local["improved_cases"].append(rec["improved"])
        local["path_lengths"].append(rec["path_length"])
        local["unique_layers"].append(rec["unique_layers"])
        local["best_path"].append(rec["best_path"])
        local["good_paths"].append(rec["good_paths"])
        local["best_response"].append(rec["best_response"])
        local["questions"].append(rec["question"])
    else:
        fni = next((j for j, v in enumerate(local["improved_cases"]) if not v), None)
        if fni is None:
            return True, False
        local["original_correct"][fni] = rec["original_correct"]
        local["mcts_correct"][fni] = rec["mcts_correct"]
        local["improved_cases"][fni] = rec["improved"]
        local["path_lengths"][fni] = rec["path_length"]
        local["unique_layers"][fni] = rec["unique_layers"]
        local["best_path"][fni] = rec["best_path"]
        local["good_paths"][fni] = rec["good_paths"]
        local["best_response"][fni] = rec["best_response"]
        local["questions"][fni] = rec["question"]
    n = len(local["improved_cases"])
    if n >= required_samples and sum(local["improved_cases"]) / n >= TARGET_ACCURACY:
        return True, True
    return False, True


def run_slice(evaluator: PathEvaluator, samples: List[Dict[str, Any]],
              required_samples: int, config: MCTSConfig, log,
              ckpt_path: Optional[str] = None,
              ckpt_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Their worker_evaluate loop, with a per-question append-only checkpoint.

    A slice is hours long; on a walltime kill everything in `local` used to be
    lost.  Each searched question now appends one durable line to `ckpt_path`
    holding its outcome plus the python RNG state and eval counter AFTER it,
    so a rerun replays the accumulator, restores the RNG stream, and continues
    at the first unsearched question -- producing outputs identical to an
    uninterrupted run.
    """
    local: Dict[str, Any] = {
        "original_correct": [], "mcts_correct": [], "improved_cases": [],
        "visited_samples": 0, "path_lengths": [], "unique_layers": [],
        "best_path": [], "best_response": [], "good_paths": [], "questions": [],
    }
    t0 = time.time()
    done: set = set()
    stop = False

    if ckpt_path and os.path.exists(ckpt_path):
        meta, recs = _ckpt_read(ckpt_path, log)
        if meta is not None and ckpt_meta is not None:
            bad = {k: (meta.get(k), v) for k, v in ckpt_meta.items()
                   if meta.get(k) != v}
            if bad:
                raise SystemExit(
                    f"[ckpt] {ckpt_path} was written under a different config "
                    f"(key: ckpt_value vs now) {bad!r} -- move it aside before "
                    f"rerunning")
        last = None
        for rec in recs:
            done.add(rec["qidx"])
            last = rec
            stop, _ = _accumulate(local, rec, required_samples)
            if stop:
                break
        if last is not None:
            if "rng_state" in last:
                random.setstate(_rng_state_from_json(last["rng_state"]))
            if "n_evals" in last:
                evaluator.n_evals = int(last["n_evals"])
            log(f"  [{config.dataset}] resume: replayed {len(done)} question(s) "
                f"from {os.path.basename(ckpt_path)} -- "
                f"visited={local['visited_samples']} "
                f"kept={len(local['improved_cases'])}/{required_samples} "
                f"improved={sum(local['improved_cases'])} "
                f"evals={evaluator.n_evals}"
                + (" (slice already complete)" if stop else ""))

    ckpt_f = None
    if ckpt_path:
        fresh = (not os.path.exists(ckpt_path)
                 or os.path.getsize(ckpt_path) == 0)  # died before the header
        ckpt_f = open(ckpt_path, "a")
        if fresh and ckpt_meta is not None:
            ckpt_f.write(json.dumps({"_meta": dict(ckpt_meta)}) + "\n")
            ckpt_f.flush()
            os.fsync(ckpt_f.fileno())
    try:
        for i, sample in enumerate(samples):
            if stop:
                break
            if i in done:
                continue
            original_correct, _ = evaluator.evaluate_path(
                sample["input"], sample["correct"], evaluator.default_path,
                config.dataset)
            mcts = MCTS(
                lambda p: evaluator.evaluate_path(sample["input"], sample["correct"],
                                                  p, config.dataset)[0],
                evaluator.default_path, evaluator.num_layers, config)
            best_paths = mcts.search(original_correct)
            is_correct = len(best_paths) > 0
            best_path = (sorted(best_paths, key=lambda p: (p.length, p.unique_layers))[0]
                         if best_paths else evaluator.default_path)
            rec = {
                "qidx": i,
                "question": sample["input"],
                "kept": False,
                "original_correct": int(original_correct > 0.5),
                "mcts_correct": int(is_correct),
                "improved": float(is_correct) > original_correct,
                "best_path": best_path.layers,
                "good_paths": [p.layers for p in best_paths],
                "best_response": sample["correct"],
                "path_length": best_path.length,
                "unique_layers": best_path.unique_layers,
                "original_reward": float(original_correct),
            }
            stop, rec["kept"] = _accumulate(local, rec, required_samples)
            if ckpt_f is not None:
                rec["n_evals"] = evaluator.n_evals
                rec["rng_state"] = _rng_state_to_json(random.getstate())
                ckpt_f.write(json.dumps(rec) + "\n")
                ckpt_f.flush()
                os.fsync(ckpt_f.fileno())

            n = len(local["improved_cases"])
            if n and (i % 10 == 0 or n == required_samples):
                log(f"  [{config.dataset}] visited={local['visited_samples']} kept={n}/"
                    f"{required_samples} improved={sum(local['improved_cases'])} "
                    f"evals={evaluator.n_evals} {time.time() - t0:.0f}s")
            if stop:
                if n >= required_samples and \
                        sum(local["improved_cases"]) / n >= TARGET_ACCURACY:
                    log(f"  [{config.dataset}] reached target improved fraction "
                        f">= {TARGET_ACCURACY:.2f}")
                break
    finally:
        if ckpt_f is not None:
            ckpt_f.close()
    return local


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--datasets", default="all",
                    help="'all' or comma list of " + ",".join(DATASET_QUOTAS))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--scaffold", default="none",
                    help="immediate-answer chat scaffold (see drllm.LABEL_SCAFFOLDS); "
                    "'none' = their exact prepare_prompt behavior")
    ap.add_argument("--force_instruct", default="auto",
                    choices=["auto", "instruct", "base"],
                    help="override their get_is_instruct name heuristic")
    ap.add_argument("--num_simulations", type=int, default=50)
    ap.add_argument("--exploration_constant", type=float, default=1.8)
    ap.add_argument("--length_penalty", type=float, default=3.0)
    ap.add_argument("--random_prob", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--quota_scale", type=float, default=None,
                    help="multiply every DATASET_QUOTAS value (round, min 1) for "
                    "budget-reduced runs; recorded in the results/labels metadata")
    ap.add_argument("--quota_frac", type=float, default=None,
                    help="deprecated alias for --quota_scale")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap on source samples per slice (smoke tests)")
    ap.add_argument("--grader_timeout", type=int, default=15)
    args = ap.parse_args(argv)
    if (args.quota_scale is not None and args.quota_frac is not None
            and args.quota_scale != args.quota_frac):
        ap.error("--quota_scale and its deprecated alias --quota_frac disagree")
    quota_scale = (args.quota_scale if args.quota_scale is not None else
                   (args.quota_frac if args.quota_frac is not None else 1.0))

    log = lambda *a: print(*a, flush=True)
    os.makedirs(args.out_dir, exist_ok=True)

    from llm_depth_router.drllm import get_is_instruct, path_to_labels
    if args.force_instruct == "auto":
        is_instruct = get_is_instruct(args.model_path)
    else:
        is_instruct = args.force_instruct == "instruct"

    names = (list(DATASET_QUOTAS) if args.datasets == "all"
             else [d.strip() for d in args.datasets.split(",")])
    for d in names:
        if d not in DATASET_QUOTAS:
            ap.error(f"unknown dataset {d!r}")

    evaluator = PathEvaluator(args.model_path, args.device, is_instruct,
                              args.scaffold, args.grader_timeout)
    L = evaluator.num_layers
    log(f"[model] {args.model_path} L={L} is_instruct={is_instruct} "
        f"scaffold={args.scaffold}")

    for ds in names:
        tag = f"shard{args.shard}of{args.num_shards}"
        res_path = os.path.join(args.out_dir, f"{ds}_results.{tag}.json")
        lab_path = os.path.join(args.out_dir, f"labels.{ds}.{tag}.jsonl")
        ckpt_path = os.path.join(args.out_dir, f"ckpt.{ds}.{tag}.jsonl")
        if os.path.exists(res_path):
            log(f"[{ds}] {res_path} exists -- skipping slice")
            continue

        quota = max(1, int(round(DATASET_QUOTAS[ds] * quota_scale)))
        required = math.ceil(quota / args.num_shards)
        all_samples = prepare_data(ds, is_instruct)
        if args.limit is not None:
            all_samples = all_samples[: args.limit]
        chunk = math.ceil(len(all_samples) / args.num_shards)
        mine = all_samples[args.shard * chunk: (args.shard + 1) * chunk]
        log(f"[{ds}] {len(all_samples)} source samples, shard {args.shard}/"
            f"{args.num_shards} -> {len(mine)} candidates, quota {required}")

        # one stable seed per (seed, dataset, shard): their global random.seed(42)
        # is shard-order dependent under multiprocessing anyway; this makes each
        # shard independently reproducible (sha1, not hash(): PYTHONHASHSEED).
        import hashlib as _hashlib
        random.seed(int(_hashlib.sha1(
            f"{args.seed}|{ds}|{args.shard}".encode()).hexdigest()[:8], 16))

        config = MCTSConfig(num_simulations=args.num_simulations,
                            exploration_constant=args.exploration_constant,
                            length_penalty=args.length_penalty,
                            random_prob=args.random_prob,
                            model_name=args.model_path, dataset=ds)
        # resume key: anything that changes what the recorded outcomes MEAN
        ckpt_meta = {
            "ckpt_version": CKPT_VERSION, "model_path": args.model_path,
            "dataset": ds, "shard": args.shard, "num_shards": args.num_shards,
            "required_samples": required, "quota_scale": quota_scale,
            "num_simulations": config.num_simulations,
            "exploration_constant": config.exploration_constant,
            "length_penalty": config.length_penalty,
            "random_prob": config.random_prob, "scaffold": args.scaffold,
            "is_instruct": is_instruct, "num_layers": L, "seed": args.seed,
            "limit": args.limit, "n_candidates": len(mine),
        }
        t0 = time.time()
        local = run_slice(evaluator, mine, required, config, log,
                          ckpt_path=ckpt_path, ckpt_meta=ckpt_meta)

        n = len(local["best_path"]) or 1
        results = {
            "exp": "drllm_labels", "model_name": args.model_path, "dataset": ds,
            "num_simulations": config.num_simulations,
            "exploration_constant": config.exploration_constant,
            "length_penalty": config.length_penalty,
            "random_prob": config.random_prob,
            "skip_size": SKIP_SIZE, "repeat_size": REPEAT_SIZE,
            "repeat_count": REPEAT_COUNT,
            "scaffold": args.scaffold, "is_instruct": is_instruct,
            "num_layers": L, "seed": args.seed,
            "shard": args.shard, "num_shards": args.num_shards,
            "required_samples": required, "quota_scale": quota_scale,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "wall_s": round(time.time() - t0, 1),
            "n_evals": evaluator.n_evals,
            "original_accuracy": 100.0 * sum(local["original_correct"]) / n,
            "mcts_accuracy": 100.0 * sum(local["mcts_correct"]) / n,
            "improved_cases_accuracy": 100.0 * sum(local["improved_cases"]) / n,
            "average_path_length": (sum(local["path_lengths"]) / n
                                    if local["path_lengths"] else 0.0),
            "average_unique_layers": (sum(local["unique_layers"]) / n
                                      if local["unique_layers"] else 0.0),
            **{k: local[k] for k in ("visited_samples", "original_correct",
                                     "mcts_correct", "improved_cases",
                                     "path_lengths", "unique_layers", "best_path",
                                     "good_paths", "best_response", "questions")},
        }
        with open(res_path, "w") as f:
            json.dump(results, f, indent=2)

        n_clamped_total = 0
        with open(lab_path, "w") as f:
            for q, bp, gt, oc, mc, imp in zip(
                    local["questions"], local["best_path"], local["best_response"],
                    local["original_correct"], local["mcts_correct"],
                    local["improved_cases"]):
                labels, n_clamped = path_to_labels(bp, L)
                n_clamped_total += n_clamped
                f.write(json.dumps({
                    "question": q, "dataset": ds, "answer": gt,
                    "best_path": bp, "labels": labels,
                    "original_correct": oc, "mcts_correct": mc,
                    "improved": bool(imp),
                    "model_path": args.model_path,
                    "scaffold": args.scaffold, "is_instruct": is_instruct,
                    "quota_scale": quota_scale,
                }) + "\n")
        log(f"[{ds}] kept {len(local['best_path'])} samples "
            f"({sum(local['improved_cases'])} improved), "
            f"{n_clamped_total} clamped layer counts -> {res_path}")

    log("[done]")


if __name__ == "__main__":
    sys.exit(main())
