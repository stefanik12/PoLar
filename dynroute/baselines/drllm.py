"""Dr.LLM (Heakl et al., 2025; arXiv 2510.12773) as it ran for Table 7, few-shot configuration (Appendix D).

What it is: for every decoder layer l a small MLP router reads the incoming hidden states H^(l-1), mean-pooled
over 8 contiguous windows of the prompt, averages its logits over the windows and decides
skip (0) / execute (1) / repeat (2) that layer. Decisions are sequential: layer l sees the states produced
by the decisions of layers < l.

Pipeline (one router set per model, all 49 subjects together):
  labels     `fewshot_labels`: per fit item, among the subject's top-10 searched programs whose teacher-forced
             greedy match on THAT item is 1, the shortest (length, then distinct layers, then rank) ->
             per-layer execution counts clamped to 2. Items without a valid program are dropped.
  features   `features`: one teacher-forced forward along the labelled program, capturing every layer's
             windowed input (also for layers it then skips or repeats).
  training   `train`: focal loss (gamma 2) with effective-number class weights (beta .999) from this model's
             own label counts, AdamW lr 1e-3, wd .01, 500 warm-up steps then cosine, 25 epochs, batch 16;
             the first 10 samples are held out.
  evaluation `answer`: one routed, cache-free pass over the test prompt decides every layer; the realised
             program is then frozen for decoding (greedy, 120 tokens, cache-free).

Resolutions of the released code (Appendix D): plain arg-max over window-averaged logits (their qwen2
interpolation is a no-op), one decision per query instead of re-deciding at every decoded token, no 28-layer cap.
Needs torch + transformers (run on llmc-gpu-2). Search and evidence inputs: see `load_supervision`.
Ported from llm_depth_router/drllm.py and scripts/baselines/drllm/ (label_gen.py, features.py, train_router.py,
eval_mmlu.py).
"""
import glob
import hashlib
import json
import math
import os
from collections import Counter

import torch
from torch import nn

from ..programs import decoder_stack, run_program
from ..readout import read_answer
from ..selection import exact_match

# W windows per layer input, HIDDEN router width, SUFFIX = the instruction appended to every question
# (scripts/baselines/drllm/eval_mmlu.py appends the same text at test time)
W, HIDDEN, SUFFIX = 8, 128, "\n\nGive the final answer directly."
# label/feature prompts (their prepare_prompt + our prefill closing a forced reasoning block); NO system prompt
# and NO answer scaffold -- as it ran, the test-time decision pass instead sees the full immediate-mode prompt
# (system prompt + "The final answer is \\boxed{"), i.e. features at train and test time come from different prompts.
# scaffold -> (prefill appended after the generation prompt, extra apply_chat_template kwargs)
LABEL_PROMPT = {"r1": ("</think>\n\n", {}), "qwen3": ("", {"enable_thinking": False}),
                "qwen3_5": ("", {"enable_thinking": False}), "gemma4": ("", {}),
                "ministral3": ("[THINK][/THINK]", {}), "none": ("", {})}
# model tag -> its LABEL_PROMPT scaffold (Llama has no reasoning block to close: "none")
LABEL_SCAFFOLD = {"ds": "r1", "lm8": "none", "min3": "ministral3", "q3": "qwen3", "q35": "qwen3_5",
                  "gm26": "gemma4", "gm31": "gemma4"}


# ---- supervision from our searches (shared with polar_predictor) ------------------------------------------
def load_supervision(fit_file, search_dir, ev_dirs, id_ev_dir, D):
    """The few-shot inputs, read from the host directories that ran (llmc-gpu-2:/data/llmc-michal/PP2/out):
      fit       data/mmlu_fit.jsonl rows (49 subjects x 10 demonstrations posed as queries)
      tops      {subject: search JSON}, the top-10 programs in rank order (<search_dir>/<subject>.json)
      ev        {(item id, "S_<subject>_k<k>"): evidence row} from compare_programs --gold_evidence passes
                (field greedy_match = teacher-forced argmax equals the gold at every position)
      idev      {item id: greedy_match of the standard pass} (id_ev_dir, may be None)
    D (number of layers) is unused here; kept for a uniform signature with `validity`.
    Returns (fit, tops, ev, idev)."""
    fit = [json.loads(line) for line in open(fit_file) if line.strip()]      # skip blank lines
    tops = {}
    for f in sorted(glob.glob(os.path.join(search_dir, "*.json"))):
        j = json.load(open(f))
        tops[j["task"]] = dict(j, top=j["top"][:10])                       # keyed by subject; truncate to top-10
    ev = {}
    for d in ev_dirs + ([id_ev_dir] if id_ev_dir else []):                 # identity-evidence dir read last
        for f in sorted(glob.glob(os.path.join(d, "results.shard*.jsonl"))):
            for line in open(f):
                r = json.loads(line) if line.strip() else {}               # blank line -> empty row, filtered next
                if r.get("mode") == "gold_evidence":
                    ev.setdefault((r["id"], r["route_id"]), r)      # first row wins
    # route_id "full" or "identity" = the standard pass (both spellings accepted)
    idev = {i: bool(r["greedy_match"]) for (i, rid), r in ev.items() if rid in ("full", "identity")}
    return fit, tops, ev, idev


def validity(fit, tops, ev, idev, D):
    """Per fit item: (item row, [(k, path, valid?)] over the subject's top-10, standard pass correct?).
    Evidence rows must match the program they claim (executed length / distinct layers), else they are
    superseded evidence -- none were in the final runs. Standard-pass correctness comes from the
    top-10 evidence when the standard pass is in the top-10, else from the identity evidence pass.
    Standard-pass correctness is None when neither source has the item."""
    out = []
    for it in fit:
        s, cands, id_ok = it["pid"], [], idev.get(it["id"])                # s = subject; id_ok None if no evidence
        for k, c in enumerate(tops[s]["top"]):                             # k = rank in the subject's top-10
            p = [int(x) for x in c["path"]]
            r = ev[(it["id"], f"S_{s}_k{k}")]                              # KeyError if a pass is missing
            assert (r["n_exec"], r["n_distinct"]) == (len(p), len(set(p))), f"stale evidence {it['id']} k{k}"
            cands.append((k, p, bool(r["greedy_match"])))                  # valid = teacher-forced greedy match
            if p == list(range(D)):                                        # standard pass among the top-10
                id_ok = bool(r["greedy_match"])
        out.append((it, cands, id_ok))
    return out


# ---- labels ---------------------------------------------------------------------------------------------
def path_to_labels(path, D):
    """Execution count of every layer, clamped to 2 (the router has 3 classes).
    E.g. path [0, 1, 1, 3] with D=4 -> [1, 2, 0, 1]; returns a list of D ints in {0, 1, 2}."""
    c = Counter(path)
    return [min(c[i], 2) for i in range(D)]                                # absent layers count 0 (skip)


def labels_to_path(labels):
    """Realised program of a per-layer decision vector: layer i repeated labels[i] times, in layer order
    (e.g. [1, 2, 0, 1] -> [0, 1, 1, 3]). Inverse of path_to_labels for order-preserving paths with counts <= 2."""
    return [i for i, c in enumerate(labels) for _ in range(c)]


def fewshot_labels(fit, tops, ev, idev, D, tag):
    """Label rows in the order of the fit file (labels.mmlu_fewshot.<tag>.jsonl).
    tag: model tag (LABEL_SCAFFOLD key). Each row carries the question with SUFFIX, the chosen program
    (best_path, its top-10 rank k), its per-layer labels and the standard pass's correctness (None if unknown)."""
    rows = []
    for it, cands, id_ok in validity(fit, tops, ev, idev, D):
        # sort key of valid programs: executed length, then distinct layers, then rank k
        valid = [(len(p), len(set(p)), k, p) for k, p, v in cands if v]
        if not valid:
            continue                                     # paper-consistent "solvable only"
        *_, k, p = min(valid)                            # shortest valid program; ties -> fewer distinct, lower rank
        rows.append({"id": it["id"], "pid": it["pid"], "question": it["question"] + SUFFIX, "dataset": "mmlu_fewshot",
                     "answer": it["answer"], "best_path": p, "k": k, "labels": path_to_labels(p, D),
                     "original_correct": None if id_ok is None else int(id_ok), "scaffold": LABEL_SCAFFOLD[tag]})
    return rows


# ---- router, pooling, loss (their release, verbatim semantics) ---------------------------------------------
class RouterBlock(nn.Module):
    """Router of one layer: Linear(d, 128) -> tanh-GELU -> Linear(128, 3); maps (..., d) -> (..., 3) logits
    over skip / execute / repeat, applied row-wise (one row per window)."""

    def __init__(self, d):
        """d: hidden size of the model being routed."""
        super().__init__()
        self.linear1, self.act, self.linear2 = nn.Linear(d, HIDDEN), nn.GELU(approximate="tanh"), nn.Linear(HIDDEN, 3)

    def forward(self, x):
        """x: (..., d) -> (..., 3) logits."""
        return self.linear2(self.act(self.linear1(x)))


def make_routers(L, d):
    """One freshly initialised RouterBlock per layer: nn.ModuleList of length L over hidden size d."""
    routers = nn.ModuleList([RouterBlock(d) for _ in range(L)])
    for r in routers:                                    # xavier weights, zero biases
        nn.init.xavier_uniform_(r.linear1.weight), nn.init.zeros_(r.linear1.bias)
        nn.init.xavier_uniform_(r.linear2.weight), nn.init.zeros_(r.linear2.bias)
    return routers


def window_pool(h, w=W):
    """(T, d) -> (w, d): means of w contiguous windows of T // w tokens (the tail T mod w is dropped).
    If T < w, each token is its own window and the last one is repeated to fill w rows (fixed shape)."""
    n = min(w, h.shape[0])                               # number of real windows
    # first n * (T // n) tokens -> (n, T // n, d) -> mean over the tokens of each window -> (n, d)
    m = h[:n * (h.shape[0] // n)].reshape(n, h.shape[0] // n, -1).mean(dim=1)
    return torch.cat([m, m[-1:].expand(w - n, -1)]) if n < w else m        # pad by repeating the last window


def focal_loss(logits, target, alpha, gamma=2.0):
    """Class-weighted focal loss, mean over rows: -alpha[y] * (1 - p_y)^gamma * log p_y.
    logits: (N, 3); target: (N,) class ids; alpha: (3,) class weights (`class_weights`)."""
    logp = torch.log_softmax(logits, -1)                 # (N, 3)
    idx = torch.arange(target.numel(), device=target.device)
    pt, logpt = logp.exp()[idx, target], logp[idx, target]                 # (N,) prob / log-prob of the target
    return (-alpha[target] * (1 - pt) ** gamma * logpt).mean()


def class_weights(counts, beta=.999):
    """Effective-number weights (Cui et al.), from this model's own label counts (zero counts -> 1).
    counts: per-class label counts [n_skip, n_execute, n_repeat]; returns a (3,) float tensor
    w_c proportional to (1 - beta) / (1 - beta^n_c), normalised to sum to the number of classes."""
    n = torch.tensor([max(1, int(c)) for c in counts], dtype=torch.float32)
    w = 1.0 / ((1 - beta ** n) / (1 - beta))             # 1 / effective number of samples per class
    return w / w.sum() * len(w)


# ---- forced / routed layer loop ------------------------------------------------------------------------
class Driver:
    """Within `with Driver(model, counts=...)` (teacher-forced) or `Driver(model, routers=...)` (routed),
    one cache-free batch-1 forward executes layer l counts[l] / argmax-router times and records every
    layer's pooled input (features) and decision.
    features[l]: (W, d) fp16 CPU tensor of layer l's input; decisions[l]: int in {0, 1, 2} (routed mode only).
    Works by shadowing each layer's forward with an instance attribute; the model's own forward still calls
    every layer once in order, and the shim runs it 0, 1 or 2 times."""

    def __init__(self, model, counts=None, routers=None):
        """counts: D per-layer execution counts (teacher-forced), or routers: D RouterBlocks (routed)."""
        self.layers, self.counts, self.routers = list(decoder_stack(model).layers), counts, routers
        self.features, self.decisions = [None] * len(self.layers), [None] * len(self.layers)

    def shim(self, l, orig):
        """Replacement forward of layer l around its original bound forward `orig`."""
        def forward(hidden_states, *args, **kw):
            """hidden_states: (1, T, d) input H^(l-1); returns the state after n applications of layer l
            (n = 0 passes the input through unchanged)."""
            wm = window_pool(hidden_states[0])                             # batch row 0: (T, d) -> (W, d)
            self.features[l] = wm.detach().to(torch.float16).cpu()
            if self.routers is None:
                n = self.counts[l]                                         # teacher-forced execution count
            else:
                p = next(self.routers[l].parameters())                     # router's device and dtype
                # (W, d) -> (W, 3) logits -> mean over windows (3,) -> arg-max = execution count 0/1/2
                n = self.decisions[l] = int(self.routers[l](wm.detach().to(p.device, p.dtype)).mean(0).argmax())
            for _ in range(n):
                hidden_states = orig(hidden_states, *args, **kw)
            return hidden_states
        return forward

    def __enter__(self):
        """Install the shim on every layer instance (shadows the class's forward)."""
        for l, layer in enumerate(self.layers):
            layer.forward = self.shim(l, layer.forward)
        return self

    def __exit__(self, *exc):
        """Remove the shims; exceptions propagate (returns False)."""
        for layer in self.layers:
            del layer.forward                            # back to the class's forward
        return False


def label_prompt(tok, question, scaffold):
    """Label/feature prompt text: chat template over a single user turn (no system prompt), generation prompt
    added, then the scaffold's prefill (LABEL_PROMPT)."""
    prefill, kw = LABEL_PROMPT[scaffold]
    return tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                   add_generation_prompt=True, **kw) + prefill


def features(model, tok, rows):
    """(X [n, L, 8, d] fp16, Y [n, L] int8, datasets) for label rows; duplicate questions keep the first."""
    seen, X, Y, ds = set(), [], [], []
    for r in rows:
        h = hashlib.sha1(r["question"].encode()).hexdigest()               # dedup key: question text
        if h in seen:
            continue
        seen.add(h)
        ids = tok(label_prompt(tok, r["question"], r["scaffold"]), return_tensors="pt").input_ids.to(model.device)
        # teacher-forced: every layer runs labels[l] times, so later layers see the labelled program's states
        with torch.no_grad(), Driver(model, counts=r["labels"]) as drv:
            model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
        X.append(torch.stack(drv.features))                                # L x (8, d) -> (L, 8, d)
        Y.append(torch.tensor(r["labels"], dtype=torch.int8))
        ds.append(r["dataset"])
    return torch.stack(X), torch.stack(Y), ds


# ---- training --------------------------------------------------------------------------------------------
def train(X, Y, datasets, epochs=25, batch_size=16, lr=1e-3, weight_decay=.01, warmup=500, gamma=2.0,
          beta=.999, seed=42, device="cuda"):
    """Routers trained on cached features (gradient-equivalent to their bs 1 x accumulation 16).
    As it ran: 257-430 training samples -> 425-675 steps, so DeepSeek/Llama/Ministral never leave warm-up
    (peak lr not reached) and the cosine phase is short for the others.
    X: (n, L, 8, d), Y: (n, L), datasets: n dataset names (from `features`).
    Returns (routers, {n_train, n_eval, class_counts}); the held-out samples are only counted, not scored here."""
    torch.manual_seed(seed)                              # router initialisation
    per, tr, held = Counter(), [], []
    for i, d in enumerate(datasets):                     # first 10 samples of each dataset slice held out
        (held if per[d] < 10 else tr).append(i)
        per[d] += 1
    Xtr, Ytr = X[tr], Y[tr].long()
    L, d = X.shape[1], X.shape[3]                        # layers, hidden size
    counts = [int((Ytr == c).sum()) for c in range(3)]   # training label counts per class (skip, execute, repeat)
    alpha = class_weights(counts, beta).to(device)
    routers = make_routers(L, d).to(device).float()
    opt = torch.optim.AdamW(routers.parameters(), lr=lr, weight_decay=weight_decay)
    total = max(1, math.ceil(len(tr) / batch_size) * epochs)               # optimiser steps in the whole run
    # lr factor: linear warm-up s / warmup, then cosine decay from 1 to 0 over the remaining total - warmup steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / max(1, warmup) if s < warmup else
                                              .5 * (1 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total - warmup)))))
    g = torch.Generator().manual_seed(seed)              # shuffling generator, separate from the init seed
    for _ in range(epochs):
        routers.train()
        perm = torch.randperm(len(tr), generator=g)
        for s in range(0, len(perm), batch_size):        # last batch may be smaller
            xb, yb = Xtr[perm[s:s + batch_size]].to(device).float(), Ytr[perm[s:s + batch_size]].to(device)
            # per layer l: xb[:, l] (B, 8, d) -> router (B, 8, 3) -> mean over windows (B, 3); stacked (B, L, 3)
            logits = torch.stack([routers[l](xb[:, l]).mean(dim=1) for l in range(L)], dim=1)
            # every (sample, layer) pair is one classification: (B * L, 3) logits vs (B * L,) labels
            loss = focal_loss(logits.float().view(-1, 3), yb.view(-1), alpha, gamma)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(), sched.step()
    return routers, {"n_train": len(tr), "n_eval": len(held), "class_counts": counts}


# ---- evaluation ------------------------------------------------------------------------------------------
def answer(model, tok, routers, prompt, gt, max_new_tokens=120):
    """One test query on the immediate-mode prompt (prompts.render with the model's system prompt).
    As it ran: GREEDY decoding (the driver passed no sampling flags), while Direct uses card sampling.
    Returns the row fields: answer, gt, decisions (per-layer 0/1/2), correct, and ans_conf when an answer exists."""
    ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)
    mask = torch.ones_like(ids)
    with torch.no_grad(), Driver(model, routers=routers) as drv:
        model(input_ids=ids, attention_mask=mask, use_cache=False)        # routed decision pass over the prompt
    path = labels_to_path(drv.decisions)                                   # realised program, frozen for decoding
    with torch.no_grad(), run_program(model, path):
        out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                             pad_token_id=tok.pad_token_id, use_cache=False, do_sample=False)
        # keep_all: full-logit scoring pass, as eval_mmlu.py's ans_conf block computed it
        ans, c = read_answer(model, tok, out, ids.shape[1], keep_all=True)   # Eq. 2 under the routed program
    row = {"answer": ans, "gt": gt, "decisions": drv.decisions, "correct": exact_match(ans, gt)}
    if c is not None:                                                      # no confidence for an empty answer
        row["ans_conf"] = round(c, 6)
    return row
