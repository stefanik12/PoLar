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

W, HIDDEN, SUFFIX = 8, 128, "\n\nGive the final answer directly."
# label/feature prompts (their prepare_prompt + our prefill closing a forced reasoning block); NO system prompt
# and NO answer scaffold -- as it ran, the test-time decision pass instead sees the full immediate-mode prompt
# (system prompt + "The final answer is \\boxed{"), i.e. features at train and test time come from different prompts.
LABEL_PROMPT = {"r1": ("</think>\n\n", {}), "qwen3": ("", {"enable_thinking": False}),
                "qwen3_5": ("", {"enable_thinking": False}), "gemma4": ("", {}),
                "ministral3": ("[THINK][/THINK]", {}), "none": ("", {})}
LABEL_SCAFFOLD = {"ds": "r1", "lm8": "none", "min3": "ministral3", "q3": "qwen3", "q35": "qwen3_5",
                  "gm26": "gemma4", "gm31": "gemma4"}


# ---- supervision from our searches (shared with polar_predictor) ------------------------------------------
def load_supervision(fit_file, search_dir, ev_dirs, id_ev_dir, D):
    """The few-shot inputs, read from the host directories that ran (llmc-gpu-2:/data/llmc-michal/PP2/out):
      fit       data/mmlu_fit.jsonl rows (49 subjects x 10 demonstrations posed as queries)
      tops      {subject: search JSON}, the top-10 programs in rank order (<search_dir>/<subject>.json)
      ev        {(item id, "S_<subject>_k<k>"): evidence row} from compare_programs --gold_evidence passes
                (field greedy_match = teacher-forced argmax equals the gold at every position)
      idev      {item id: greedy_match of the standard pass} (id_ev_dir, may be None)"""
    fit = [json.loads(line) for line in open(fit_file) if line.strip()]
    tops = {}
    for f in sorted(glob.glob(os.path.join(search_dir, "*.json"))):
        j = json.load(open(f))
        tops[j["task"]] = dict(j, top=j["top"][:10])
    ev = {}
    for d in ev_dirs + ([id_ev_dir] if id_ev_dir else []):
        for f in sorted(glob.glob(os.path.join(d, "results.shard*.jsonl"))):
            for line in open(f):
                r = json.loads(line) if line.strip() else {}
                if r.get("mode") == "gold_evidence":
                    ev.setdefault((r["id"], r["route_id"]), r)      # first row wins
    idev = {i: bool(r["greedy_match"]) for (i, rid), r in ev.items() if rid in ("full", "identity")}
    return fit, tops, ev, idev


def validity(fit, tops, ev, idev, D):
    """Per fit item: (item row, [(k, path, valid?)] over the subject's top-10, standard pass correct?).
    Evidence rows must match the program they claim (executed length / distinct layers), else they are
    superseded evidence -- none were in the final runs. Standard-pass correctness comes from the
    top-10 evidence when the standard pass is in the top-10, else from the identity evidence pass."""
    out = []
    for it in fit:
        s, cands, id_ok = it["pid"], [], idev.get(it["id"])
        for k, c in enumerate(tops[s]["top"]):
            p = [int(x) for x in c["path"]]
            r = ev[(it["id"], f"S_{s}_k{k}")]
            assert (r["n_exec"], r["n_distinct"]) == (len(p), len(set(p))), f"stale evidence {it['id']} k{k}"
            cands.append((k, p, bool(r["greedy_match"])))
            if p == list(range(D)):
                id_ok = bool(r["greedy_match"])
        out.append((it, cands, id_ok))
    return out


# ---- labels ---------------------------------------------------------------------------------------------
def path_to_labels(path, D):
    """Execution count of every layer, clamped to 2 (the router has 3 classes)."""
    c = Counter(path)
    return [min(c[i], 2) for i in range(D)]


def labels_to_path(labels):
    return [i for i, c in enumerate(labels) for _ in range(c)]


def fewshot_labels(fit, tops, ev, idev, D, tag):
    """Label rows in the order of the fit file (labels.mmlu_fewshot.<tag>.jsonl)."""
    rows = []
    for it, cands, id_ok in validity(fit, tops, ev, idev, D):
        valid = [(len(p), len(set(p)), k, p) for k, p, v in cands if v]
        if not valid:
            continue                                     # paper-consistent "solvable only"
        *_, k, p = min(valid)
        rows.append({"id": it["id"], "pid": it["pid"], "question": it["question"] + SUFFIX, "dataset": "mmlu_fewshot",
                     "answer": it["answer"], "best_path": p, "k": k, "labels": path_to_labels(p, D),
                     "original_correct": None if id_ok is None else int(id_ok), "scaffold": LABEL_SCAFFOLD[tag]})
    return rows


# ---- router, pooling, loss (their release, verbatim semantics) ---------------------------------------------
class RouterBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.linear1, self.act, self.linear2 = nn.Linear(d, HIDDEN), nn.GELU(approximate="tanh"), nn.Linear(HIDDEN, 3)

    def forward(self, x):
        return self.linear2(self.act(self.linear1(x)))


def make_routers(L, d):
    routers = nn.ModuleList([RouterBlock(d) for _ in range(L)])
    for r in routers:                                    # xavier weights, zero biases
        nn.init.xavier_uniform_(r.linear1.weight), nn.init.zeros_(r.linear1.bias)
        nn.init.xavier_uniform_(r.linear2.weight), nn.init.zeros_(r.linear2.bias)
    return routers


def window_pool(h, w=W):
    """(T, d) -> (w, d): means of w contiguous windows of T // w tokens (the tail T mod w is dropped)."""
    n = min(w, h.shape[0])
    m = h[:n * (h.shape[0] // n)].reshape(n, h.shape[0] // n, -1).mean(dim=1)
    return torch.cat([m, m[-1:].expand(w - n, -1)]) if n < w else m


def focal_loss(logits, target, alpha, gamma=2.0):
    logp = torch.log_softmax(logits, -1)
    idx = torch.arange(target.numel(), device=target.device)
    pt, logpt = logp.exp()[idx, target], logp[idx, target]
    return (-alpha[target] * (1 - pt) ** gamma * logpt).mean()


def class_weights(counts, beta=.999):
    """Effective-number weights (Cui et al.), from this model's own label counts (zero counts -> 1)."""
    n = torch.tensor([max(1, int(c)) for c in counts], dtype=torch.float32)
    w = 1.0 / ((1 - beta ** n) / (1 - beta))
    return w / w.sum() * len(w)


# ---- forced / routed layer loop ------------------------------------------------------------------------
class Driver:
    """Within `with Driver(model, counts=...)` (teacher-forced) or `Driver(model, routers=...)` (routed),
    one cache-free batch-1 forward executes layer l counts[l] / argmax-router times and records every
    layer's pooled input (features) and decision."""

    def __init__(self, model, counts=None, routers=None):
        self.layers, self.counts, self.routers = list(decoder_stack(model).layers), counts, routers
        self.features, self.decisions = [None] * len(self.layers), [None] * len(self.layers)

    def shim(self, l, orig):
        def forward(hidden_states, *args, **kw):
            wm = window_pool(hidden_states[0])
            self.features[l] = wm.detach().to(torch.float16).cpu()
            if self.routers is None:
                n = self.counts[l]
            else:
                p = next(self.routers[l].parameters())
                n = self.decisions[l] = int(self.routers[l](wm.detach().to(p.device, p.dtype)).mean(0).argmax())
            for _ in range(n):
                hidden_states = orig(hidden_states, *args, **kw)
            return hidden_states
        return forward

    def __enter__(self):
        for l, layer in enumerate(self.layers):
            layer.forward = self.shim(l, layer.forward)
        return self

    def __exit__(self, *exc):
        for layer in self.layers:
            del layer.forward                            # back to the class's forward
        return False


def label_prompt(tok, question, scaffold):
    prefill, kw = LABEL_PROMPT[scaffold]
    return tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                   add_generation_prompt=True, **kw) + prefill


def features(model, tok, rows):
    """(X [n, L, 8, d] fp16, Y [n, L] int8, datasets) for label rows; duplicate questions keep the first."""
    seen, X, Y, ds = set(), [], [], []
    for r in rows:
        h = hashlib.sha1(r["question"].encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        ids = tok(label_prompt(tok, r["question"], r["scaffold"]), return_tensors="pt").input_ids.to(model.device)
        with torch.no_grad(), Driver(model, counts=r["labels"]) as drv:
            model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
        X.append(torch.stack(drv.features))
        Y.append(torch.tensor(r["labels"], dtype=torch.int8))
        ds.append(r["dataset"])
    return torch.stack(X), torch.stack(Y), ds


# ---- training --------------------------------------------------------------------------------------------
def train(X, Y, datasets, epochs=25, batch_size=16, lr=1e-3, weight_decay=.01, warmup=500, gamma=2.0,
          beta=.999, seed=42, device="cuda"):
    """Routers trained on cached features (gradient-equivalent to their bs 1 x accumulation 16).
    As it ran: 257-430 training samples -> 425-675 steps, so DeepSeek/Llama/Ministral never leave warm-up
    (peak lr not reached) and the cosine phase is short for the others."""
    torch.manual_seed(seed)
    per, tr, held = Counter(), [], []
    for i, d in enumerate(datasets):                     # first 10 samples of each dataset slice held out
        (held if per[d] < 10 else tr).append(i)
        per[d] += 1
    Xtr, Ytr = X[tr], Y[tr].long()
    L, d = X.shape[1], X.shape[3]
    counts = [int((Ytr == c).sum()) for c in range(3)]
    alpha = class_weights(counts, beta).to(device)
    routers = make_routers(L, d).to(device).float()
    opt = torch.optim.AdamW(routers.parameters(), lr=lr, weight_decay=weight_decay)
    total = max(1, math.ceil(len(tr) / batch_size) * epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / max(1, warmup) if s < warmup else
                                              .5 * (1 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total - warmup)))))
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        routers.train()
        perm = torch.randperm(len(tr), generator=g)
        for s in range(0, len(perm), batch_size):
            xb, yb = Xtr[perm[s:s + batch_size]].to(device).float(), Ytr[perm[s:s + batch_size]].to(device)
            logits = torch.stack([routers[l](xb[:, l]).mean(dim=1) for l in range(L)], dim=1)
            loss = focal_loss(logits.float().view(-1, 3), yb.view(-1), alpha, gamma)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(), sched.step()
    return routers, {"n_train": len(tr), "n_eval": len(held), "class_counts": counts}


# ---- evaluation ------------------------------------------------------------------------------------------
def answer(model, tok, routers, prompt, gt, max_new_tokens=120):
    """One test query on the immediate-mode prompt (prompts.render with the model's system prompt).
    As it ran: GREEDY decoding (the driver passed no sampling flags), while Direct uses card sampling."""
    ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)
    mask = torch.ones_like(ids)
    with torch.no_grad(), Driver(model, routers=routers) as drv:
        model(input_ids=ids, attention_mask=mask, use_cache=False)
    path = labels_to_path(drv.decisions)
    with torch.no_grad(), run_program(model, path):
        out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                             pad_token_id=tok.pad_token_id, use_cache=False, do_sample=False)
        ans, c = read_answer(model, tok, out, ids.shape[1], keep_all=True)   # Eq. 2 under the routed program
    row = {"answer": ans, "gt": gt, "decisions": drv.decisions, "correct": exact_match(ans, gt)}
    if c is not None:
        row["ans_conf"] = round(c, 6)
    return row
