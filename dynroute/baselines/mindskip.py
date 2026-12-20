"""MindSkip / Router-Tuning (He et al., 2025; arXiv 2410.13184) as it ran for Table 7 (Appendix D).

What it is: a bias-free linear router per routed layer reads the mean over the sequence of the layer's
pre-attention-normed input and switches that layer's ATTENTION sub-layer on (score >= .5) or off; the MLP
always runs. Routed layers = the deepest floor(N/2) layers except the last (layers N-K-1 .. N-2).
Routers are zero-initialised (score .5 -> on), so an untrained router is the standard pass.

Pipeline (one router set per model):
  calibration   transfer: the first 5,000 rows of the official Llama-Pro SFT mix (Router-Tuning repo,
                data/mixed/data.jsonl.zip, seed-233 shuffle by the authors) = data/calib_mixed5000.jsonl;
                few-shot: our 490 fit items (`fewshot_calibration`)
  training      `train`: CE on assistant tokens + lambda * sum_layers relu(capacity - .5), straight-through
                threshold, routers only; lambda in {.001, .01, .1}
  selection     `select`: validation capacity in [.4, .6] -> lowest validation CE; else closest to .5
  evaluation    `answer`: one cache-free prompt pass decides the mask, the mask is frozen, generation runs
                cache-free; "realized capacity" (Table 7) = mean over test queries of the share of routed
                attention sub-layers left ON in that prompt pass.

As it ran (departures from the paper / Appendix D are marked "as it ran" below and in README.md).
Hooks only: the model's own forward is untouched, so this composes with dynroute.programs.run_program.
Needs torch + transformers (run on llmc-gpu-2).
Ported from llm_depth_router/mindskip.py and scripts/baselines/ (train_mindskip.py, mindskip_data.py,
eval_mindskip.py).
"""
import math
import random

import torch
from torch import nn

from ..programs import decoder_stack, n_layers
from ..readout import read_answer
from ..selection import exact_match

LAMBDAS = (.001, .01, .1)                                # capacity-loss weights swept per model
# global_bs = micro-batch 1 x 64 accumulation; val_samples = last rows of the calibration set used for selection;
# max_samples = calibration rows used at most; threshold = router score at which the attention sub-layer is ON
HYPERS = dict(lr=1e-5, weight_decay=0.0, warmup_ratio=.03, epochs=1, global_bs=64, seqlen=2048,
              threshold=.5, max_grad_norm=1.0, seed=42, val_samples=100, max_samples=5000)
# as it ran, few-shot: epochs=10, val_samples=50 (440 train rows -> 69 updates, not the paper's ~77)
FEWSHOT = dict(epochs=10, val_samples=50)


# ---- calibration data ------------------------------------------------------------------------------
def fewshot_calibration(fit_rows, seed=233):
    """One sample per fit item: user = the fit question verbatim (its 9 demonstrations included),
    assistant = the gold option text; shuffled so the 50-row validation tail mixes subjects.
    Returns [{dataset: subject, id, messages: [user, assistant]}] in the shuffled order."""
    rows = [{"dataset": r["pid"], "id": r["id"], "messages": [{"role": "user", "content": r["question"]},
                                                              {"role": "assistant", "content": str(r["answer"])}]}
            for r in fit_rows]
    random.Random(seed).shuffle(rows)
    return rows


def encode(messages, tok, seqlen):
    """Official Router-Tuning encoding: literal '<|user|>\\n...<|assistant|>\\n...' text (NOT the model's chat
    template) with EOS after each assistant turn; loss only on assistant tokens. None if nothing to learn.
    Returns (ids, labels), both (1, T) with T <= seqlen; labels = ids with every non-assistant token set to -100."""
    def concat(msgs):
        """Text of msgs: per message '<|role|>\\n' + stripped content (+ EOS for the assistant) + '\\n'."""
        return "".join(f"<|{m['role']}|>\n" + m["content"].strip() + (tok.eos_token if m["role"] == "assistant" else "")
                       + "\n" for m in msgs)
    enc = lambda s: tok(s, return_tensors="pt", max_length=seqlen, truncation=True).input_ids   # (1, <= seqlen)
    ids = enc(concat(messages).strip())                  # full conversation; strip drops the final newline
    labels = ids.clone()
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            # token span of message i = [length of the prefix before it, length of the prefix through it)
            start = 0 if i == 0 else enc(concat(messages[:i])).shape[1]
            nxt = i < len(messages) - 1 and messages[i + 1]["role"] == "assistant"
            # the following '<|assistant|>\n' header is masked with the user turn (it is not predicted)
            end = enc(concat(messages[:i + 1]) + ("<|assistant|>\n" if nxt else "")).shape[1]
            labels[:, start:end] = -100
            if end >= seqlen:                            # the rest was truncated away
                break
    return None if (labels != -100).sum() == 0 else (ids, labels)          # None: no assistant token survived


# ---- routers -----------------------------------------------------------------------------------------
class _STE(torch.autograd.Function):
    """Straight-through threshold. Forward: hard (x >= 0); backward: identity."""
    @staticmethod
    def forward(ctx, x):
        """x: (B, 1) score - threshold -> {0., 1.} mask in x's dtype."""
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        """Pass the gradient through the step unchanged."""
        return g


class Gate(nn.Module):
    """Router of one layer + its mask state (attached as layer.mindskip_gate).
    State: frozen (B, 1) pinned mask or None; mask (B, 1) mask of the last forward (detached);
    active: the mask for the duration of one layer forward; loss: this layer's capacity term (train mode)."""

    def __init__(self, hidden, threshold=.5):
        """hidden: the model's hidden size; threshold: router score at or above which attention stays ON."""
        super().__init__()
        self.router = nn.Linear(hidden, 1, bias=False, dtype=torch.float32)  # fp32 whatever the model dtype
        nn.init.zeros_(self.router.weight)               # score = sigmoid(0) = .5 >= threshold -> ON (dense start)
        self.threshold, self.frozen, self.mask, self.active, self.loss = threshold, None, None, None, None

    def decide(self, normed):
        """normed: (B, S, H) pre-attention-normed layer input -> mask (B, 1) in {0., 1.}.
        One decision per sequence: the router reads the mean over the S positions."""
        score = torch.sigmoid(self.router(normed.float().mean(dim=1)))           # (B, 1)
        if self.frozen is not None:
            mask = self.frozen                           # generation: the prompt pass's mask
        elif self.training:
            mask = _STE.apply(score - self.threshold)    # hard forward, gradient through the score
        else:
            mask = (score >= self.threshold).to(score.dtype)
        self.mask = mask.detach()
        # per-layer capacity term relu(mean(M) - .5); summed over layers and scaled by lambda in `train`
        self.loss = torch.relu(mask.float().mean() - .5) if self.training and self.frozen is None else None
        return mask


def routed_layers(N):
    """Indices of the gated layers of an N-layer model: N-K-1 .. N-2 with K = floor(N/2) (e.g. N=28 -> 13..26)."""
    K = N // 2
    return list(range(N - K - 1, N - 1))


def attach(model, threshold=.5):
    """Attach zero-initialised gates; returns {layer index: Gate}. detach(model, gates) removes them.
    The gated branch: the token mixer's output (self_attn, or linear_attn on Qwen3.5's linear layers);
    on Gemma-4 the post-attention-normed branch (post_attention_layernorm output), as specified.
    Three hooks per routed layer: a pre-hook on the layer computes the mask from input_layernorm(layer input),
    a forward hook on the branch module multiplies its output by the mask, a post-hook on the layer clears it."""
    stack = decoder_stack(model)
    gemma = "gemma4" in str(getattr(stack.config, "model_type", ""))
    gates, handles = {}, []
    for i in routed_layers(len(stack.layers)):
        layer = stack.layers[i]
        g = Gate(stack.config.hidden_size, threshold).to(next(layer.parameters()).device)
        layer.mindskip_gate, gates[i] = g, g             # registered submodule: train()/eval() reach the gate
        # Gemma-4: gate after post_attention_layernorm (RMSNorm is scale-invariant, so a gate before it would
        # be normalised away); others: self_attn, or linear_attn on layers that have no self_attn (Qwen3.5)
        branch = layer.post_attention_layernorm if gemma else getattr(layer, "self_attn", None) or layer.linear_attn

        def pre(mod, args, kw, g=g, norm=layer.input_layernorm):          # defaults bind this layer's g / norm
            """Layer pre-hook: decide the mask from the normed layer input (B, S, H)."""
            # build the router graph only while the router itself is being trained
            with torch.set_grad_enabled(torch.is_grad_enabled() and g.router.weight.requires_grad):
                g.active = g.decide(norm(args[0] if args else kw["hidden_states"]))

        def gate(mod, args, kw, out, g=g):
            """Branch forward hook: scale the branch output (B, S, H) by the mask (B, 1) -> (B, 1, 1)."""
            if g.active is None:                         # branch called outside this layer's forward: untouched
                return None
            if isinstance(out, tuple):                   # attention modules return (output, weights, ...)
                return (out[0] * g.active.unsqueeze(-1).to(out[0].dtype),) + tuple(out[1:])
            return out * g.active.unsqueeze(-1).to(out.dtype)

        def post(mod, args, kw, out, g=g):
            """Layer forward hook: clear the mask once the layer has run."""
            g.active = None
        handles += [layer.register_forward_pre_hook(pre, with_kwargs=True),
                    branch.register_forward_hook(gate, with_kwargs=True),
                    layer.register_forward_hook(post, with_kwargs=True)]
    model._mindskip_handles = handles
    return gates


def detach(model, gates):
    """Remove every hook and gate module that `attach` added."""
    for h in model._mindskip_handles:
        h.remove()
    for i in gates:
        delattr(decoder_stack(model).layers[i], "mindskip_gate")


def capacity(gates):
    """Share of routed attention sub-layers ON in the last forward (batch row 0)."""
    return sum(float(g.mask[0, 0]) for g in gates.values()) / len(gates)


def state(gates, model):
    """routers.pt format of the runs (loadable with load, and by llm_depth_router.mindskip)."""
    mt = model.config.model_type.replace("_text", "")   # gemma4_text / qwen3_5_text -> family name
    return {"meta": {"family": {"mistral3": "ministral3"}.get(mt, mt), "n_layers": n_layers(model),
                     "layer_indices": list(gates), "threshold": .5, "format": "mindskip.v1"},
            "routers": {str(i): {"weight": g.router.weight.detach().cpu().clone()} for i, g in gates.items()}}


def load(gates, path):
    """Copy router weights from a routers.pt file (`state` format) into attached gates, in place."""
    with torch.no_grad():
        for i, r in torch.load(path, map_location="cpu", weights_only=True)["routers"].items():
            gates[int(i)].router.weight.copy_(r["weight"])             # keys are layer indices as strings


# ---- training ----------------------------------------------------------------------------------------
def train(model, tok, rows, lam, gradient_checkpointing=False, **over):
    """Train the routers of `model` (all base weights frozen). Returns (gates, val report).
    rows: messages-format calibration rows; the last `val_samples` are the validation split.
    As it ran: transfer routers of ALL models were trained with gradient_checkpointing=True (mdx sweep and the
    Gemma relocation); under transformers 5.15.1 checkpointing the capacity term is computed in a no-grad
    first forward, so lambda acts only partly. Few-shot routers ran without it.
    lam: capacity-loss weight; over: HYPERS overrides (e.g. **FEWSHOT). The report holds lambda, the number of
    validation rows, mean validation CE, mean validation capacity and the number of optimiser updates."""
    h = {**HYPERS, **over}
    random.seed(h["seed"])
    torch.manual_seed(h["seed"])                                   # (the runs seeded before loading the model)
    rows = rows[:h["max_samples"]]
    train_rows, val_rows = rows[:-h["val_samples"]], rows[-h["val_samples"]:]
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    gates = attach(model, h["threshold"])
    params = [g.router.weight for g in gates.values()]             # the only trainable tensors
    for p in params:
        p.requires_grad_(True)
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
    accum = h["global_bs"]                                          # micro-batch 1, accumulated to 64
    total = math.ceil(len(train_rows) * h["epochs"] / accum)        # counts rows that encode() later drops
    opt = torch.optim.AdamW(params, lr=h["lr"], weight_decay=h["weight_decay"])
    from transformers import get_cosine_schedule_with_warmup
    sched = get_cosine_schedule_with_warmup(opt, int(h["warmup_ratio"] * total), total)   # 3% linear warm-up
    # mean CE over the assistant tokens (labels -100 elsewhere; the model shifts labels internally)
    ce_of = lambda ids, lab: model(input_ids=ids.to(model.device), attention_mask=torch.ones_like(ids).to(model.device),
                                   labels=lab.to(model.device), use_cache=False).loss
    model.train()                                                   # train mode: STE masks + capacity terms
    micro = updates = 0
    opt.zero_grad(set_to_none=True)
    for _ in range(h["epochs"]):
        for row in train_rows:
            enc = encode(row["messages"], tok, h["seqlen"])
            if enc is None:
                continue
            ce = ce_of(*enc)
            mod = [g.loss for g in gates.values() if g.loss is not None]  # per-layer relu(capacity - .5) terms
            # CE + lambda * sum over layers (sum seeded with the first tensor); no terms -> CE alone
            loss = ce.float() + (lam * sum(mod[1:], mod[0]).to(ce.device) if mod else ce.new_zeros(()))
            (loss / accum).backward()                               # mean over the accumulation window
            micro += 1
            if micro % accum == 0:
                torch.nn.utils.clip_grad_norm_(params, h["max_grad_norm"])
                opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
                updates += 1
    if micro % accum:                                               # trailing partial window (no scheduler step)
        torch.nn.utils.clip_grad_norm_(params, h["max_grad_norm"])
        opt.step(), opt.zero_grad(set_to_none=True)
        updates += 1
    model.eval()                                                    # validation: hard threshold
    ces, caps = [], []
    with torch.no_grad():
        for row in val_rows:
            enc = encode(row["messages"], tok, h["seqlen"])
            if enc is not None:
                ces.append(float(ce_of(*enc)))
                caps.append(capacity(gates))                        # share ON in this row's forward
    report = {"lambda": lam, "val_samples": len(ces), "val_ce": round(sum(ces) / len(ces), 5),
              "realized_capacity": round(sum(caps) / len(caps), 4), "updates": updates}
    return gates, report


def select(reports):
    """Frozen selection rule: among runs with validation capacity in [.4, .6], the lowest validation CE;
    if none is in the band, the run closest to .5 (as it ran; the paper states only the band rule).
    Transfer picked lambda=.1 for all five small models (DeepSeek by the fallback, capacity .653);
    few-shot: .1 except Qwen3 .01, Qwen3.5/Gemma-31B by the fallback (.618/.855), Gemma-26B .001 (never evaluated).
    reports: the `train` reports of one model's lambda sweep; returns the selected report."""
    # in-band runs key 0 (beat every out-of-band run), out-of-band runs key |capacity - .5|; ties -> lower val CE
    key = lambda r: (0 if .4 <= r["realized_capacity"] <= .6 else abs(r["realized_capacity"] - .5), r["val_ce"])
    return min(reports, key=key)


# ---- evaluation (frozen-mask MMLU arm) -------------------------------------------------------------------
def answer(model, tok, gates, prompt, gt, sampling, max_new_tokens=120):
    """One test query (immediate-mode prompt from prompts.render, card sampling from models.MODELS).
    Returns the row fields: answer, correct, ans_conf, skip_layers, mindskip_capacity.
    Expects the model in eval mode (hard threshold); `sampling` = the card's generate() sampling kwargs."""
    ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)
    mask = torch.ones_like(ids)
    with torch.no_grad():
        model(input_ids=ids, attention_mask=mask, use_cache=False)  # the routing decision
        for g in gates.values():
            g.frozen = g.mask.clone()                               # pin the prompt-pass mask for generation
        out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                             pad_token_id=tok.pad_token_id, use_cache=False, do_sample=True, **sampling)
    ans, c = read_answer(model, tok, out, ids.shape[1])            # Eq. 2 confidence, mask still frozen
    row = {"answer": ans, "gt": gt, "correct": exact_match(ans, gt),
           "skip_layers": [i for i, g in gates.items() if float(g.frozen[0, 0]) == 0.0],   # attention gated OFF
           "mindskip_capacity": round(capacity(gates), 4)}         # g.mask equals the frozen prompt-pass mask
    if c is not None:                                               # no confidence for an empty answer
        row["ans_conf"] = round(c, 6)
    for g in gates.values():
        g.frozen = None                                             # unpin for the next query
    return row
