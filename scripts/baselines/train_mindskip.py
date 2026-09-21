#!/usr/bin/env python3
"""Router-only MindSkip / Router-Tuning training (arXiv 2410.13184).

Objective:  CE(assistant tokens)  +  lambda * sum_layers relu(mean(M) - 0.5)

Frozen hypers (official scripts/finetune_router_tuning.sh + paper):
  AdamW lr 1e-5, weight decay 0, cosine schedule, 3% warmup, 1 epoch,
  per-device batch 1 with gradient accumulation to a global batch of 64,
  max_seq_length 2048, bf16 weights, use_cache=False, grad-norm clip 1.0
  (HF Trainer default the official run inherits). ONLY router params train.

Data: scripts/baselines/mindskip_data.py output (messages-format JSONL, 5,000
samples). Encoding is the official literal "<|user|>\\n...<|assistant|>\\n..."
+ EOS format with the assistant-token loss mask (encode_with_messages_format
from the official entrypoints/finetune/finetune_router_tuning.py, mirrored
below) -- NOT the model's chat template, by spec. The last --val_samples rows
are held out for the val report (val CE + realized capacity per layer under
the eval-mode hard threshold).

Outputs in --out:
  routers.pt        router state dicts (loadable by MindSkipController.load_routers)
  val_report.json   val CE/ppl, per-layer realized capacity, mean capacity, args
  train_log.jsonl   per-optimizer-step CE / mod-loss / capacity trace

CLI: --model_path --lambda --out  (everything else has spec defaults)
"""
import argparse
import json
import math
import os
import random
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def encode_with_messages_format(example, tokenizer, max_seq_length):
    """Official Router-Tuning encoding (mirrored from the reference repo).

    Concatenates all messages as literal '<|role|>\\n' blocks (assistant turns
    get tokenizer.eos_token appended) and masks every non-assistant token span
    with -100 via prefix re-tokenisation.
    """
    import torch
    messages = example["messages"]
    if len(messages) == 0:
        raise ValueError("messages field is empty.")

    def _concat_messages(messages):
        message_text = ""
        for message in messages:
            if message["role"] == "system":
                message_text += "<|system|>\n" + message["content"].strip() + "\n"
            elif message["role"] == "user":
                message_text += "<|user|>\n" + message["content"].strip() + "\n"
            elif message["role"] == "assistant":
                message_text += ("<|assistant|>\n" + message["content"].strip()
                                 + tokenizer.eos_token + "\n")
            else:
                raise ValueError("Invalid role: {}".format(message["role"]))
        return message_text

    example_text = _concat_messages(messages).strip()
    tokenized_example = tokenizer(example_text, return_tensors="pt",
                                  max_length=max_seq_length, truncation=True)
    input_ids = tokenized_example.input_ids
    labels = input_ids.clone()

    for message_idx, message in enumerate(messages):
        if message["role"] != "assistant":
            if message_idx == 0:
                message_start_idx = 0
            else:
                message_start_idx = tokenizer(
                    _concat_messages(messages[:message_idx]), return_tensors="pt",
                    max_length=max_seq_length, truncation=True).input_ids.shape[1]
            if (message_idx < len(messages) - 1
                    and messages[message_idx + 1]["role"] == "assistant"):
                messages_so_far = _concat_messages(messages[:message_idx + 1]) + "<|assistant|>\n"
            else:
                messages_so_far = _concat_messages(messages[:message_idx + 1])
            message_end_idx = tokenizer(messages_so_far, return_tensors="pt",
                                        max_length=max_seq_length,
                                        truncation=True).input_ids.shape[1]
            labels[:, message_start_idx:message_end_idx] = -100
            if message_end_idx >= max_seq_length:
                break

    attention_mask = torch.ones_like(input_ids)
    return {"input_ids": input_ids.flatten(), "labels": labels.flatten(),
            "attention_mask": attention_mask.flatten()}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--lambda", dest="lam", type=float, required=True,
                    help="capacity-loss weight (official gradient_scale); sweep {.001,.01,.1}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="data/mindskip_calib.jsonl")
    ap.add_argument("--max_samples", type=int, default=5000)
    ap.add_argument("--val_samples", type=int, default=100)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--micro_bs", type=int, default=1)
    ap.add_argument("--global_bs", type=int, default=64)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--k", type=int, default=None,
                    help="number of MoD layers (default floor(N/2), the paper setting)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--gradient_checkpointing", action="store_true",
                    help="enable activation checkpointing. WARNING: under 5.15.1 "
                         "checkpointing the first (stored) forward runs without "
                         "grad, so the capacity-loss term computed inside the "
                         "layer carries no graph -- the lambda term becomes "
                         "inert. Leave OFF (default) unless CE-only routing is "
                         "intended; router-only training at bs=1/seqlen 2048 "
                         "fits without it.")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log_every", type=int, default=1,
                    help="log every N optimizer steps")
    args = ap.parse_args()

    import torch
    from transformers import get_cosine_schedule_with_warmup
    from llm_depth_router.model import get_model, get_tokenizer
    from llm_depth_router.mindskip import attach_mindskip

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    log = lambda *a: print(*a, flush=True)

    # ---- data -------------------------------------------------------------------
    rows = []
    with open(args.data) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
            if len(rows) >= args.max_samples:
                break
    if len(rows) <= args.val_samples:
        raise SystemExit(f"{len(rows)} samples <= val_samples={args.val_samples}")
    train_rows, val_rows = rows[:-args.val_samples], rows[-args.val_samples:]
    log(f"[data] {args.data}: {len(train_rows)} train / {len(val_rows)} val")

    # ---- model ------------------------------------------------------------------
    tok = get_tokenizer(args.model_path)
    model = get_model(args.model_path, device=args.device)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    ctl = attach_mindskip(model, k=args.k, threshold=args.threshold)
    router_params = list(ctl.parameters())
    for p in router_params:
        p.requires_grad_(True)
    n_router = sum(p.numel() for p in router_params)
    log(f"[model] {args.model_path} | trainable router params: {n_router} "
        f"({len(ctl.layer_indices)} layers x hidden)")
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        log("[warn] gradient checkpointing ON: the capacity-loss gradient path is "
            "inert under 5.15.1 checkpointing (see --help); capacity will only "
            "move via the CE gradient.")

    def encode(row):
        enc = encode_with_messages_format(row, tok, args.seqlen)
        if (enc["labels"] != -100).sum().item() == 0:
            return None  # official filter: drop rows with no assistant tokens
        return enc

    # ---- optimizer / schedule -----------------------------------------------------
    accum = max(1, args.global_bs // args.micro_bs)
    n_micro = len(train_rows) * args.epochs
    total_updates = math.ceil(n_micro / accum)
    warmup_updates = int(args.warmup_ratio * total_updates)
    opt = torch.optim.AdamW(router_params, lr=args.lr, weight_decay=args.weight_decay)
    sched = get_cosine_schedule_with_warmup(opt, warmup_updates, total_updates)
    log(f"[sched] {total_updates} updates (accum={accum}), warmup {warmup_updates}, "
        f"lambda={args.lam}")

    def run_forward(enc):
        ids = enc["input_ids"].unsqueeze(0).to(model.device)
        att = enc["attention_mask"].unsqueeze(0).to(model.device)
        lab = enc["labels"].unsqueeze(0).to(model.device)
        out = model(input_ids=ids, attention_mask=att, labels=lab, use_cache=False)
        return out.loss

    # ---- train ---------------------------------------------------------------------
    model.train()
    trace = open(os.path.join(args.out, "train_log.jsonl"), "w")
    step, micro, t0 = 0, 0, time.time()
    run_ce, run_mod, run_cap, run_n, skipped = 0.0, 0.0, 0.0, 0, 0
    opt.zero_grad(set_to_none=True)
    for ep in range(args.epochs):
        for row in train_rows:
            enc = encode(row)
            if enc is None:
                skipped += 1
                continue
            ce = run_forward(enc)
            mod = ctl.mod_loss()
            loss = ce.float() + (args.lam * mod.to(ce.device) if mod is not None
                                 else ce.new_zeros(()))
            (loss / accum).backward()
            caps = [c for c in ctl.capacities().values() if c is not None]
            run_ce += float(ce.detach())
            run_mod += float(mod.detach()) if mod is not None else 0.0
            run_cap += sum(caps) / max(1, len(caps)); run_n += 1
            micro += 1
            if micro % accum == 0:
                torch.nn.utils.clip_grad_norm_(router_params, args.max_grad_norm)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % args.log_every == 0:
                    rec = {"step": step, "ce": round(run_ce / run_n, 5),
                           "mod": round(run_mod / run_n, 5),
                           "capacity": round(run_cap / run_n, 4),
                           "lr": sched.get_last_lr()[0],
                           "sec": round(time.time() - t0, 1)}
                    trace.write(json.dumps(rec) + "\n"); trace.flush()
                    log(f"  step {step}/{total_updates} ce={rec['ce']:.4f} "
                        f"mod={rec['mod']:.4f} cap={rec['capacity']:.3f} "
                        f"lr={rec['lr']:.2e}")
                    run_ce = run_mod = run_cap = 0.0; run_n = 0
    # trailing partial accumulation window
    if micro % accum != 0:
        torch.nn.utils.clip_grad_norm_(router_params, args.max_grad_norm)
        opt.step(); opt.zero_grad(set_to_none=True); step += 1
    trace.close()
    log(f"[train] done: {step} updates, {skipped} rows skipped (no assistant tokens), "
        f"{time.time() - t0:.0f}s")

    # ---- val report (eval mode = hard threshold) -------------------------------------
    model.eval()
    val_ce, val_n = 0.0, 0
    layer_on = {i: 0 for i in ctl.layer_indices}
    with torch.no_grad():
        for row in val_rows:
            enc = encode(row)
            if enc is None:
                continue
            ce = run_forward(enc)
            val_ce += float(ce); val_n += 1
            for i, c in ctl.capacities().items():
                if c is not None:
                    layer_on[i] += c
    cap_per_layer = {str(i): round(layer_on[i] / max(1, val_n), 4) for i in ctl.layer_indices}
    realized = sum(layer_on.values()) / max(1, val_n * len(ctl.layer_indices))
    report = {
        "model_path": args.model_path, "lambda": args.lam,
        "val_samples": val_n, "val_ce": round(val_ce / max(1, val_n), 5),
        "val_ppl": round(math.exp(min(20.0, val_ce / max(1, val_n))), 3),
        "realized_capacity": round(realized, 4),
        "capacity_per_layer": cap_per_layer,
        "n_layers": ctl.n_layers, "mod_layers": ctl.layer_indices,
        "updates": step, "train_samples": len(train_rows), "skipped": skipped,
        "hypers": {"lr": args.lr, "weight_decay": args.weight_decay,
                   "warmup_ratio": args.warmup_ratio, "epochs": args.epochs,
                   "micro_bs": args.micro_bs, "global_bs": args.global_bs,
                   "seqlen": args.seqlen, "threshold": args.threshold,
                   "max_grad_norm": args.max_grad_norm, "seed": args.seed,
                   "gradient_checkpointing": args.gradient_checkpointing},
    }
    torch.save(ctl.routers_state_dict(), os.path.join(args.out, "routers.pt"))
    with open(os.path.join(args.out, "val_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    log(f"[val] ce={report['val_ce']} ppl={report['val_ppl']} "
        f"realized_capacity={report['realized_capacity']}")
    log(f"[out] {args.out}/routers.pt , val_report.json")


if __name__ == "__main__":
    sys.exit(main())
