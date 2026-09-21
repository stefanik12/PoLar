#!/usr/bin/env python3
"""Dr.LLM router training on cached teacher-forced features.

L independent per-layer MLPs (d -> 128 GELU-tanh -> 3, xavier/zero-bias init,
their RouterBlock verbatim) trained on the (L, 8, d) window features cached by
features.py: per layer, router logits are computed per window and AVERAGED over
the 8 windows (their routing forward), then a single focal loss (gamma=2) with
effective-number class weights (beta=0.999) over all layers' decisions.
Class counts n_c are RECOMPUTED from this model's own training labels (their
release hardcodes another model's counts).

Optimization mirrors their SFT config: AdamW lr 1e-3, weight decay 0.01,
cosine schedule with 500 warmup steps, 25 epochs, effective batch 16 (they run
bs=1 x grad-accum 16; with mean-reduced loss a direct batch of 16 is
gradient-equivalent).  10 held-out samples per dataset slice for eval (their
eval_size_per_type).

Saves routers.pt (state dict + meta) and report.json (macro-F1, per-class
F1/acc, per-layer accuracy) in --out_dir.
"""
import argparse
import glob
import json
import math
import os
import sys
from collections import defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
for _p in (_REPO, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

EVAL_SIZE_PER_TYPE = 10  # their train.py eval_size_per_type


def load_features(patterns):
    import torch

    feats, labels, datasets, sha1s = [], [], [], []
    files = []
    for pat in patterns:
        got = sorted(glob.glob(pat)) or ([pat] if os.path.exists(pat) else [])
        if not got:
            raise FileNotFoundError(f"no feature files match {pat!r}")
        files.extend(got)
    meta = None
    for path in files:
        d = torch.load(path, map_location="cpu", weights_only=False)
        if meta is None:
            meta = d["meta"]
        elif d["meta"]["model_path"] != meta["model_path"]:
            raise ValueError("mixing feature files from different models")
        feats.append(d["features"])
        labels.append(d["labels"])
        datasets.extend(d["dataset"])
        sha1s.extend(d["sha1"])
    X = torch.cat(feats, dim=0)
    Y = torch.cat(labels, dim=0)
    # dedup across shards by question hash (first occurrence wins)
    seen, keep = set(), []
    for i, h in enumerate(sha1s):
        if h not in seen:
            seen.add(h)
            keep.append(i)
    if len(keep) != len(sha1s):
        idx = torch.tensor(keep)
        X, Y = X[idx], Y[idx]
        datasets = [datasets[i] for i in keep]
    return X, Y, datasets, meta, files


def split_eval(datasets, eval_per_type=EVAL_SIZE_PER_TYPE):
    """First `eval_per_type` samples of each dataset slice -> held out."""
    per_type = defaultdict(int)
    train_idx, eval_idx = [], []
    for i, ds in enumerate(datasets):
        if per_type[ds] < eval_per_type:
            per_type[ds] += 1
            eval_idx.append(i)
        else:
            train_idx.append(i)
    return train_idx, eval_idx


def metrics_from_preds(y_true, y_pred, num_classes=3):
    """Their confusion-matrix metrics block (modeling_qwen3.py), verbatim."""
    import torch

    eps = 1e-8
    idx = y_true * num_classes + y_pred
    conf = torch.bincount(idx, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes).float()
    TP = conf.diag()
    FP = conf.sum(dim=0) - TP
    FN = conf.sum(dim=1) - TP
    prec = TP / (TP + FP + eps)
    rec = TP / (TP + FN + eps)
    f1 = 2 * prec * rec / (prec + rec + eps)
    support = conf.sum(dim=1).clamp_min(1.0)
    acc_c = TP / support
    return {
        "macro_f1": float(f1.mean()),
        "f1_skip": float(f1[0]), "f1_execute": float(f1[1]),
        "f1_repeat": float(f1[2]),
        "acc_skip": float(acc_c[0]), "acc_execute": float(acc_c[1]),
        "acc_repeat": float(acc_c[2]),
        "support": [int(s) for s in conf.sum(dim=1)],
        "accuracy": float((y_true == y_pred).float().mean()),
        # mean predicted decision; x L = their "avg_layers" (executions/sample)
        "avg_decision": float(y_pred.float().mean()),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", nargs="+", required=True,
                    help="features .pt file(s) or glob(s) from features.py")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_steps", type=int, default=500)
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--beta", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None,
                    help="default: cuda if available else cpu")
    args = ap.parse_args(argv)

    log = lambda *a: print(*a, flush=True)
    os.makedirs(args.out_dir, exist_ok=True)

    import torch
    from llm_depth_router import drllm

    torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    X, Y, datasets, meta, files = load_features(args.features)
    N, L, W, d = X.shape
    log(f"[data] {N} samples x {L} layers x {W} windows x d={d} "
        f"from {len(files)} file(s); model {meta['model_path']}")

    train_idx, eval_idx = split_eval(datasets)
    Xtr, Ytr = X[train_idx], Y[train_idx].long()
    Xev, Yev = X[eval_idx], Y[eval_idx].long()
    log(f"[split] train {len(train_idx)} / eval {len(eval_idx)} "
        f"({EVAL_SIZE_PER_TYPE} per dataset slice)")
    if not train_idx:
        log("WARNING: empty training split (fewer samples than the held-out "
            "quota) -- routers will stay at init")

    # effective-number class weights from OUR per-model label counts
    counts = [int((Ytr == c).sum()) for c in range(drllm.NUM_DECISIONS)]
    alpha = drllm.effective_number_weights(counts, beta=args.beta).to(device)
    log(f"[classes] n_skip={counts[0]} n_execute={counts[1]} n_repeat={counts[2]} "
        f"alpha={[round(float(a), 4) for a in alpha]}")

    routers = drllm.make_routers(L, d).to(device).float()
    opt = torch.optim.AdamW(routers.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train_idx) / args.batch_size)
    total_steps = max(1, steps_per_epoch * args.epochs)

    def lr_lambda(step):
        if step < args.warmup_steps:
            return step / max(1, args.warmup_steps)
        prog = (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    g = torch.Generator().manual_seed(args.seed)

    def forward_logits(xb):
        """(B, L, W, d) fp32 -> (B, L, 3): per-window logits, mean over windows."""
        outs = []
        for l in range(L):
            outs.append(routers[l](xb[:, l]).mean(dim=1))  # (B, 3)
        return torch.stack(outs, dim=1)

    def evaluate():
        routers.eval()
        with torch.no_grad():
            logits = []
            for s in range(0, len(eval_idx), 64):
                xb = Xev[s:s + 64].to(device).float()
                logits.append(forward_logits(xb).cpu())
            if not logits:
                return {"macro_f1": float("nan")}, None
            logits = torch.cat(logits, dim=0)
            pred = logits.argmax(dim=-1)
            m = metrics_from_preds(Yev.view(-1), pred.view(-1))
            per_layer_acc = [(pred[:, l] == Yev[:, l]).float().mean().item()
                             for l in range(L)]
            return m, per_layer_acc

    step = 0
    for epoch in range(args.epochs):
        routers.train()
        perm = torch.randperm(len(train_idx), generator=g)
        tot_loss, nb = 0.0, 0
        for s in range(0, len(perm), args.batch_size):
            bi = perm[s:s + args.batch_size]
            xb = Xtr[bi].to(device).float()
            yb = Ytr[bi].to(device)
            logits = forward_logits(xb)              # (B, L, 3)
            loss = drllm.focal_loss(logits.float().view(-1, 3), yb.view(-1),
                                    alpha=alpha, gamma=args.gamma)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            tot_loss += float(loss.detach())
            nb += 1
        m, _ = evaluate()
        log(f"[epoch {epoch + 1}/{args.epochs}] loss={tot_loss / max(1, nb):.4f} "
            f"lr={sched.get_last_lr()[0]:.2e} eval macro_f1={m['macro_f1']:.4f} "
            f"acc={m.get('accuracy', float('nan')):.4f}")

    final_metrics, per_layer_acc = evaluate()
    # train-set metrics too (sanity: routers should overfit the majority class less
    # than plain CE would)
    routers.eval()
    with torch.no_grad():
        preds = []
        for s in range(0, len(train_idx), 64):
            xb = Xtr[s:s + 64].to(device).float()
            preds.append(forward_logits(xb).argmax(dim=-1).cpu())
        train_metrics = (metrics_from_preds(Ytr.view(-1),
                                            torch.cat(preds, 0).view(-1))
                         if preds else {})

    routers_path = os.path.join(args.out_dir, "routers.pt")
    torch.save({
        "state_dict": routers.cpu().state_dict(),
        "num_layers": L, "hidden_size": d, "num_windows": W,
        "model_path": meta["model_path"],
        "class_counts": counts, "alpha": [float(a) for a in alpha.cpu()],
        "train_args": vars(args),
    }, routers_path)

    report = {
        "model_path": meta["model_path"],
        "n_train": len(train_idx), "n_eval": len(eval_idx),
        "class_counts": counts,
        "eval": final_metrics, "eval_per_layer_acc": per_layer_acc,
        "train": train_metrics,
        "feature_files": files,
    }
    report_path = os.path.join(args.out_dir, "report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    log(f"[done] routers -> {routers_path}")
    log(f"[done] report  -> {report_path}")
    log(json.dumps(final_metrics, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
