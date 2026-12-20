"""Statistics of the analyses of §5: Table 3(a), Table 3(b), Table 4 and Appendix G.

One function per statistic, written to reproduce the numbers exactly as they were computed (same constants,
same random-number streams, same order of operations). Where what ran differs from what the paper says,
a comment starting "as it ran:" says how. Needs numpy (torch only for `nnpu_auc`).

Notation (paper Figure 3): a *cycle* runs block [b0, b1] (width w = b1 - b0 + 1) once more right after itself,
  loop path = full[:b1+1] + full[b0:b1+1] + full[b1+1:].
C = h_on(b1) - h_off(b1) is what the extra pass writes: the last-token state after the block's last
execution, with minus without the extra pass. In the loop trajectory that state sits at index b1 + w.

Original scripts, for reference: reports/gsm/ood_matched/ood_ds_paired_local.py, mine_ood_cosdot.py,
mine_ood_matched.py (Table 4); analyze_mcts_direct.py, analyze_arc_loop_motifs.py, analyze_loops.py,
feature_analysis.py, feature_pu.py, direct_features.py, within_problem_probe.py, repair_dir_checks.py,
direction_agreement.py (Table 3a); search_cycle_in_cot.py, collinear.py, shared_vs_item.py,
cot_label_probe.py, mmlu_paired_cases.py (Table 3b).
"""
from collections import Counter, defaultdict

import numpy as np


# ------------------------------------------------------------------------------------------- generic

def unit(X, eps=1e-8):
    """Rows scaled to unit length."""
    return X / (np.linalg.norm(X, axis=-1, keepdims=True) + eps)


def auc(scores, labels):
    """Area under the ROC curve: P(score of a positive > score of a negative), ties counted half.
    nan when a class is empty."""
    s, y = np.asarray(scores, float), np.asarray(labels, bool)     # (n,) scores, (n,) True = positive
    n1, n0 = y.sum(), (~y).sum()                                    # numbers of positives / negatives
    if n1 == 0 or n0 == 0:
        return np.nan
    # inv: index of each score among the sorted distinct values; cnt: how often each distinct value occurs
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    rank = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]                  # average rank of tied values
    # Mann-Whitney: (rank sum of the positives - its minimum n1(n1+1)/2) / number of (positive, negative) pairs
    return (rank[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def participation_ratio(ev):
    """Effective number of dimensions of an eigenvalue spectrum: (sum ev)^2 / sum ev^2."""
    ev = np.clip(ev, 0, None)                                       # negative (round-off) eigenvalues -> 0
    return float(ev.sum() ** 2 / (np.square(ev).sum() + 1e-30))


def ci(draws):
    """95% percentile interval (2.5th, 97.5th percentile) of bootstrap draws."""
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(lo), float(hi)


# ------------------------------------------------------------------------- Table 4: OOD of matched pairs

def reference_cloud(ref, k=256):
    """Mean, top-k principal directions and their variances of the reference states (one per problem).
    ref: (N, H). Returns mu (H,), V (H, k) and lam (k,)."""
    mu = ref.mean(0)                                                # (H,)
    _, S, Vt = np.linalg.svd(ref - mu, full_matrices=False)         # Vt: (min(N, H), H) principal directions
    # columns = the k leading directions; variance along each = S^2 / (N - 1), floored by 1e-6 for whitening
    return mu, Vt[:k].T, (S[:k] ** 2) / (len(ref) - 1) + 1e-6


def mahalanobis(X, mu, V, lam):
    """Whitened distance to the reference mean inside its k-dimensional principal subspace.
    X: (n, H); mu, V, lam as `reference_cloud` returns them. Returns (n,)."""
    c = (X - mu) @ V                                                # (n, k) coordinates in the subspace
    return np.sqrt((c * c / lam).sum(1))                            # each coordinate scaled by its variance


def cos_distance(X, mu):
    """1 - cosine to the reference MEAN. As it ran: in the full hidden space, not in the principal
    subspace the paper's caption names (only Mahalanobis uses the subspace). X: (n, H), mu: (H,); returns (n,)."""
    return 1.0 - unit(X) @ (mu / (np.linalg.norm(mu) + 1e-8))


def median_ci(d, n_boot=2000, seed=0):
    """Bootstrap CI of the median of paired differences (pairs resampled)."""
    rng = np.random.default_rng(seed)
    # each draw: len(d) pair indices drawn with replacement, median of their differences
    return ci([np.median(d[rng.integers(0, len(d), len(d))]) for _ in range(n_boot)])


def ood_pairs(correct, wrong, ref, k=256):
    """Table 4. Per metric: median distance of wrong / correct programs, paired median of wrong - correct
    with its bootstrap CI, share of pairs where the wrong program is further, and the (unpaired) AUC of
    wrong vs correct.
    correct, wrong: (n_pairs, H) final states, row i of both from pair i; ref: (N, H) standard-pass states."""
    mu, V, lam = reference_cloud(ref, k)
    out = {}
    for name, dist in (("cosine", lambda X: cos_distance(X, mu)),
                       ("Mahalanobis", lambda X: mahalanobis(X, mu, V, lam))):
        dc, dw = dist(correct), dist(wrong)                         # (n_pairs,) each
        d = dw - dc                                                 # paired difference, > 0: wrong further
        out[name] = dict(wrong=float(np.median(dw)), correct=float(np.median(dc)), delta=float(np.median(d)),
                         ci=median_ci(d), further=float(np.mean(d > 0)),
                         auc=auc(np.r_[dw, dc], np.r_[np.ones(len(dw)), np.zeros(len(dc))]))   # wrong = positive
    return out


def _ood(row, key, which):
    """OOD score oriented so that higher = further from the reference (cosine rows store the similarity).
    key: "maha" or "cos_mean"; which: "loop" (program with its cycle) or "base" (without)."""
    v = row[f"{key}_{which}"]
    return 1.0 - v if key.startswith("cos") else v                  # cosine similarity -> cosine distance


def loop_presence_shares(rows, key):
    """Table 4 control 1 (raw fix/break pairs: program with vs without its cycle). Share of pairs in
    which the UNSUCCESSFUL program is further from the reference: break pairs -> the looped one, fix
    pairs -> the unlooped one. A gap that follows loop presence gives ~100% / ~0%.
    rows: one per pair {direction, maha_loop, maha_base, cos_mean_loop, cos_mean_base, ...}."""
    out = {}
    # (direction, the unsuccessful program's field suffix, the successful one's)
    for d, unsucc, succ in (("break", "loop", "base"), ("fix", "base", "loop")):
        sel = [r for r in rows if r["direction"] == d]
        out[d] = float(np.mean([_ood(r, key, unsucc) > _ood(r, key, succ) for r in sel]))
    return out


def unmatched_loop_auc(rows, key):
    """Table 4 control 2: AUC of the looped state of breaking (wrong) vs fixing (correct) cycles,
    both carrying a loop but not matched on pass count."""
    w = [_ood(r, key, "loop") for r in rows if r["direction"] == "break"]
    c = [_ood(r, key, "loop") for r in rows if r["direction"] == "fix"]
    return auc(w + c, [1] * len(w) + [0] * len(c))                  # breaking (wrong) = positive


# -------------------------------------------------------------------- Table 3(a): what helpful programs are

def program_kind(path, D):
    """'loop' (repeats only), 'skip' (skips only), 'mix' (both) or 'full'."""
    rep, skip = len(path) - len(set(path)), D - len(set(path))      # extra executions; layers never executed
    return "mix" if rep and skip else "loop" if rep else "skip" if skip else "full"


def repair_rates(problems):
    """problems: [(standard pass correct, number of valid programs found)]. Returns the standard-pass
    accuracy, the share of its misses with a valid program, the oracle (some program correct) and the
    total number of valid transitions (standard pass included where it is valid)."""
    ok = np.array([p[0] for p in problems], bool)                  # (n_problems,)
    nv = np.array([p[1] for p in problems])                        # (n_problems,)
    # repaired: among the misses (~ok), share with at least one valid program; oracle: share with any
    return dict(standard=ok.mean(), repaired=(nv[~ok] > 0).mean(), oracle=(nv > 0).mean(), valid=int(nv.sum()))


def repeat_share(paths, D):
    """Share of programs that contain a repeat (kind 'loop' or 'mix') and the kind counts."""
    kinds = Counter(program_kind(p, D) for p in paths)
    return (kinds["loop"] + kinds["mix"]) / max(1, len(paths)), kinds   # max(1, .): 0 for an empty list


def looped_layers(path):
    """The layers that `path` executes more than once."""
    return {l for l, n in Counter(path).items() if n > 1}


def loop_blocks(path):
    """Back-to-back repeats of an ascending run, as (first layer, width, passes); the widest run wins.
    Scans the path left to right; after a found block the scan resumes behind its last repeat."""
    p, out, i = list(path), [], 0
    while i < len(p):
        best = None
        for w in range(1, 9):                                       # block widths 1-8
            if i + 2 * w > len(p):                                  # no room left for two copies
                break
            blk = p[i:i + w]
            if blk != sorted(set(blk)) or len(set(blk)) != w:       # must be strictly ascending
                continue
            j = i + w
            while j + w <= len(p) and p[j:j + w] == blk:            # extend over identical copies
                j += w
            if j - i >= 2 * w:                                      # at least two copies: a later (wider) w overrides
                best = (blk[0], w, (j - i) // w, j)                 # (first layer, width, passes, end index)
        if best:
            out.append(best[:3])
            i = best[3]
        else:
            i += 1
    return out


def band_share(paths, layers):
    """For each layer of the band, the share of programs that execute it more than once; averaged over the
    band (as RESULTS_ARC.md §4 aggregated the per-layer rows of analyze_arc_loop_motifs.py)."""
    return float(np.mean([np.mean([l in looped_layers(p) for p in paths]) for l in layers]))


def two_pass_share(paths):
    """Share of looped blocks executed exactly twice (one extra pass)."""
    blocks = [b for p in paths for b in loop_blocks(p)]             # all blocks of all programs, pooled
    return sum(b[2] == 2 for b in blocks) / len(blocks)             # b[2]: number of passes


def accuracy_by_passes(routes):
    """Fixed-cycle scan: mean over routes of per-route accuracy, grouped by the number of passes.
    routes: [{type, count, n_correct, n}]. As it ran: all 'loop*' routes of routes_loop.json, i.e. widths
    1,2,3,4,6 at 14 starts for 2-3 passes but widths 1,2,4 at 4 starts for 4-5 passes, and 4 two-block
    compound routes in the 2- and 3-pass means (Appendix G says single blocks of width <= 4)."""
    by = defaultdict(list)                                          # number of passes -> per-route accuracies
    for r in routes:
        if r["type"].startswith("loop"):                            # every 'loop*' route type (see above)
            by[r["count"]].append(r["n_correct"] / r["n"])
    return {c: float(np.mean(v)) for c, v in sorted(by.items())}


def nnpu_auc(Xtr, Ytr, Xte, Yte, pi, epochs=200, lr=0.03, every=5):
    """Validity scorer: linear head on standardised features trained with the non-negative PU risk
    (Kiryo et al. 2017; with pi = 0 only E_U[softplus(g)] is minimised, the positive rows do not enter the loss). Returns (final test AUC, best test AUC
    over the evaluations every `every` epochs, standardised weights). As in feature_pu.py: full-batch AdamW.
    Xtr, Xte: (n, n_features); Ytr, Yte: (n,) 1 = valid program (positive), 0 = unlabelled."""
    import torch
    Xt, yt, Xe = torch.tensor(Xtr), torch.tensor(Ytr), torch.tensor(Xte)
    mu, sd = Xt.mean(0, keepdim=True), Xt.std(0, keepdim=True) + 1e-6      # per-feature statistics of the train rows
    Xt, Xe = (Xt - mu) / sd, (Xe - mu) / sd
    P, U, sp = Xt[yt > .5], Xt[yt < .5], torch.nn.functional.softplus     # positive rows, unlabelled rows
    torch.manual_seed(0)
    net = torch.nn.Linear(Xt.shape[1], 1)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    best = 0.0
    for ep in range(1, epochs + 1):
        gp, gu = net(P).squeeze(-1), net(U).squeeze(-1)             # scores g of positive / unlabelled rows
        # negative-class risk: E_U[softplus(g)] - pi E_P[softplus(g)] (logistic loss of label -1)
        neg = sp(gu).mean() - pi * sp(gp).mean()
        # nnPU: if that risk went negative, step on -neg (push it back up); else pi E_P[softplus(-g)] + neg.
        # As it ran (feature_pu.py): with pi = 0 the positive term is weighted 0, so only E_U[softplus(g)] is minimised
        loss = -neg if (pi > 0 and neg < 0) else pi * sp(-gp).mean() + (neg if pi > 0 else sp(gu).mean())
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % every == 0 or ep == 1:                              # evaluated at epoch 1 and every 5th epoch
            with torch.no_grad():
                best = max(best, round(auc(net(Xe).squeeze(-1).numpy(), np.array(Yte) > .5), 4))
    with torch.no_grad():
        return auc(net(Xe).squeeze(-1).numpy(), np.array(Yte) > .5), best, net.weight[0].numpy()


def first_pass_cosines(C, meta, traj, D):
    """cos(C, what the same layers wrote on the first pass) = cos(C, h_id[b1] - h_id[b0-1]), and the control
    cos(C, h_id[L2] - h_id[L2-w]) for a different span of equal width, L2 = (b1 + 8) mod D.
    traj[item] = identity trajectory (decoder outputs only, so blocks starting at layer 0 are skipped).
    C: (N, H), one row per cycle; meta: per row {id, b0, b1, block_len}; traj[item]: (D, H).
    Returns the two lists of cosines (the control has fewer entries: spans that wrap below layer 0 are skipped)."""
    same, other = [], []
    for c, m in zip(C, meta):
        t = traj[m["id"]]                                           # (D, H): row l = output of layer l
        if m["b0"] < 1:                                             # no row for the state before layer 0
            continue
        u = t[m["b1"]] - t[m["b0"] - 1]                             # (H,) what layers b0..b1 wrote on the first pass
        same.append(float(c @ u / (np.linalg.norm(c) * np.linalg.norm(u) + 1e-9)))
        L2 = (m["b1"] + 8) % D                                      # exit layer of the control span, 8 layers later
        if L2 - m["block_len"] >= 0:
            v = t[L2] - t[L2 - m["block_len"]]                      # (H,) what layers L2-w+1..L2 wrote
            other.append(float(c @ v / (np.linalg.norm(c) * np.linalg.norm(v) + 1e-9)))
    return same, other


def class_mean_cosine(C, helpful):
    """cos(mean unit helpful C, mean unit harmful C). C: (N, H); helpful: (N,) bool."""
    U = unit(C)                                                     # (N, H)
    a, b = U[helpful].mean(0), U[~helpful].mean(0)                  # (H,) each
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def ridge_probe(Xtr, ytr, k=16, lam=1e-2):
    """PCA-k (fitted on the training rows) + ridge regression on +-1 targets. Returns a scoring function.
    Xtr: (n, d); ytr: (n,) bool or 0/1. The function maps X (m, d) to scores (m,)."""
    mu = Xtr.mean(0, keepdims=True)                                 # (1, d)
    _, _, Vt = np.linalg.svd(Xtr - mu, full_matrices=False)         # Vt: (min(n, d), d)
    P = Vt[:min(k, Xtr.shape[0] - 1)]                               # (k', d): at most n - 1 components
    Z = (Xtr - mu) @ P.T                                            # (n, k') component scores
    # ridge solution w = (Z'Z + lam I)^-1 Z'(2y - 1), targets +1 helpful / -1 harmful; (k',)
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (ytr * 2.0 - 1))
    return lambda X: ((X - mu) @ P.T) @ w


def cv_auc(X, y, k=16, folds=5, seed=0, perm=False, min_test=3):
    """5-fold CV AUC of `ridge_probe` within one problem; perm=True shuffles the labels first (null).
    min_test=3 as in within_problem_probe.py; cot_label_probe.py ran it with min_test=0.
    X: (n, d); y: (n,) bool. Returns the mean AUC over the usable folds (nan if none)."""
    rr = np.random.RandomState(seed)
    yy = rr.permutation(y) if perm else y                           # the permutation draws first from rr
    f = np.empty(len(X), int)
    f[rr.permutation(len(X))] = np.arange(len(X)) % folds          # fold of each row: random, balanced sizes
    out = []
    for i in range(folds):
        tr, te = f != i, f == i
        # a fold is skipped if train or test lacks a class, or the test fold is smaller than min_test
        if len(set(yy[tr])) < 2 or te.sum() < min_test or len(set(yy[te])) < 2:
            continue
        out.append(auc(ridge_probe(X[tr], yy[tr], k)(X[te]), yy[te]))
    return np.nanmean(out) if out else np.nan


def by_problem(C, meta):
    """{item: (C rows, helpful labels, (b0, width), b1)} in first-appearance order.
    Per item the arrays are (n, H), (n,) bool, (n, 2) float and (n,) int."""
    g = defaultdict(lambda: ([], [], [], []))
    for c, m in zip(C, meta):
        x = g[m["id"]]
        x[0].append(c); x[1].append(m["direction"] == "fix"); x[2].append([m["b0"], m["block_len"]]); x[3].append(m["b1"])
    return {p: (np.array(a), np.array(b), np.array(c, float), np.array(d)) for p, (a, b, c, d) in g.items()}


def within_problem_probe(C, meta, min_test=3):
    """Per problem (>= 30 programs, both labels): CV AUC on the perturbations, mean over 3 label-permuted
    runs, and CV AUC from (b0, width) alone. As it ran: all of a problem's cycles are used; Appendix G's
    'exiting within +-4 layers of L' is not applied. Returns three (n_problems,) arrays."""
    real, perm, geo = [], [], []
    for X, y, G, _ in by_problem(C, meta).values():
        if len(X) < 30 or len(set(y)) < 2:
            continue
        real.append(cv_auc(X, y, min_test=min_test))
        perm.append(np.nanmean([cv_auc(X, y, seed=s, perm=True, min_test=min_test) for s in range(3)]))  # seeds 0-2
        geo.append(cv_auc(G, y, k=2, min_test=min_test))           # the probe on the 2 position features
    return np.array(real), np.array(perm), np.array(geo)


def size_and_depth_checks(C, meta):
    """Per problem: AUC of ||C|| alone; probe trained on blocks exiting in layers 0-15 and tested on 16-31
    (and vice versa); reference = trained and tested within one random half of the low-depth blocks."""
    rng = np.random.RandomState(0)                                  # one stream across all problems
    norm, cross, same = [], [], []
    for X, y, _, b1 in by_problem(C, meta).values():
        if len(X) < 30 or len(set(y)) < 2:
            continue
        norm.append(auc(np.linalg.norm(X, axis=1), y))              # (n,) norms as the score
        lo, hi = b1 < 16, b1 >= 16                                  # exit layer in 0-15 / 16-31
        # both halves need more than 12 cycles and both labels
        if lo.sum() > 12 and hi.sum() > 12 and len(set(y[lo])) > 1 and len(set(y[hi])) > 1:
            for tr, te in ((lo, hi), (hi, lo)):
                cross.append(auc(ridge_probe(X[tr], y[tr])(X[te]), y[te]))
            i = np.where(lo)[0]; rng.shuffle(i); h = len(i) // 2  # low-depth rows split at random into halves
            if len(set(y[i[:h]])) > 1 and len(set(y[i[h:]])) > 1:
                same.append(auc(ridge_probe(X[i[:h]], y[i[:h]])(X[i[h:]]), y[i[h:]]))   # train first, test second
    return np.array(norm), np.array(cross), np.array(same)


def across_problem_auc(C, helpful, items, k_pc=32, folds=5, seed=0):
    """Ridge on PCA-32 with 5 folds split by ITEM: does a repair direction transfer to unseen problems?
    C: (N, H); helpful: (N,) bool; items: (N,) item id per row. Returns the mean AUC over the usable folds."""
    rng = np.random.RandomState(seed)
    # item -> fold: items shuffled, then dealt round-robin to the 5 folds
    fold = dict(zip(rng.permutation(sorted(set(items))), np.arange(len(set(items))) % folds))
    fo = np.array([fold[g] for g in items])                         # (N,) fold of each row
    out = []
    for f in range(folds):
        tr, te = fo != f, fo == f
        if te.sum() < 4 or len(set(helpful[tr])) < 2:               # fewer than 4 test rows or one training class
            continue
        out.append(auc(ridge_probe(C[tr], helpful[tr], k_pc)(C[te]), helpful[te]))
    return float(np.mean(out))


# ----------------------------------------------------- Table 3(b): the cycle's trace in chain-of-thought

def residualize(C, items, k_pc=8, folds=5, seed=0):
    """Unit queries with the top-k shared principal directions removed, fitted OUT OF FOLD by problem
    (a problem's own queries never shape the basis that cleans them), then renormalised. Used for BOTH the
    'raw' and the 'centred' search; the paper's 'raw / residualised' labels are therefore not what differs.
    C: (N, H) queries; items: (N,) item id per row. Returns (N, H) unit rows."""
    rng = np.random.RandomState(seed)
    # item -> fold: items shuffled, then dealt round-robin to the 5 folds
    fold_of = {p: i % folds for i, p in enumerate(rng.permutation(sorted(set(items))))}
    fo = np.array([fold_of[p] for p in items])                      # (N,) fold of each query
    U, R = unit(C), np.zeros_like(C)                                # (N, H) each
    for f in range(folds):
        tr, te = fo != f, fo == f
        if tr.sum() < k_pc + 1 or te.sum() == 0:                    # too few other queries: fold left as is
            R[te] = U[te]
            continue
        P = np.linalg.svd(U[tr], full_matrices=False)[2][:k_pc]    # (k_pc, H) top right singular vectors, uncentred
        R[te] = U[te] - (U[te] @ P.T) @ P                           # projection onto those directions removed
    return unit(R)


def best_match(q, A, span, b0, center=None):
    """Search one chain for the query: candidates U(a, t) = A[a+span, t] - A[a, t] (A = layer x anchor
    states of the chain, embedding row first) over every start layer a and anchor t. center (the 'centred'
    run): each candidate is unit-normalised and the mean unit update of its (span, a) is subtracted.
    Returns (best cosine S1, its start layer a*, its anchor t*, best cosine at a = b0).
    q: (H,) unit query; A: (D + 1, T, H); span: the cycle's width w."""
    n = A.shape[0] - span                                           # number of start layers a
    U = A[span:span + n] - A[:n]                                    # (n, T, H): what layers a..a+span-1 wrote
    if center is not None:
        # (n, T, H); start layers without a mean are kept raw (not normalised)
        U = np.stack([unit(U[a]) - center[(span, a)] if (span, a) in center else U[a] for a in range(n)])
    cos = (U @ q) / (np.linalg.norm(U, axis=-1) + 1e-8)             # (n, T); q has unit length
    a, t = np.unravel_index(int(np.argmax(cos)), cos.shape)         # first maximum in (a, t) row-major order
    # cos[b0]: the anchors at the cycle's own start layer; nan if b0 is no valid start for this span
    return float(cos[a, t]), int(a), int(t), float(cos[b0].max()) if b0 < n else np.nan


def center_means(chains, spans):
    """Mean unit candidate update per (span, start layer) over all anchors of all chains (the 'centred' run).
    chains: iterable of (D + 1, T_chain, H) arrays; spans: the block widths. Returns {(span, a): (H,)}."""
    acc, cnt = defaultdict(float), Counter()                       # running sums of unit updates and their counts
    for A in chains:
        for span in spans:
            n = A.shape[0] - span
            Un = unit(A[span:span + n] - A[:n])                     # (n, T, H) unit candidate updates
            for a in range(n):
                acc[(span, a)] = acc[(span, a)] + Un[a].sum(0)      # sum over the T anchors, (H,)
                cnt[(span, a)] += Un[a].shape[0]
    return {k: v / cnt[k] for k, v in acc.items()}


def offset_fields(rows):
    """at0_excess = [true search lands on the cycle's own block (a* = b0)] - share of the permuted-problem
    searches that land there. As it ran: a difference of FREQUENCIES, not of cosines as the caption says.
    Also S1_excess = S1 - S1 of the permuted-problem null. Fields are None where the null is missing;
    rows are updated in place and returned."""
    for r in rows:
        po = r["perm_offsets"]                                      # offsets a* - b0 of the permuted-problem searches
        r["at0_excess"] = ((r["offset"] == 0) - np.mean([o == 0 for o in po])) if po else None
        r["S1_excess"] = r["S1"] - r["S1_perm"] if r["S1_perm"] is not None else None
    return rows


def cluster_mean_ci(rows, key, n_boot=5000, seed=0):
    """Mean over problems of the per-problem mean of `key`, CI by resampling problems.
    Rows with key None are left out. Returns (mean, (lo, hi), number of problems)."""
    acc = defaultdict(list)
    for r in rows:
        if r[key] is not None:
            acc[r["id"]].append(r[key])
    pm = {p: float(np.mean(v)) for p, v in acc.items()}            # problem -> its mean
    pids, rng = list(pm), np.random.RandomState(seed)
    # each draw: as many problems as there are, drawn with replacement; mean of their means
    draws = [float(np.mean([pm[p] for p in rng.choice(pids, len(pids), replace=True)])) for _ in range(n_boot)]
    return float(np.mean([pm[p] for p in pids])), ci(draws), len(pids)


def success_contrast(rows, key, paired, n_boot=5000, seed=0):
    """Chains that succeed minus chains that fail, per-problem means first, CI by resampling problems.
    paired=False: pooled over all problems (each contributes to whichever class it has);
    paired=True: within problem, only problems with chains of both outcomes.
    Returns (estimate, (lo, hi), number of problems)."""
    acc = defaultdict(lambda: ([], []))                             # problem -> (values of succeeding, failing chains)
    for r in rows:
        if r[key] is not None:
            acc[r["id"]][0 if r["cot_correct"] else 1].append(r[key])
    # problem -> (mean over its succeeding chains, mean over its failing chains); None where it has none
    bp = {p: (float(np.mean(a)) if a else None, float(np.mean(b)) if b else None) for p, (a, b) in acc.items()}
    if paired:
        pids = [p for p, (a, b) in bp.items() if a is not None and b is not None]
        stat = lambda ps: float(np.mean([bp[p][0] - bp[p][1] for p in ps]))   # mean within-problem difference
    else:
        pids = list(bp)

        def stat(ps):
            """Mean of the succeeding-chain means minus mean of the failing-chain means over problems `ps`;
            None if one class is absent from the draw."""
            A = [bp[p][0] for p in ps if bp[p][0] is not None]
            B = [bp[p][1] for p in ps if bp[p][1] is not None]
            return float(np.mean(A) - np.mean(B)) if A and B else None
    rng = np.random.RandomState(seed)
    # problems resampled with replacement; draws where the statistic is undefined (None) are dropped
    draws = [d for d in (stat(list(rng.choice(pids, len(pids), replace=True))) for _ in range(n_boot)) if d is not None]
    return stat(pids), ci(draws), len(pids)


def helpful_minus_harmful(rows, n_boot=5000, seed=0):
    """Offset-0 excess of helpful minus harmful cycles, differenced WITHIN item (items carrying both),
    CI by resampling items. (The paired script of the run is lost; this re-implementation matches its
    estimate exactly and its CI to the bootstrap draw.) Returns (estimate, (lo, hi), number of items)."""
    acc = defaultdict(list)                                         # (direction, item) -> at0_excess values
    for r in rows:
        if r["b0"] > 0 and r["at0_excess"] is not None:             # blocks starting at layer 0 are left out
            acc[(r["direction"], r["id"])].append(r["at0_excess"])
    ids = sorted({i for d, i in acc if ("fix", i) in acc and ("break", i) in acc})   # items with both kinds
    d = np.array([np.mean(acc[("fix", i)]) - np.mean(acc[("break", i)]) for i in ids])   # (n_items,)
    rng = np.random.RandomState(seed)
    return float(d.mean()), ci([d[rng.randint(0, len(d), len(d))].mean() for _ in range(n_boot)]), len(d)


def top_block_dims(C, K=1122):
    """Participation ratio of the programs x coordinates matrix restricted to the K highest-energy
    coordinates, and the variance share of its first 1 and 5 directions. As it ran: the paper's
    '≈9.5 effective dimensions of the perturbation' is this top-1122 block, not all 4096 coordinates."""
    # C: (N, H); energy of a coordinate = mean of C^2 over rows; the K largest kept -> (N, K)
    return full_dims(C[:, np.argsort((C ** 2).mean(0))[::-1][:K]])


def full_dims(C):
    """The same participation ratio and variance shares on all coordinates (for the footnote).
    C: (N, H). Returns (participation ratio, share of the first direction, share of the first 5)."""
    # squared singular values of the column-centred matrix = the covariance spectrum up to a factor N - 1
    ev = np.linalg.svd(C - C.mean(0, keepdims=True), compute_uv=False) ** 2
    return participation_ratio(ev), ev[0] / ev.sum(), ev[:5].sum() / ev.sum()


def top_coordinate_overlap(C, items, K=64):
    """Mean overlap between two problems' K highest-energy coordinates (chance K^2 / dim).
    C: (N, H); items: (N,) numpy array of item ids. Returns (mean overlap over item pairs, chance level)."""
    uq = sorted(set(items))
    # per item: the K coordinates with the largest mean C^2 over that item's rows
    top = {u: set(np.argsort((C[items == u] ** 2).mean(0))[::-1][:K]) for u in uq}
    # mean over all unordered pairs of distinct items; chance = K * K / H
    return float(np.mean([len(top[a] & top[b]) for i, a in enumerate(uq) for b in uq[i + 1:]])), K * K / C.shape[1]


def prompt_cosines(Ca, ma, Cb, mb):
    """cos(C on the direct prompt, C of the same cycle on the CoT prompt), cycles matched by (item, b0, width).
    Ca, Cb: (Na, H), (Nb, H) with metas ma, mb. Returns one cosine per cycle of `ma` that `mb` also has."""
    key = lambda m: (m["id"], m["b0"], m["block_len"])
    j = {key(m): i for i, m in enumerate(mb)}                       # cycle -> row of Cb
    return [float(Ca[i] @ Cb[j[key(m)]] / (np.linalg.norm(Ca[i]) * np.linalg.norm(Cb[j[key(m)]]) + 1e-12))
            for i, m in enumerate(ma) if key(m) in j]


def _unit1(x):
    """x scaled to unit length, or None if its norm is <= 1e-6 (e.g. identical states)."""
    n = np.linalg.norm(x)
    return x / n if n > 1e-6 else None


def decision_point_alignment(C, meta, manifest, load, branch_ids, max_route_pairs=6, max_branch_pairs=12,
                             n_perm=3, seed=0):
    """Do the fix-break and correct-wrong axes align at the branching token? (mmlu_paired_cases.py --tp)

    program case u = unit(unit(C_helpful) - unit(C_harmful)), two cycles of one item exiting at the same layer b;
    chain case   v = unit(state of the succeeding branch - state of the failing branch) at layer b+1, two
                 continuations of one split prefix, at each anchor kind and at 'div' = the first ladder
                 anchor at or after the token where the two continuations actually differ;
    null         u from another item at the same layer.
    manifest: anchor-file records {key, pid, chain, split, cont, correct, anchor_kind}; load(key) -> array
    (layers, anchors, H); branch_ids[(pid, chain, split, cont)] = token ids of that continuation.
    Returns {anchor: dict}, anchors in the order the run bootstrapped them. Each value is a dict: excess = mean over items of (mean true - mean null cosine), ci = its bootstrap
    interval over items, items, cases = number of true cosines; anchors with fewer than 3 items are left out.
    C: (N, H) cycle perturbations with meta {id, b1, direction}; anchor kinds as in the manifest
    ("shared_last" = last shared prefix token, "off<o>" = o tokens after the fork, "cont<f>" = fraction f)."""
    rng = np.random.RandomState(seed)                               # one stream for all sampling and bootstraps
    routes = defaultdict(lambda: {"fix": [], "break": []})          # (item, exit layer b1) -> unit C per label
    for c, m in zip(C, meta):
        u = _unit1(c)
        if u is not None:
            routes[(m["id"], m["b1"])][m["direction"]].append(u)
    cells = {k: v for k, v in routes.items() if v["fix"] and v["break"]}   # (item, b) with both labels
    kinds = manifest[0]["anchor_kind"]                              # anchor names, same for every record
    splits = defaultdict(lambda: {True: [], False: []})             # split prefix -> anchor-file keys by outcome
    for r in manifest:
        splits[(r["pid"], r["chain"], r["split"])][bool(r["correct"])].append(r["key"])
    splits = {k: v for k, v in splits.items() if v[True] and v[False]}   # prefixes with both outcomes only
    key2id = {r["key"]: (r["pid"], r["chain"], r["split"], r["cont"]) for r in manifest}
    off_idx = {int(k[3:]): i for i, k in enumerate(kinds) if k.startswith("off")}   # token offset o -> anchor index

    def divergence_anchor(p, q):
        """Anchor index of the first offset at or after the first token where continuations p and q differ;
        None if their token ids are unknown or they differ beyond the last offset."""
        a, b = branch_ids.get(key2id.get(p)), branch_ids.get(key2id.get(q))
        if a is None or b is None:
            return None
        # first differing position; if one is a prefix of the other, the shorter length
        d = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        nxt = [o for o in sorted(off_idx) if o >= d]
        return off_idx[nxt[0]] if nxt else None

    depths = defaultdict(list)                                      # item -> exit layers b with both labels
    for pid, b in cells:
        depths[pid].append(b)
    # anchor label -> item -> cosines (true: this item's u; null: u from other items)
    true, null = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    for (pid, _, _), g in splits.items():
        if pid not in depths:                                       # item without a usable program contrast
            continue
        arr = {k: load(k) for k in g[True] + g[False]}              # key -> (D + 1, n_anchors, H)
        pairs = [(p, q) for p in g[True] for q in g[False]]         # (succeeding, failing) continuation pairs
        if len(pairs) > max_branch_pairs:
            pairs = [pairs[i] for i in rng.choice(len(pairs), max_branch_pairs, False)]   # sampled without replacement
        for b in depths[pid]:
            L = b + 1                                               # row b + 1 = output of layer b (row 0: embedding)
            if L >= arr[g[True][0]].shape[0]:
                continue
            rp = [(h, m) for h in cells[(pid, b)]["fix"] for m in cells[(pid, b)]["break"]]   # (helpful, harmful)
            if len(rp) > max_route_pairs:
                rp = [rp[i] for i in rng.choice(len(rp), max_route_pairs, False)]
            us = [u for u in (_unit1(h - m) for h, m in rp) if u is not None]   # program-side contrasts u, (H,)
            if not us:
                continue
            # null: n_perm contrasts, each from a random other item with both labels at the same exit layer b
            others, nulls = [j for j in depths if j != pid and (j, b) in cells], []
            for _ in range(n_perm):
                if not others:
                    break
                j = others[rng.randint(len(others))]
                Hj, Mj = cells[(j, b)]["fix"], cells[(j, b)]["break"]
                u = _unit1(Hj[rng.randint(len(Hj))] - Mj[rng.randint(len(Mj))])   # one random helpful - harmful
                if u is not None:
                    nulls.append(u)
            for p, q in pairs:
                slots = [(i, i) for i in range(len(kinds))]         # (label, anchor index): every stored anchor
                ad = divergence_anchor(p, q)
                if ad is not None:
                    slots.append(("div", ad))                       # plus this pair's own divergence anchor
                for label, ai in slots:
                    v = _unit1(arr[p][L, ai] - arr[q][L, ai])       # chain-side contrast v, (H,)
                    if v is None:                                   # identical states (e.g. before the fork)
                        continue
                    true[label][pid] += [float(u @ v) for u in us]  # cosines: both vectors have unit length
                    null[label][pid] += [float(u @ v) for u in nulls]
    out = {}
    for label in list(range(len(kinds))) + ["div"]:                 # bootstrap order of the run (one rng)
        ids = [i for i in true[label] if null[label].get(i)]        # items with true and null cosines
        if len(ids) < 3:
            continue
        d = np.array([np.mean(true[label][i]) - np.mean(null[label][i]) for i in ids])   # (n_items,) excess
        draws = [rng.choice(d, len(d), True).mean() for _ in range(10000)]   # items resampled with replacement
        name = kinds[label] if label != "div" else "div"
        out[name] = dict(excess=float(d.mean()), ci=ci(draws), items=len(ids),
                         cases=sum(len(true[label][i]) for i in ids))
    return out
