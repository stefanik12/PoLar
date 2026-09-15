#!/usr/bin/env python3
"""confSwitch variants evaluated offline from banked MMLU logs (gm31/min3/q35).

49 subjects x 20 test queries per model; id "{subject}-test{n}-ord0".
Macro accuracy = mean over subjects of per-subject accuracy.

CANONICAL V0 (reverse-engineered from /data/llmc-michal/tmp/{min3_verdict,q35_conf}.py
on llmc-gpu-1): pick = max over arms of the TUPLE (ans_conf or 0, ok(row)).
On confidence ties this tuple max prefers the CORRECT arm -> oracle leak on ties.
We reproduce it as V0_canonical and add V0_deploy (fixed tie order cot>direct>pp).

PROVENANCE (established 2026-09-13 by running the canonical scripts on the
source dirs at llmc-gpu-1:/data/llmc-michal/out):
 * gm31: local bank reproduces the context table exactly (.882/.929/.886/.916).
 * q35: canonical confSwitch .837 uses pp arm q35_mmlu_ppsearch2 (NOT cand_k0);
   ppsearch2 was pulled into the local bank. direct .795 and confSwitch .837
   reproduce exactly; cot10k scores .824 and ppsearch2 .766 on the current data
   (context's .809/.765 are from an earlier snapshot no longer on any
   accessible host). cand_k0 (banked) scores .757 and is reported as diagnostic.
 * min3: min3_verdict.py run today on its source dirs prints
   direct .618 cot .554 pp .604 confSwitch .628 == this loader's output;
   the context's .621/.545/.608/.630 predate the min3 redo (stale snapshot).
"""
import json, glob, os, statistics, bisect
from collections import defaultdict

BASE = "/Users/xstefan3/.claude/jobs/fddec760/tmp/switchlogs"
ARM_DIRS = {
    "gm31": {"direct": "gm31/gm31_mmlu_direct", "cot": "gm31/gm31_mmlu_cot10k", "pp": "gm31/gm31_cand_k0"},
    "min3": {"direct": "min3/min3_direct_sys",  "cot": "min3/min3_mmlu_cot10k", "pp": "min3/min3_cand_k0"},
    "q35":  {"direct": "q35/q35_mmlu_direct",   "cot": "q35/q35_mmlu_cot10k",  "pp": "q35/q35_mmlu_ppsearch2"},
    "lm8":  {"direct": "lm8/lm8_mmlu_direct",   "cot": "lm8/lm8_mmlu_cot10k",  "pp": "lm8/lm8_cand_k0"},
    "gm26": {"direct": "gm26/gm26_mmlu_direct", "cot": "gm26/gm26_mmlu_cot10k", "pp": "gm26/gm26_cand_k0"},
    "ds":   {"direct": "ds/ds7b_mmlu_direct_c", "cot": "ds/ds_mmlu_cot10k_c",   "pp": "ds/ds_mmlu_ppsearch_c"},
    "q3":   {"direct": "q3/q3_mmlu_direct_c",   "cot": "q3/q3_mmlu_cot10k_c",   "pp": "q3/q3_mmlu_ppsearch_c"},
}
ALT_PP = {"q35": "q35/q35_mmlu_cand_k0"}          # banked but non-canonical pp arm
IDEV_DIRS = {"gm31": "gm31/gm31_mmlu_idev", "q35": "q35/q35_mmlu_idev", "lm8": "lm8/lm8_mmlu_idev", "gm26": "gm26/gm26_mmlu_idev"}
MCTS_EVID = {"min3": "min3/min3_mcts", "ds": "ds/mcts_ds", "q3": "q3/mcts_q3"}
ARMS = ["direct", "cot", "pp"]
TIE_PREF = ["cot", "direct", "pp"]                 # deployable tie order (V0_deploy, V1, V3)
TAU_GRID = [0, .001, .002, .005, .01, .02, .05, .1, .2, .5]
THETA_GRID = [round(0.02 * i, 2) for i in range(51)]
N_FOLDS = 5

# hard reproduction targets = what the canonical scripts print on today's source data
CANON_HARD = {  # 4dp values verified against the canonical scripts on source dirs
    "gm31": {"arm_direct": .8816, "arm_cot": .9286, "arm_pp": .8857, "V0_canonical": .9163},
    "min3": {"arm_direct": .6184, "arm_cot": .5541, "arm_pp": .6041, "V0_canonical": .6276},
    "q35":  {"arm_direct": .7949, "arm_cot": .8235, "arm_pp": .7663, "V0_canonical": .8367},
}
CONTEXT_TABLE = {  # numbers quoted in the task context (min3/q35 partly stale)
    "gm31": {"arm_direct": .882, "arm_cot": .929, "arm_pp": .886, "V0_canonical": .916},
    "min3": {"arm_direct": .621, "arm_cot": .545, "arm_pp": .608, "V0_canonical": .630},
    "q35":  {"arm_direct": .795, "arm_cot": .809, "arm_pp": .765, "V0_canonical": .837},
}

def qn(s):
    return " ".join(str(s or "").split()).strip().strip("'\"[]").rstrip(".").lower()

def ok(r):
    return bool(r and (r.get("correct") or (qn(r.get("answer")) and qn(r.get("answer")) == qn(r.get("gt")))))

def conf(r):
    return float(r.get("ans_conf") or 0)

def subject_of(qid):
    return qid.split("-test")[0] if "-test" in qid else qid.split("-fit")[0]

def load_rows(reldir):
    rows = {}
    for f in sorted(glob.glob(os.path.join(BASE, reldir, "results.shard*.jsonl"))):
        for line in open(f):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            rows[r["id"]] = r
    return rows

def macro(per_query_correct, ids, subjects=None):
    by_sub = defaultdict(list)
    for i in ids:
        s = subject_of(i)
        if subjects is None or s in subjects:
            by_sub[s].append(per_query_correct[i])
    return sum(sum(v) / len(v) for v in by_sub.values()) / len(by_sub)

def pick_deploy(R, qid, arm_names):
    """max-conf with deployable tie-break: TIE_PREF order among tied arms."""
    best = max(conf(R[a][qid]) for a in arm_names)
    for a in TIE_PREF:
        if a in arm_names and conf(R[a][qid]) == best:
            return a
    raise AssertionError

def folds_of(subjects_sorted):
    return {s: i % N_FOLDS for i, s in enumerate(subjects_sorted)}

def v2_decide(R, qid, tau):
    cd, cp = conf(R["direct"][qid]), conf(R["pp"][qid])
    ch = "direct" if cd >= cp else "pp"
    return ch if max(cd, cp) >= conf(R["cot"][qid]) + tau else "cot"

def crossfit(ids, subjects_sorted, grid, corr_of):
    """corr_of(param) -> {id: bool}. Returns cv_acc, per-fold params, transductive best."""
    fold = folds_of(subjects_sorted)
    corr = {g: corr_of(g) for g in grid}
    chosen, per_q = [], {}
    for f in range(N_FOLDS):
        train = {s for s in subjects_sorted if fold[s] != f}
        held = {s for s in subjects_sorted if fold[s] == f}
        best_g, best_a = None, -1.0
        for g in grid:                              # ascending; first wins ties
            a = macro(corr[g], ids, train)
            if a > best_a:
                best_g, best_a = g, a
        chosen.append(best_g)
        for i in ids:
            if subject_of(i) in held:
                per_q[i] = corr[best_g][i]
    tb_g, tb_a = None, -1.0
    for g in grid:
        a = macro(corr[g], ids)
        if a > tb_a:
            tb_g, tb_a = g, a
    return macro(per_q, ids), chosen, tb_g, tb_a

def v3_run(R, ids):
    pct = {}
    for a in ARMS:
        confs = sorted(conf(R[a][i]) for i in ids)
        n = len(confs)
        pct[a] = {i: (bisect.bisect_left(confs, conf(R[a][i]))
                      + 0.5 * (bisect.bisect_right(confs, conf(R[a][i]))
                               - bisect.bisect_left(confs, conf(R[a][i])))) / n
                  for i in ids}
    per_q = {}
    for i in ids:
        best = max(pct[a][i] for a in ARMS)
        arm = next(a for a in TIE_PREF if pct[a][i] == best)
        per_q[i] = ok(R[arm][i])
    return macro(per_q, ids)

def v4_run(R, ids):
    per_q = {}
    for i in ids:
        votes = defaultdict(float)
        for a in ARMS:
            w = qn(R[a][i].get("answer"))
            if w:
                votes[w] += conf(R[a][i])
        win = None
        if votes:
            mx = max(votes.values())
            tops = [w for w, v in votes.items() if v == mx]
            if len(tops) == 1:
                win = tops[0]
        if win is None:                             # tie or empty -> cot's answer
            per_q[i] = ok(R["cot"][i])
        else:
            per_q[i] = any(ok(R[a][i]) for a in ARMS
                           if qn(R[a][i].get("answer")) == win)
    return macro(per_q, ids)

def load_median_pgold(model):
    med = {}
    if model in IDEV_DIRS:
        by_sub = defaultdict(list)
        for r in load_rows(IDEV_DIRS[model]).values():
            by_sub[subject_of(r["id"])].append(float(r["p_gold"]))
        med = {s: statistics.median(v) for s, v in by_sub.items()}
    else:  # min3: identity entry (path == 0..L-1, no repeats) inside mcts jsons
        for f in sorted(glob.glob(os.path.join(BASE, MCTS_EVID[model], "*.json"))):
            j = json.load(open(f))
            ident = [t for t in j["top"]
                     if t["path"] == list(range(len(t["path"]))) and t.get("n_repeat", 0) == 0]
            # identity may not survive into top-10 (ds); fall back to its mean reward
            med[j["task"]] = (statistics.median(ident[0]["p_gold_items"]) if ident
                              else j["full_reward"])
    return med

def v5_run(R, ids, subjects_sorted, med):
    by_sub = defaultdict(list)
    for i in ids:
        by_sub[subject_of(i)].append(i)
    sub_acc = {a: {s: sum(ok(R[a][i]) for i in qs) / len(qs) for s, qs in by_sub.items()}
               for a in ("direct", "cot")}
    def corr_of(theta):
        return {i: bool(ok(R["direct" if med[subject_of(i)] >= theta else "cot"][i])) for i in ids}
    return crossfit(ids, subjects_sorted, THETA_GRID, corr_of)

def run_model(model):
    R = {a: load_rows(d) for a, d in ARM_DIRS[model].items()}
    ids = sorted(R["direct"])
    for a in ARMS:
        assert set(R[a]) == set(ids), f"{model}/{a} id mismatch"
    subjects_sorted = sorted({subject_of(i) for i in ids})
    assert len(subjects_sorted) == 49 and len(ids) == 980
    res, extra = {}, {}

    for a in ARMS:
        res[f"arm_{a}"] = macro({i: ok(R[a][i]) for i in ids}, ids)

    # V0 canonical: max over (conf, ok) tuples == verdict scripts' max(arms)[1]
    res["V0_canonical"] = macro(
        {i: max((conf(R[a][i]), ok(R[a][i])) for a in ARMS)[1] for i in ids}, ids)
    # V0 deployable tie-break + diagnostics
    wins = defaultdict(int)
    per_q = {}
    n_tie = n_tie_leak = 0
    for i in ids:
        cs = {a: conf(R[a][i]) for a in ARMS}
        mx = max(cs.values())
        tied = [a for a in ARMS if cs[a] == mx]
        if len(tied) > 1:
            n_tie += 1
            if len({ok(R[a][i]) for a in tied}) > 1:
                n_tie_leak += 1
        a = pick_deploy(R, i, ARMS)
        wins[a] += 1
        per_q[i] = ok(R[a][i])
    res["V0_deploy_tieCot"] = macro(per_q, ids)
    extra["V0_win_frac_deploy"] = {a: wins[a] / len(ids) for a in ARMS}
    extra["V0_conf_tie_frac"] = n_tie / len(ids)
    extra["V0_tie_correctness_disagree_frac"] = n_tie_leak / len(ids)
    extra["mean_ans_conf"] = {a: sum(conf(R[a][i]) for i in ids) / len(ids) for a in ARMS}
    extra["n_conf_none"] = {a: sum(1 for i in ids if R[a][i].get("ans_conf") is None) for a in ARMS}

    # V1 two-arm max-conf (deployable ties)
    for pair, name in [(["direct", "cot"], "V1_direct_cot"),
                       (["cot", "pp"], "V1_cot_pp"),
                       (["direct", "pp"], "V1_direct_pp")]:
        res[name] = macro({i: ok(R[pick_deploy(R, i, pair)][i]) for i in ids}, ids)

    # V2 cot-default with margin tau (cross-fit + transductive UB)
    cv, taus, tb_t, tb_a = crossfit(
        ids, subjects_sorted, TAU_GRID,
        lambda t: {i: bool(ok(R[v2_decide(R, i, t)][i])) for i in ids})
    res["V2_cotDefault_margin_cv"] = cv
    res["V2_bestTau_transductive_UB"] = tb_a
    extra["V2_fold_taus"] = taus
    extra["V2_best_tau_transductive"] = tb_t

    res["V3_rankCalibrated_transductive"] = v3_run(R, ids)
    res["V4_confWeightedVote"] = v4_run(R, ids)

    med = load_median_pgold(model)
    assert set(med) == set(subjects_sorted), f"{model} p_gold subjects mismatch"
    cv, thetas, tb_t, tb_a = v5_run(R, ids, subjects_sorted, med)
    res["V5_demoGated_cv"] = cv
    res["V5_bestTheta_transductive_UB"] = tb_a
    extra["V5_fold_thetas"] = thetas
    extra["V5_best_theta_transductive"] = tb_t
    extra["V5_n_subjects_direct_at_cv_thetas"] = {
        str(t): sum(1 for s in subjects_sorted if med[s] >= t) for t in sorted(set(thetas))}

    res["V6_oracle_perQuery_best3"] = macro(
        {i: any(ok(R[a][i]) for a in ARMS) for i in ids}, ids)
    by_sub = defaultdict(list)
    for i in ids:
        by_sub[subject_of(i)].append(i)
    res["V6_oracle_perSubject_bestFixedArm"] = sum(
        max(sum(ok(R[a][i]) for i in qs) / len(qs) for a in ARMS)
        for qs in by_sub.values()) / len(by_sub)

    if model in ALT_PP:
        A = load_rows(ALT_PP[model])
        extra["alt_pp_cand_k0_macro"] = macro({i: ok(A[i]) for i in ids}, ids)
        R2 = dict(R); R2["pp"] = A
        extra["alt_V0_canonical_with_cand_k0"] = macro(
            {i: max((conf(R2[a][i]), ok(R2[a][i])) for a in ARMS)[1] for i in ids}, ids)
    return res, extra

def main():
    out, diag = {}, {}
    for model in ["gm31", "min3", "q35", "lm8", "gm26", "ds", "q3"]:
        res, extra = run_model(model)
        out[model], diag[model] = res, extra
        print(f"\n===== {model} =====")
        for k, v in CANON_HARD.get(model, {}).items():
            got = round(res[k], 4)
            assert abs(got - v) < 5e-4, f"{model}/{k}: got {got:.4f} expected {v:.4f}"
        print("  [canonical-script reproduction: OK]")
        stale = {k: (v, round(res[k], 3)) for k, v in CONTEXT_TABLE.get(model, {}).items()
                 if abs(round(res[k], 3) - v) >= 5e-4}
        if stale:
            print("  [context-table values NOT matched (stale snapshot):] " +
                  ", ".join(f"{k}: context={v} current={g}" for k, (v, g) in stale.items()))
        for k, v in res.items():
            print(f"  {k:38s} {v:.4f}")
        print("  V0 win frac (deploy ties->cot): " +
              "  ".join(f"{a}={extra['V0_win_frac_deploy'][a]:.3f}" for a in ARMS))
        print(f"  conf-tie fraction: {extra['V0_conf_tie_frac']:.3f}  "
              f"(ties where arms disagree on correctness: {extra['V0_tie_correctness_disagree_frac']:.3f})")
        print("  mean ans_conf:  " + "  ".join(f"{a}={extra['mean_ans_conf'][a]:.4f}" for a in ARMS))
        print(f"  V2 fold taus: {extra['V2_fold_taus']}  transductive tau={extra['V2_best_tau_transductive']}")
        print(f"  V5 fold thetas: {extra['V5_fold_thetas']}  transductive theta={extra['V5_best_theta_transductive']}")
        if "alt_pp_cand_k0_macro" in extra:
            print(f"  [q35 alt pp=cand_k0: arm={extra['alt_pp_cand_k0_macro']:.4f} "
                  f"V0_canonical={extra['alt_V0_canonical_with_cand_k0']:.4f}]")
    payload = {m: {k: round(v, 6) for k, v in out[m].items()} for m in out}
    payload["_diagnostics"] = diag
    payload["_notes"] = {
        "V0_canonical": "max over (ans_conf or 0, ok) tuples per canonical verdict scripts; "
                        "tie-break prefers correct arm -> oracle-leaks on conf ties",
        "V0_deploy_tieCot": "same max-conf but deployable tie order cot>direct>pp",
        "q35_pp_arm": "q35_mmlu_ppsearch2 (canonical); banked cand_k0 in _diagnostics",
        "provenance": "min3 context baselines and q35 cot/pp context baselines are from a "
                      "pre-redo snapshot; canonical scripts on current source dirs "
                      "reproduce this table exactly (verified llmc-gpu-1 2026-09-13)",
    }
    with open(os.path.join(BASE, "variants_results.json"), "w") as f:
        json.dump(payload, f, indent=2)
    print("\nSaved:", os.path.join(BASE, "variants_results.json"))

if __name__ == "__main__":
    main()
