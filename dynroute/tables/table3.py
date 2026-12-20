"""Table 3 (§5, Appendix G): (a) what helpful programs are and do; (b) the trace of a helpful cycle at the
decision points of chain-of-thought.

    python -m dynroute.tables.table3          (needs numpy; torch for the PU row; see below for host data)

Each paper cell is one row; the label says what the number is AS IT WAS COMPUTED, with [brackets] where
that differs from the paper's wording. Bank inputs (dynroute/bank, derived by checks/check_analysis_bank.py):
  t3_gsm8k_search     DeepSeek-R1-7B direct-answer MCTS: 7,473 GSM8K-train problems; programs of test 0-99
  t3_arc_programs     ARC-AGI-1 programs verified on held-out orderings, and the search-rejected ones
  t3_loop_scan        fixed-cycle scan, 161 routes x 150 GSM8K test problems
  t3_validity_scorer  stored outputs of the 31-feature scorer runs (feature_analysis.py, feature_pu.py)
  t3_mmlu_search      rows of the MMLU / Qwen3.5-9B decision-point searches (search_cycle_in_cot.py)
Host inputs (too large for the bank; rows needing them print '–' when the variable is unset):
  DYNROUTE_MMLU       dir with b3_mmlu_q35_queries_{all,cotprompt,graded}.npz (C + meta per cycle) and
                      id_traj/<cache_key>.npy, the standard-pass trajectories of the 32 items
                      (llmc-gpu-2:/data/llmc-michal/PP2/paper_verify/t34/mmlu/in; originals in
                      llmc-gpu-1:/data/llmc-michal/out, trajectories in b3_hs_cache_mmlu)
  DYNROUTE_MMLU_TP    llmc-gpu-1:/data/llmc-michal/out (b3_mmlu_tp_anchors3/, 7.6 GB, and b3_mmlu_q35_tp/)
  DYNROUTE_PU_MATRIX  the cached feature matrix pu_matrix.json (mdx:~/polar_out; copy on gpu-2 .../t34/kl)

As it ran, against the paper's text:
- "fix direction generic" and "repair decodable" (3a) are Qwen3.5-9B on MMLU (direct prompt), not
  DeepSeek / GSM8K as the caption says; labels there are the SIGN OF THE GOLD-MARGIN CHANGE, not answer flips.
- GSM8K "repairs containing a repeat" counts all 634 valid non-standard programs of test problems 0-99,
  including the 28 problems the standard pass already solves (repairing programs only: next row).
- ARC ".00" is layer 27 alone (0 of 56); the band "last two" (L26-27) gives .027, the rejected .14 is L26-27.
- the fixed-cycle means pool different route sets per pass count (analysis.accuracy_by_passes).
- the validity scorer's .804 / .758 come from a 6,828 / 2,221-row matrix that was never stored (GPU
  extraction); the PU .805 from a different, cached 12,271 / 3,013-row matrix; Appendix F's ".85" is yet
  another run (train_edit_scorer v5).
- 3(b) offset-0 excess: a difference of argmax-at-own-block FREQUENCIES over 380 whole chains of 95 items
  (not the 213 split prefixes of the caption); both values use residualised queries, the second adds
  centred candidates. "≈9.5 dims" is the top-1122-coordinate block. "within item" for chains that succeed
  prints the pooled estimate; the within-item one is in the footnote.
- 3(b) GSM1k column: raw data lost (see GSM1K below).
"""
import gzip
import json
import os

import numpy as np

from .. import analysis as A
from ..analysis_extract import cache_key
from ..bank import BANK
from .common import show

ARC_D = GSM_D = 28                                  # DeepSeek-R1-Distill-Qwen-7B layers
MMLU = os.environ.get("DYNROUTE_MMLU")
MMLU_TP = os.environ.get("DYNROUTE_MMLU_TP")
PU = os.environ.get("DYNROUTE_PU_MATRIX")

PAPER_A = {
    "GSM8K: misses of the standard pass repaired by some program": .61,
    "GSM8K: oracle, some program correct": .70,
    "GSM8K: standard pass": .245,
    "GSM8K: valid transitions (App. G)": 106129,
    "GSM8K test 0-99: valid programs with a repeat [all valid, not only repairs]": .99,
    "GSM8K test 0-99: valid non-standard programs": 634,
    "GSM8K test 0-99: of which pure skips": 6,
    "GSM8K test 0-99: repairing programs only, share with a repeat": None,
    "ARC: verified repairs": 56,
    "ARC: verified repairs with a repeat": 56,
    "ARC: verified repairs that are pure skips": 0,
    "ARC repairs: share cycling layers 1-2": .82,
    "ARC repairs: share cycling layers 11-18": .31,
    "ARC repairs: share cycling layers 26-27 [paper .00 = layer 27 alone]": .00,
    "ARC repairs: share cycling layer 27": None,
    "ARC rejected: share cycling layers 1-2": .62,
    "ARC rejected: share cycling layers 11-18": .15,
    "ARC rejected: share cycling layers 26-27": .14,
    "ARC repairs: loop blocks run twice (not three times)": None,
    "ARC rejected: loop blocks run twice": None,
    "fixed cycle, 1 extra pass": .258,
    "fixed cycle, 2 extra passes": .192,
    "fixed cycle, 3 extra passes": .115,
    "fixed cycle, 4 extra passes": .070,
    "fixed cycle scan: standard pass": .300,
    "validity scorer, linear, test AUC (App. G .804)": .804,
    "validity scorer, MLP, test AUC": .758,
    "validity scorer, positive-unlabelled (pi=.15), test AUC [other matrix]": .805,
    "  same, recomputed from the cached matrix": .805,
    "validity scorer: largest |ΔAUC| of a family ablation": .002,
    "cos(C, same block's first-pass update) [Qwen3.5/MMLU]": .65,
    "cos(C, other block's update) [Qwen3.5/MMLU]": .09,
    "cos(mean helpful C, mean harmful C) (App. G) [graded set]": .98,
    "  (all-cycles set used by the rows above)": None,
    "per-problem probe AUC [Qwen3.5/MMLU, all cycles of a problem]": .76,
    "per-problem probe, labels permuted": .51,
    "per-problem probe from block position (b0, width)": .612,
    "per-problem probe from ||C||": .527,
    "probe across depth halves": .54,
    "probe across problems (item-grouped CV, graded set)": .55,
}
PAPER_B = {  # MMLU / Qwen3.5-9B, GSM1k / DeepSeek-R1 7B (printed to 2-3 decimals; tolerance .005)
    "offset-0 excess [uncentred candidates; paper 'raw']": [.17, .17],
    "offset-0 excess [centred candidates; paper 'residualised']": [.25, .18],
    "effective dims [top-1122 coordinates], 1,902 helpful cycles": [9.5, None],
    "  variance share of the first direction": [.29, None],
    "  variance share of the first 5 directions": [.55, None],
    "top-64 coordinates shared between two items, / 64 (paper 20.8; chance 1)": [20.8 / 64, None],
    "helpful - harmful offset-0 excess, paired within item": [-.04, .004],
    "  CI low": [-.09, -.07],
    "  CI high": [.01, .08],
    "succeeding - failing chains, S1 excess [pooled, not within item]": [.003, -.001],
    "  CI low ": [-.008, -.005],
    "  CI high ": [.014, .003],
    "fix-break vs correct-wrong at the branching token (excess cos)": [None, None],
    "  CI high (paper: bound ≤ .0025)": [.0025, None],
    "  cases at that anchor (paper: 1.3M = all 18 anchors)": [None, None],
    "cos(C direct prompt, C CoT prompt), median": [.07, None],
    "per-problem probe on the CoT prompt, AUC": [.75, None],
}
TWO_DECIMALS = [k for k in PAPER_A if k.startswith(("GSM8K: misses", "GSM8K: oracle", "GSM8K test 0-99: valid programs",
                                                     "ARC repairs: share", "ARC rejected: share", "cos(", "per-problem probe AUC",
                                                     "per-problem probe, labels", "probe across"))]   # printed to 2 decimals
GSM1K = ("GSM1k / DeepSeek-R1 7B column: raw data lost (CoT generations, anchor states and search outputs were in "
         "mdx:/data/IKOU/experiments/0371_aimo/PoLar/branch3, deleted; no copy exists). Per "
         "reports/gsm/branch3-cycle-cot-alignment.md the paper's +.17/+.18 are the superseded Jul-30 run "
         "(final k=32 run: +.149/+.167); +.004 is the final run's centred fix-break (unpaired); -.001 the final "
         "run's raw within-problem S1 difference.")


def load(name):
    """A gzipped JSON input from the bank."""
    return json.load(gzip.open(f"{BANK}/{name}.json.gz", "rt"))


def queries(kind):
    """Host input: the cycle perturbations of one query set ("all", "cotprompt" or "graded").
    Returns C: (n cycles, hidden size) and meta: one dict per row of C (id, direction "fix"/"break", b0, ...)."""
    z = np.load(f"{MMLU}/b3_mmlu_q35_queries_{kind}.npz", allow_pickle=True)
    return z["C"], json.loads(str(z["meta"]))


def table_a():
    """Table 3(a). Returns ({row label: value, None where the input is unavailable}, the validity scorer's first
    stored weight as (feature, standardised weight))."""
    r = dict.fromkeys(PAPER_A)
    g = load("t3_gsm8k_search")
    # train rows: [problem id, standard pass correct, number of valid transitions found by the search]
    rates = A.repair_rates([(ok, nv) for _, ok, nv in g["train"]])
    r["GSM8K: misses of the standard pass repaired by some program"] = rates["repaired"]
    r["GSM8K: oracle, some program correct"] = rates["oracle"]
    r["GSM8K: standard pass"] = rates["standard"]
    r["GSM8K: valid transitions (App. G)"] = rates["valid"]
    # test100 rows: [problem id, standard pass correct, its valid non-standard programs]; all programs pooled
    progs = [p for _, _, ps in g["test100"] for p in ps]
    share, kinds = A.repeat_share(progs, GSM_D)          # share with a repeat, and counts per program kind
    r["GSM8K test 0-99: valid programs with a repeat [all valid, not only repairs]"] = share
    r["GSM8K test 0-99: valid non-standard programs"] = len(progs)
    r["GSM8K test 0-99: of which pure skips"] = kinds["skip"]
    # programs of the problems the standard pass misses (every valid program there is a repair)
    r["GSM8K test 0-99: repairing programs only, share with a repeat"] = A.repeat_share(
        [p for _, ok, ps in g["test100"] if not ok for p in ps], GSM_D)[0]

    arc = load("t3_arc_programs")                        # {"repairs"|"preserving"|"rejected": {task: [path]}}
    rep, rej = [[p for ps in arc[k].values() for p in ps] for k in ("repairs", "rejected")]   # pooled over tasks
    share, kinds = A.repeat_share(rep, ARC_D)
    r["ARC: verified repairs"] = len(rep)
    r["ARC: verified repairs with a repeat"] = kinds["loop"] + kinds["mix"]
    r["ARC: verified repairs that are pure skips"] = kinds["skip"]
    for who, P in (("repairs", rep), ("rejected", rej)):
        # band_share: per layer of the band, share of programs running it more than once; mean over the band
        r[f"ARC {who}: share cycling layers 1-2"] = A.band_share(P, [1, 2])
        r[f"ARC {who}: share cycling layers 11-18"] = A.band_share(P, range(11, 19))   # layers 11..18 inclusive
    r["ARC repairs: share cycling layers 26-27 [paper .00 = layer 27 alone]"] = A.band_share(rep, [26, 27])
    r["ARC repairs: share cycling layer 27"] = A.band_share(rep, [27])
    r["ARC rejected: share cycling layers 26-27"] = A.band_share(rej, [26, 27])
    r["ARC repairs: loop blocks run twice (not three times)"] = A.two_pass_share(rep)
    r["ARC rejected: loop blocks run twice"] = A.two_pass_share(rej)

    scan = load("t3_loop_scan")                          # [{id, type, count, n_correct, n, ...}] per route
    by = A.accuracy_by_passes(scan)                      # {number of passes of the block: mean route accuracy}
    for c, name in ((2, "1 extra pass"), (3, "2 extra passes"), (4, "3 extra passes"), (5, "4 extra passes")):
        r[f"fixed cycle, {name}"] = by[c]                # c passes = c - 1 extra passes
    full = next(x for x in scan if x["type"] == "full")  # the standard-pass route of the scan
    r["fixed cycle scan: standard pass"] = full["n_correct"] / full["n"]

    v = load("t3_validity_scorer")
    fa = v["feature_analysis"]                           # stored output of feature_analysis.py
    r["validity scorer, linear, test AUC (App. G .804)"] = fa["A_linear"]["test"]
    r["validity scorer, MLP, test AUC"] = fa["B_mlp"]["test"]
    r["validity scorer, positive-unlabelled (pi=.15), test AUC [other matrix]"] = v["feature_pu"]["pi=0.15"]["best"]["test_auc"]
    if PU:
        m = json.load(open(PU))
        # nnPU with class prior .15 on the cached matrix; [1] = best test AUC over the evaluations (as "best" above)
        r["  same, recomputed from the cached matrix"] = A.nnpu_auc(m["Xtr"], m["Ytr"], m["Xte"], m["Yte"], .15)[1]
    r["validity scorer: largest |ΔAUC| of a family ablation"] = max(abs(x["dAUC"]) for x in fa["ablations"].values())
    top = fa["weights"][0]                               # (feature, weight) with the largest |weight| (stored sorted by |weight|)

    if MMLU:
        C, meta = queries("all")
        C = C.astype(np.float64)
        traj_dir = os.environ.get("DYNROUTE_MMLU_TRAJ", f"{MMLU}/id_traj")   # override for the trajectory dir
        # per item: its standard-pass trajectory (identity program of Qwen3.5-9B's 32 layers), file named by cache_key
        traj = {i: np.load(f"{traj_dir}/{cache_key(i, list(range(32)))}.npy").astype(np.float64)
                for i in {m['id'] for m in meta}}
        same, other = A.first_pass_cosines(C, meta, traj, 32)   # per cycle; blocks starting at layer 0 left out
        r["cos(C, same block's first-pass update) [Qwen3.5/MMLU]"] = float(np.median(same))
        r["cos(C, other block's update) [Qwen3.5/MMLU]"] = float(np.median(other))
        Cg, mg = queries("graded")
        hg = np.array([m["direction"] == "fix" for m in mg])   # helpful (fix) vs harmful (break) cycles
        r["cos(mean helpful C, mean harmful C) (App. G) [graded set]"] = A.class_mean_cosine(Cg.astype(np.float32), hg)
        r["  (all-cycles set used by the rows above)"] = A.class_mean_cosine(C, np.array([m["direction"] == "fix" for m in meta]))
        # per-problem AUCs (problems with >= 30 cycles and both labels): probe on C, label-permuted, (b0, width)
        real, perm, geo = A.within_problem_probe(C, meta)
        norm, cross, _ = A.size_and_depth_checks(C, meta)   # ||C|| alone; probe across depth halves; _ = reference
        # medians over problems; nanmedian skips problems whose CV gave no AUC
        r["per-problem probe AUC [Qwen3.5/MMLU, all cycles of a problem]"] = float(np.nanmedian(real))
        r["per-problem probe, labels permuted"] = float(np.nanmedian(perm))
        r["per-problem probe from block position (b0, width)"] = float(np.nanmedian(geo))
        r["per-problem probe from ||C||"] = float(np.nanmedian(norm))
        r["probe across depth halves"] = float(np.nanmedian(cross))
        # ridge probe trained on some problems' cycles, tested on unseen problems (folds grouped by item id)
        r["probe across problems (item-grouped CV, graded set)"] = A.across_problem_auc(
            Cg.astype(np.float32), hg, np.array([m["id"] for m in mg]))
    return r, top


def table_b():
    """Table 3(b), MMLU / Qwen3.5-9B column. Returns ({row label: value, None where the input is unavailable},
    the within-item S1 contrast (estimate, (CI low, CI high), n problems) for the footnote, and
    (participation ratio, first-direction share, first-five share) on all coordinates, or None without MMLU)."""
    r = dict.fromkeys(PAPER_B)
    s = load("t3_mmlu_search")                           # {"raw"|"centered"|"graded_raw": [search rows]}
    for name, label in (("raw", "offset-0 excess [uncentred candidates; paper 'raw']"),
                        ("centered", "offset-0 excess [centred candidates; paper 'residualised']")):
        rows = A.offset_fields(s[name])                  # adds at0_excess and S1_excess to every row
        # helpful (fix) cycles not starting at layer 0, as filtered in mmlu_tp_analysis.py; [0] = the mean over
        # problems of the per-problem mean (CI and count dropped)
        r[label] = A.cluster_mean_ci([x for x in rows if x["direction"] == "fix" and x["b0"] > 0], "at0_excess")[0]
    d, (lo, hi), _ = A.helpful_minus_harmful(A.offset_fields(s["graded_raw"]))   # _ = number of items
    r["helpful - harmful offset-0 excess, paired within item"], r["  CI low"], r["  CI high"] = d, lo, hi
    fx = [x for x in A.offset_fields(s["raw"]) if x["direction"] == "fix"]       # helpful cycles, all b0
    d, (lo, hi), _ = A.success_contrast(fx, "S1_excess", paired=False)       # pooled over problems
    r["succeeding - failing chains, S1 excess [pooled, not within item]"], r["  CI low "], r["  CI high "] = d, lo, hi
    within = A.success_contrast(fx, "S1_excess", paired=True)   # problems with chains of both outcomes only

    if MMLU:
        C, meta = queries("all")
        C = C.astype(np.float64)
        fix = np.array([m["direction"] == "fix" for m in meta])   # row mask of the helpful cycles
        # participation ratio and variance shares of the helpful C on their 1122 highest-energy coordinates
        r["effective dims [top-1122 coordinates], 1,902 helpful cycles"], r["  variance share of the first direction"], \
            r["  variance share of the first 5 directions"] = A.top_block_dims(C[fix])
        # [0] = mean overlap of two items' top-64 coordinates (index 1: chance level); / 64 as a share
        r["top-64 coordinates shared between two items, / 64 (paper 20.8; chance 1)"] = A.top_coordinate_overlap(
            C[fix], np.array([m["id"] for m in meta])[fix])[0] / 64
        Cc, mc = queries("cotprompt")                    # the same cycles under the CoT prompt
        r["cos(C direct prompt, C CoT prompt), median"] = float(np.median(A.prompt_cosines(C, meta, Cc.astype(np.float64), mc)))
        # [0] = per-problem probe AUCs; min_test=0 as cot_label_probe.py ran it
        r["per-problem probe on the CoT prompt, AUC"] = float(np.nanmedian(
            A.within_problem_probe(Cc.astype(np.float64), mc, min_test=0)[0]))
        full = A.full_dims(C[fix])                       # footnote: all coordinates instead of the top-1122 block
    if MMLU and MMLU_TP:
        C32, meta = queries("all")
        # manifest: one record per anchor-state file (key, pid, chain, split, cont, correct, anchor_kind)
        man = [json.loads(l) for l in open(f"{MMLU_TP}/b3_mmlu_tp_anchors3/manifest.jsonl")]
        # ids[(item, chain, split index, continuation index)] = token ids of that continuation, from the tp shards
        ids = {}
        for f in sorted(os.listdir(f"{MMLU_TP}/b3_mmlu_q35_tp")):
            if f.startswith("tp.shard"):
                for line in open(f"{MMLU_TP}/b3_mmlu_q35_tp/{f}"):
                    x = json.loads(line)
                    for si, sp in enumerate(x.get("splits") or []):   # chains without splits contribute nothing
                        for ci, c in enumerate(sp["conts"]):
                            ids[(x["id"], x["chain"], si, ci)] = c["ids"]
        # anchor states are loaded lazily by key; ["div"] = the first anchor at or after the token where the two
        # continuations differ
        res = A.decision_point_alignment(C32.astype(np.float32), meta, man, lambda k: np.load(
            f"{MMLU_TP}/b3_mmlu_tp_anchors3/{k}.npy").astype(np.float32), ids)["div"]
        r["fix-break vs correct-wrong at the branching token (excess cos)"] = res["excess"]
        r["  CI high (paper: bound ≤ .0025)"] = res["ci"][1]
        r["  cases at that anchor (paper: 1.3M = all 18 anchors)"] = res["cases"]
    return r, within, (full if MMLU else None)


if __name__ == "__main__":
    a, top = table_a()
    show("Table 3(a): what helpful programs are and do", ["value"],
         [(k, {"value": v}) for k, v in a.items()], {k: [v] for k, v in PAPER_A.items()},
         tol={k: .005 for k in TWO_DECIMALS})    # rows the paper prints to 2 decimals; others the default .0005
    print(f"   validity scorer's largest standardised weight: {top[0]} ({top[1]:+.2f}) [paper: KL proximity]")
    b, within, full = table_b()
    show("Table 3(b): the trace of a helpful cycle in chain-of-thought", ["MMLU/Qwen3.5-9B", "GSM1k (raw data lost)"],
         [(k, {"MMLU/Qwen3.5-9B": v}) for k, v in b.items()], PAPER_B,
         # .005 for every row; .05 for the dimension count, which the paper prints as "≈9.5"
         tol={**dict.fromkeys(PAPER_B, .005), "effective dims [top-1122 coordinates], 1,902 helpful cycles": .05})
    # within = (estimate, (CI low, CI high), number of problems)
    print(f"   within item (mixed problems only): {within[0]:+.4f} [{within[1][0]:+.4f}, {within[1][1]:+.4f}], n={within[2]}")
    if full:                                             # None without DYNROUTE_MMLU
        print(f"   all 4,096 coordinates instead of the top-1122 block: PR {full[0]:.1f}, "
              f"first direction {full[1]:.1%}, first five {full[2]:.1%}")
    print("   " + GSM1K)
