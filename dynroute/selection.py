"""Selection rules over answer arms (paper §3.3-3.4, Appendix B "Selection variants").

An *arm* is a dict  query id -> row  with at least  answer, gt, ans_conf  (one row per MMLU test query,
id "<subject>-test<n>-ord0"); `ok(row)` says whether its answer is correct. Every rule below returns
{query id: correct?}, and `macro` turns that into the paper's macro accuracy (mean over the 49 subjects
of the per-subject accuracy over 20 queries).

    conf_switch    answer with the arm of highest confidence (Eq. 2); ties: CoT > Direct > Program
    margin         keep a default arm; a challenger takes the query only if its confidence is at least
                   the default's + tau; tau chosen by 5-fold cross-fitting over subjects (`crossfit`)
    conf_vote      sum the confidences of arms that give the same (normalised) answer; ties -> CoT
    rank_switch    conf_switch on per-arm confidence percentiles instead of raw confidences
    oracle         correct if any arm is (per query), or the best single arm per subject
"""
import bisect
import math
from collections import defaultdict

TIE_ORDER = ["cot", "direct", "pp"]                 # deployable tie-break of ConfSwitch
TAU_GRID = [0, .001, .002, .005, .01, .02, .05, .1, .2, .5]   # Margin's tau values, ascending (lowest wins ties)
N_FOLDS = 5                                         # cross-fitting folds over subjects


def normalize(s):
    """Answer normalisation of Appendix B: whitespace, surrounding quotes/brackets, trailing period, case."""
    # collapse whitespace -> strip quotes/brackets at both ends -> drop a trailing period -> lower-case
    return " ".join(str(s or "").split()).strip().strip("'\"[]").rstrip(".").lower()


def exact_match(ans, gold):
    """The run-time `correct` field of every arm: equal after removing all whitespace."""
    return bool(ans) and "".join(str(ans).split()) == "".join(str(gold).split())


def ok(row):
    """A row is correct if its run-time exact match says so, or its normalised answer equals the gold."""
    return bool(row and (row.get("correct") or (normalize(row.get("answer")) and normalize(row.get("answer")) == normalize(row.get("gt")))))


def conf(row):
    """Confidence of a row's answer (Eq. 2); a missing confidence (no answer) counts as 0."""
    return float(row.get("ans_conf") or 0)


def subject(qid):
    """Subject of a query id: 'anatomy-test3-ord0' and 'anatomy-fit3-ord0' -> 'anatomy'."""
    return qid.split("-test")[0] if "-test" in qid else qid.split("-fit")[0]


def macro(hit, subjects=None):
    """Mean over subjects of per-subject accuracy. hit: {query id: bool}; subjects: restrict to these."""
    by = defaultdict(list)
    for q in sorted(hit):            # sorted ids: the summation order of the original scorers, which matters
        if subjects is None or subject(q) in subjects:   # when cross-fitting breaks exact ties between parameters
            by[subject(q)].append(hit[q])
    return math.fsum(sum(v) / len(v) for v in by.values()) / len(by)   # exact sum: ties stay ties


def arm_hits(arm):
    """{query id: correct?} of a single arm."""
    return {q: ok(r) for q, r in arm.items()}


def tie_order(names):
    """The arms in tie-break order: TIE_ORDER first, then any other arm in the order given."""
    return [a for a in TIE_ORDER if a in names] + [a for a in names if a not in TIE_ORDER]


def conf_switch(arms, names=None):
    """arms: {name: arm}. Highest confidence wins; ties broken by TIE_ORDER. A missing confidence counts as 0.
    (Here and below, max() returns the first of several equal maxima, which implements the tie order.)"""
    names = names or list(arms)
    order = tie_order(names)
    pick = lambda q: max(order, key=lambda a: conf(arms[a][q]))   # the arm that answers query q
    return {q: ok(arms[pick(q)][q]) for q in arms[names[0]]}


def margin(arms, default, challengers, tau):
    """Default arm unless the most confident challenger is >= default confidence + tau.
    Among challengers the first listed wins confidence ties (direct before pp)."""
    out = {}
    for q in arms[default]:
        best = max(challengers, key=lambda a: conf(arms[a][q]))      # the most confident challenger
        # it takes the query only if its confidence clears the default's by tau (>=, as run)
        out[q] = ok(arms[best][q] if conf(arms[best][q]) >= conf(arms[default][q]) + tau else arms[default][q])
    return out


def folds(subjects, n=N_FOLDS):
    """{subject: fold}: subject names sorted as strings and dealt round-robin (49 subjects -> 10,10,10,10,9)."""
    return {s: i % n for i, s in enumerate(sorted(subjects))}


def crossfit(hits_of, grid=TAU_GRID, n_folds=N_FOLDS):
    """Out-of-fold macro accuracy of a one-parameter rule. hits_of(param) -> {query: bool}.
    Subjects are dealt into folds (`folds`); on each training split the parameter with the best macro
    accuracy is chosen (the first, i.e. lowest, grid value on ties) and applied to the held-out subjects.
    Returns (accuracy, the parameter chosen for each fold)."""
    hits = {g: hits_of(g) for g in grid}                       # the rule's outcome under every parameter value
    fold = folds({subject(q) for q in hits[grid[0]]}, n_folds)
    subs = sorted(fold)
    out, chosen = {}, []
    for f in range(n_folds):
        train = {s for s in subs if fold[s] != f}              # every subject outside fold f
        best = max(grid, key=lambda g: macro(hits[g], train))  # best on the training subjects; first of equals
        chosen.append(best)
        out.update({q: h for q, h in hits[best].items() if fold[subject(q)] == f})   # applied to fold f only
    return macro(out), chosen                                  # macro accuracy of the out-of-fold outcomes


def rank_switch(arms, names=None):
    """ConfSwitch on mid-rank percentiles of each arm's confidences (transductive over the test set)."""
    names = names or list(arms)
    pct = {}
    for a in names:
        cs = sorted(conf(r) for r in arms[a].values())        # all confidences of arm a over the test set
        # mid-rank percentile: (number of smaller values + half the number of equal values) / n
        rank = lambda c: (bisect.bisect_left(cs, c) + .5 * (bisect.bisect_right(cs, c) - bisect.bisect_left(cs, c))) / len(cs)
        pct[a] = {q: rank(conf(r)) for q, r in arms[a].items()}
    order = tie_order(names)
    # the arm with the highest percentile answers; equal percentiles follow the tie order
    return {q: ok(arms[max(order, key=lambda a: pct[a][q])][q]) for q in arms[names[0]]}


def conf_vote(arms, names=None, fallback="cot"):
    """Confidence-weighted vote over the arms' normalised answers; tie or no answer -> fallback arm."""
    names = names or list(arms)
    out = {}
    for q in arms[names[0]]:
        votes = defaultdict(float)
        for a in names:
            if normalize(arms[a][q].get("answer")):              # empty answers do not vote
                votes[normalize(arms[a][q].get("answer"))] += conf(arms[a][q])
        top = [w for w, v in votes.items() if v == max(votes.values(), default=None)]   # answers with the top total
        # a unique winner is right if any arm that gave it is right; a tie or no vote -> the fallback arm's answer
        out[q] = (any(ok(arms[a][q]) for a in names if normalize(arms[a][q].get("answer")) == top[0])
                  if len(top) == 1 else ok(arms[fallback][q]))
    return out


def vote(members, gold, weight, soft=None):
    """Weighted majority over member arms (Vote15 / soft-Vote15 / soft-Vote10).
    members: list of arms; gold: {query: gold answer}; weight(subject, m) -> member weight.
    soft: None = hard vote; otherwise each vote is also multiplied by the member's confidence in its
    answer, with `soft` used where the confidence is missing (0 for soft-Vote15, 1 for soft-Vote10, as they ran).
    Empty answers do not vote; ties go to the earliest member; correct iff winner == gold (normalised)."""
    out = {}
    for q, g in gold.items():
        votes = defaultdict(float)
        for m, arm in enumerate(members):
            row = arm.get(q) or {}                             # a member may lack the query
            a = normalize(row.get("answer"))
            if a:
                # member weight, times its confidence for soft votes (`soft` where the confidence is missing)
                votes[a] += weight(subject(q), m) * (1 if soft is None else float(row.get("ans_conf") or soft))
        # max() over the dict returns the first answer to reach the top total, i.e. the earliest member's
        out[q] = bool(votes) and max(votes, key=votes.get) == normalize(g)
    return out


def transferable(draw1, draw2):
    """Transferable Oracle (§3.4): correct if some arm is right in BOTH independent draws.
    draw1, draw2: lists of arms in the same order (draw 2 may hold only draw-1 winners)."""
    # the same arm (a1, a2 at the same position) must be right in both draws; a missing draw-2 row counts as wrong
    return {q: any(ok(a1[q]) and ok(a2.get(q)) for a1, a2 in zip(draw1, draw2)) for q in draw1[0]}


def independence_null(arms, reps=20, seed=7):
    """Hindsight oracle of independent answerers with the same per-subject accuracies: every arm's
    correctness is shuffled over the queries of each subject (20 repetitions, one shared RNG)."""
    import random
    rng, qs = random.Random(seed), sorted(arms[0])
    by = defaultdict(list)                                     # subject -> its query ids
    for q in qs:
        by[subject(q)].append(q)
    hit = [{q: ok(a.get(q)) for q in qs} for a in arms]        # per arm: query -> correct?
    res = []
    for _ in range(reps):
        perm = []                                              # per arm: query -> the query whose outcome it gets
        for _a in arms:
            p = {}
            for ids in by.values():                            # permute within each subject only
                sh = ids[:]
                rng.shuffle(sh)
                p.update(zip(ids, sh))
            perm.append(p)
        # oracle over the shuffled arms: query q is covered if any arm is right on its permuted query
        res.append(macro({q: any(h[p[q]] for h, p in zip(hit, perm)) for q in qs}))
    return sum(res) / reps                                     # mean over the repetitions


def oracle_query(arms, names=None):
    """Per-query hindsight oracle (§3.4): {query id: True if any of the arms is right}."""
    names = names or list(arms)
    return {q: any(ok(arms[a][q]) for a in names) for q in arms[names[0]]}


def oracle_subject(arms, names=None):
    """Macro accuracy of picking, per subject, the single best arm (with hindsight)."""
    names = names or list(arms)
    by = defaultdict(list)
    for q in arms[names[0]]:
        by[subject(q)].append(q)
    # per subject: the accuracy of the best arm on that subject; then the mean over subjects
    return sum(max(sum(ok(arms[a][q]) for q in qs) / len(qs) for a in names) for qs in by.values()) / len(by)
