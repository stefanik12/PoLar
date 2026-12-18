"""The table scripts against the paper (dynroute/tables; VERIFICATION.md).

Each test recomputes a table from the bank and asserts that it differs from the paper's printed values in
EXACTLY the cells documented in VERIFICATION.md, with the cause next to each. A new discrepancy, or a
documented one that disappears, fails the test. Needs the full bank (dynroute/bank)."""
import pytest

from dynroute import bank

pytestmark = pytest.mark.skipif(not bank.exists("lm8_mmlu_direct"), reason="needs the full bank")


def differing(rows, paper, cols, tol=.0005):
    """{(row, column)} where the recomputed value and the paper's printed value differ by more than tol."""
    out = set()
    for label, vals in rows:
        for c, p in zip(cols, paper.get(label, [])):
            v = vals.get(c)
            t = tol.get(label, .0005) if isinstance(tol, dict) else tol
            if p is not None and v is not None and abs(v - p) > t:
                out.add((label, c))
    return out


def test_table6_all_selection_rules():
    from dynroute.tables import table6
    table = table6.compute()
    cols = table6.MODELS + ["avg", "ΔCoT", "+ on"]
    paper = {r: v + list(table6.PAPER_DELTA.get(r, (None, None))) for r, v in table6.PAPER.items()}
    assert differing(table.items(), paper, cols) == {
        ("Margin, CoT default", "lm8"),                    # .62449: printed .625 (double rounding)
        ("rank-calibrated confidence", "ds"),              # .32449: double rounding
        ("CoT (10k)", "q3"),                               # .72347: double rounding
        ("2-arm ConfSwitch {Direct,CoT}", "lm8"),          # .52347: double rounding
        ("Oracle, per query (3 arms)", "lm8"),             # .77347: double rounding
        ("ConfSwitch {Direct,CoT,Program}", "avg"),        # .6955: the paper averaged rounded cells
        ("Margin, CoT default", "ΔCoT"),                   # +.0195 printed +.019
        ("2-arm ConfSwitch {CoT,Program}", "ΔCoT"),        # -.0085 printed -.009
        ("Margin, Direct default, Program", "ΔCoT"),       # -.0188 printed -.018
        ("Margin, CoT default", "+ on"),                   # beats CoT on 4 models, printed 5 (§4.1 says four)
        ("2-arm ConfSwitch {CoT,Program}", "+ on"),        # beats CoT on 3 models, printed 2
    }


def test_table6_rules_over_three_arms_never_beat_their_oracle():
    """A rule that only chooses among Direct, CoT and Program cannot be right where all three are wrong."""
    from dynroute.tables import table6
    t = table6.compute()
    three_arm = [r for r in t if not r.startswith(("Oracle", "search", "soft-Vote10", "stable-candidate"))]
    for m in table6.MODELS:
        for rule in three_arm:
            assert t[rule][m] <= t["Oracle, per query (3 arms)"][m] + 1e-12, (rule, m)
        assert t["Oracle, per subject (best arm)"][m] <= t["Oracle, per query (3 arms)"][m]


def test_table1_main_results():
    from dynroute.tables import table1, table6, table7
    src = {6: table6.compute(), 7: table7.compute()}
    rows = [(r, src[t][name]) for r, (t, name) in table1.FROM.items()]
    assert differing(rows, table1.PAPER, table6.MODELS + ["avg"]) == {
        ("CoT (10k tokens)", "q3"), ("+ conf. margin (CoT default)", "lm8"), ("Oracle (per query, 3 arms)", "lm8"),
        ("ConfSwitch {Direct,CoT,Program}", "avg"),                                    # as in Table 6
        ("Dr.LLM (Heakl et al., 2025)", "gm26"), ("Dr.LLM (Heakl et al., 2025)", "avg"),    # 21-row snapshot
        ("PoLar (Li et al., 2026)", "gm26"), ("PoLar (Li et al., 2026)", "avg"),            # 480-row snapshot
    }


def test_table5_aggregation_ablation():
    from dynroute.tables import table5
    res = {m: table5.compute(m) for m in ("ds", "q3")}
    rows = [(k, {m: res[m][k] for m in res}) for k in table5.PAPER]
    assert differing(rows, table5.PAPER, ["ds", "q3"]) == {("CoT (10k tokens)", "q3")}   # double rounding
    assert res["q3"]["Vote15 (bagged, hard majority)"] == pytest.approx(.699, abs=5e-4)    # printed '–' in the paper


def test_table7_trained_baselines():
    from dynroute.tables import table7
    rows = list(table7.compute().items())
    assert differing(rows, table7.PAPER, table7.MODELS + ["avg"], tol={"  realized capacity": .005}) == {
        ("Dr.LLM, few-shot", "gm26"), ("Dr.LLM, few-shot", "avg"),                    # snapshot of a running arm
        ("PoLar predictor, few-shot", "gm26"), ("PoLar predictor, few-shot", "avg"),  # snapshot of a running arm
    }


def test_table8_olmo_trajectory():
    from dynroute.tables import table8
    from dynroute.tables.ladders import OLMO, rung
    rows = [(label, rung(tag)) for label, tag in OLMO]
    assert differing(rows, table8.PAPER, table8.COLS) == {
        ("stage-1, 5%", "null"),                   # computed with the standard pass held fixed
        ("stage-1, 15%", "hinds."), ("stage-1, 15%", "null"),   # computed before candidates 7-9 finished
        ("stage-1, 25%", "Δvote"), ("stage-1, 50%", "Δvote"), ("stage-1, 100%", "Δvote"), ("DPO", "Δvote"),
        # ^ Δvote subtracted a Direct scored by answer match only
        ("SFT", "null"),                           # .98250: rounding
    }


def test_table9_smollm3_trajectory_differs_only_by_double_rounding():
    from dynroute.tables import table9
    from dynroute.tables.ladders import SMOL, APERTUS, rung
    rows = [(label, rung(tag)) for label, tag in SMOL]
    diff = differing(rows, table9.PAPER, table9.COLS)
    assert diff == {("stage-1, 5%", "Program"), ("stage-1, 5%", "hinds."), ("stage-1, 15%", "hinds."),
                    ("stage-1, 15%", "transf. - Direct"), ("stage-1, 25%", "luck"), ("stage-1, 50%", "transf.")}
    for label, c in diff:                          # each is within one unit of the third decimal
        v = dict(rows)[label][c]
        assert abs(v - table9.PAPER[label][table9.COLS.index(c)]) <= .0011
    apertus = [(r, rung(tag)) for r, tag in APERTUS[:3]]
    assert differing(apertus, table9.APERTUS_TEXT, table9.COLS) == set()


def test_common_fmt_prints_three_decimals_without_leading_zero():
    from dynroute.tables.common import fmt
    assert [fmt(.1234), fmt(-.0186), fmt(20.8), fmt(13.92), fmt(46), fmt(None)] == \
        [".123", "-.019", "20.800", "13.920", "46", "–"]


def test_common_show_marks_differing_cells(capsys):
    from dynroute.tables.common import show
    show("T", ["a", "b"], [("row", {"a": .5, "b": .25})], {"row": [.5, .3]})
    out = capsys.readouterr().out
    assert ".250 (.300)" in out and "1 cell(s) differ" in out
