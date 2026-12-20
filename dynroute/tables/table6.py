"""Table 6: all arms and selection rules on MMLU for the seven models (Appendix B).

    python -m dynroute.tables.table6
Columns: the seven models, their average, the average minus always-CoT (ΔCoT) and the number of models
on which the rule beats always-CoT ("+ on"). Rules are defined in tables/mmlu7.py and selection.py.
"""
from statistics import mean

from .common import show
from .mmlu7 import MODELS, rules

PAPER = {  # ds lm8 min3 q3 q35 gm26 gm31 avg
    "Margin, CoT default": [.327, .625, .627, .750, .841, .893, .922, .712],
    "rank-calibrated confidence": [.325, .561, .637, .750, .838, .885, .905, .700],
    "demonstration-gated regime": [.292, .626, .618, .734, .823, .887, .909, .698],
    "ConfSwitch {Direct,CoT,Program}": [.329, .524, .628, .750, .837, .886, .915, .696],
    "Margin, Direct default, CoT/Program": [.332, .518, .627, .741, .833, .886, .915, .693],
    "CoT (10k)": [.294, .629, .554, .724, .823, .895, .929, .692],
    "confidence-weighted vote": [.334, .571, .643, .753, .811, .846, .887, .692],
    "2-arm ConfSwitch {Direct,CoT}": [.289, .524, .624, .752, .842, .887, .915, .690],
    "2-arm ConfSwitch {CoT,Program}": [.342, .509, .606, .692, .836, .886, .917, .684],
    "Margin, Direct default, Program": [.309, .508, .632, .748, .795, .841, .883, .674],
    "Direct": [.242, .497, .618, .747, .795, .842, .882, .660],
    "stable-candidate Program": [.302, .439, .604, .665, .761, .838, .886, .642],
    "Program (arg-max)": [.310, .438, .604, .614, .766, .838, .886, .637],
    "soft-Vote10 (one search's top-10)": [.298, .506, .533, .659, .674, .838, .886, .628],
    "Oracle, per query (3 arms)": [.530, .774, .783, .855, .901, .928, .943, .816],
    "Oracle, per subject (best arm)": [.390, .644, .677, .792, .853, .906, .936, .742],
    "search prefers standard pass (subjects of 49)": [6, 11, 46, 27, 41, 49, 49, None],
}
PAPER_DELTA = {"Margin, CoT default": (.019, 5), "rank-calibrated confidence": (.008, 4),
               "demonstration-gated regime": (.006, 2), "ConfSwitch {Direct,CoT,Program}": (.003, 4),
               "Margin, Direct default, CoT/Program": (.001, None), "confidence-weighted vote": (.000, 3),
               "2-arm ConfSwitch {Direct,CoT}": (-.002, 3), "2-arm ConfSwitch {CoT,Program}": (-.009, 2),
               "Margin, Direct default, Program": (-.018, None), "Direct": (-.032, 2),
               "stable-candidate Program": (-.050, 2), "Program (arg-max)": (-.056, 2),
               "soft-Vote10 (one search's top-10)": (-.065, 1)}


def compute():
    """Returns {rule: {model: value, "avg", "ΔCoT", "+ on"}} in the row order of mmlu7.rules."""
    per_model = {m: rules(m) for m in MODELS}
    table = {}
    for rule in per_model[MODELS[0]]:
        vals = {m: per_model[m][rule] for m in MODELS}
        if not isinstance(vals[MODELS[0]], int):         # the subject-count row gets no average
            vals["avg"] = mean(vals[m] for m in MODELS)
        table[rule] = vals
    cot = table["CoT (10k)"]
    for rule, vals in table.items():
        # ΔCoT and "+ on" for every accuracy row except CoT itself and the two oracles
        if "avg" in vals and rule != "CoT (10k)" and not rule.startswith("Oracle"):
            vals["ΔCoT"] = vals["avg"] - cot["avg"]
            vals["+ on"] = sum(vals[m] > cot[m] for m in MODELS)   # strictly better than always-CoT
    return table


if __name__ == "__main__":
    table = compute()
    # the paper's row = 8 values + (ΔCoT, + on); rows without them get None (not compared)
    paper = {r: v + list(PAPER_DELTA.get(r, (None, None))) for r, v in PAPER.items()}
    show("Table 6: all arms and selection rules on MMLU (macro accuracy)", MODELS + ["avg", "ΔCoT", "+ on"],
         list(table.items()), paper)
