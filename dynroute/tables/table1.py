"""Table 1: accuracy on MMLU, seven models (§4.1). A subset of Table 6 (our rules) and Table 7 (baselines).

    python -m dynroute.tables.table1
Note: the paper labels the ConfSwitch row "{CoT,Program}", but its numbers are the three-arm
ConfSwitch {Direct,CoT,Program}; the two-arm {CoT,Program} rule is a separate row of Table 6.
"""
from .common import show
from .mmlu7 import MODELS
from . import table6, table7

PAPER = {
    "Direct (standard pass)": [.242, .497, .618, .747, .795, .842, .882, .660],
    "CoT (10k tokens)": [.294, .629, .554, .724, .823, .895, .929, .692],
    "MindSkip (He et al., 2025)": [.082, .350, .405, .156, .618, .765, .740, .445],
    "Dr.LLM (Heakl et al., 2025)": [.249, .349, .621, .687, .786, .789, .882, .623],
    "PoLar (Li et al., 2026)": [.231, .501, .622, .747, .787, .850, .882, .660],
    "ConfSwitch {Direct,CoT,Program}": [.329, .524, .628, .750, .837, .886, .915, .696],
    "+ conf. margin (CoT default)": [.327, .625, .627, .750, .841, .893, .922, .712],
    "Oracle (per query, 3 arms)": [.530, .774, .783, .855, .901, .928, .943, .816],
}
FROM = {  # Table 1 row -> (source table, row there)
    "Direct (standard pass)": (6, "Direct"),
    "CoT (10k tokens)": (6, "CoT (10k)"),
    "MindSkip (He et al., 2025)": (7, "MindSkip, transfer"),
    "Dr.LLM (Heakl et al., 2025)": (7, "Dr.LLM, few-shot"),
    "PoLar (Li et al., 2026)": (7, "PoLar predictor, few-shot"),
    "ConfSwitch {Direct,CoT,Program}": (6, "ConfSwitch {Direct,CoT,Program}"),
    "+ conf. margin (CoT default)": (6, "Margin, CoT default"),
    "Oracle (per query, 3 arms)": (6, "Oracle, per query (3 arms)"),
}

if __name__ == "__main__":
    src = {6: table6.compute(), 7: table7.compute()}   # {table: {row: {model or "avg": value}}}
    rows = [(r, src[t][name]) for r, (t, name) in FROM.items()]   # each Table 1 row = a row of Table 6 or 7
    show("Table 1: accuracy on MMLU (49 tasks x 20 queries, macro accuracy)", MODELS + ["avg"], rows, PAPER)
