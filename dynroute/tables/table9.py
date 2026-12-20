"""Table 9: the SmolLM3-3B training trajectory on the MMLU bed (Appendix E); Figure 2 (right). Also prints the
Apertus-8B rungs quoted in the text of Appendix E.

    python -m dynroute.tables.table9
Columns as in Table 8 (tables/ladders.py); "r" rungs ran with the raw few-shot scaffold.
"""
from .common import show
from .ladders import SMOL, APERTUS, rung

COLS = ["Direct", "Program", "hinds.", "transf.", "luck", "null", "transf. - Direct", "identity"]
PAPER = {
    "stage-1, 5%": [.252, .224, .625, .370, .255, .754, .118, 43],
    "stage-1, 15%": [.262, .242, .675, .439, .237, .843, .176, 32],
    "stage-1, 25%": [.332, .312, .743, .518, .225, .920, .187, 32],
    "stage-1, 50%": [.362, .310, .740, .525, .214, .939, .163, 30],
    "stage 3r": [.263, .266, .660, .456, .204, .793, .193, None],
    "baser": [.204, .236, .582, .366, .215, .701, .162, None],
    "SFT": [.484, .479, .652, .548, .104, .810, .064, None],
    "APO soup": [.556, .523, .740, .653, .087, .892, .097, None],
    "final (Instruct)": [.549, .551, .765, .661, .104, .913, .112, None],
}
# Apertus values quoted in the text, in COLS order (only Direct, Program and identity given); keyed by rung name
APERTUS_TEXT = {"s05": [.300, .259, None, None, None, None, None, 49], "s15": [.317, .318, None, None, None, None, None, 48],
                "s25": [.340, .311, None, None, None, None, None, 48]}

if __name__ == "__main__":
    show("Table 9: SmolLM3-3B trajectory on MMLU (macro accuracy)", COLS, [(label, rung(tag)) for label, tag in SMOL], PAPER)
    show("Apertus-8B rungs (Appendix E text gives the first three)", COLS, [(r, rung(tag)) for r, tag in APERTUS], APERTUS_TEXT)
