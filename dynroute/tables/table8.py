"""Table 8: the OLMo-3-7B training trajectory on the MMLU bed (Appendix E); Figure 2 (left) plots its columns
hinds., transf., sVote15, Direct and Program.

    python -m dynroute.tables.table8
Columns (tables/ladders.py): Direct, Program, sVote10 (soft vote of one search's top-10), ConfSwitch and Margin
between Direct and Program, Vote15 / sVote15 (bagged), Δvote = best vote - Direct, conf. = median confidence of
the standard pass, identity = subjects whose search preferred the standard pass, hindsight / transferable
oracle over {Direct, top-10 programs}, luck = their difference, null = independence null.
"""
from .common import show
from .ladders import OLMO, rung

COLS = ["Direct", "Program", "sVote10", "ConfSwitch", "Margin", "Vote15", "sVote15", "Δvote", "conf.", "identity",
        "hinds.", "transf.", "luck", "null"]
PAPER = {  # None = "–" in the paper; conf. "~.6" left out
    "stage-1, 5%": [.299, .293, .276, .299, .294, None, None, None, None, 46, .733, None, None, .870],
    "stage-1, 15%": [.337, .339, None, .345, .338, None, None, None, None, None, .745, None, None, .860],
    "stage-1, 25%": [.392, .376, .387, .381, .386, .448, .448, .057, .589, 38, .803, .600, .203, .936],
    "stage-1, 50%": [.470, .412, .444, .458, .457, .478, .484, .016, .597, 23, .833, .672, .160, .964],
    "stage-1, 100%": [.487, .457, .411, .473, .479, .531, .531, .045, .582, 42, .855, .665, .190, .960],
    "base": [.533, .518, .560, .552, .553, .580, .592, .059, .749, 19, .866, .768, .098, .986],
    "SFT": [.602, .564, .569, .603, .597, .595, .599, -.003, .970, 30, .842, .791, .051, .983],
    "DPO": [.600, .564, .577, .605, .601, .608, .612, .013, .984, 33, .831, .794, .037, .979],
    "RLVR (Instruct)": [.601, .524, .562, .608, .608, .590, .595, -.006, .993, 28, .827, .784, .043, .974],
}

if __name__ == "__main__":
    # one row per checkpoint in training order; columns a rung lacks (no bagging, no draw 2) print as '–'
    show("Table 8: OLMo-3-7B trajectory on MMLU (macro accuracy)", COLS, [(label, rung(tag)) for label, tag in OLMO], PAPER)
