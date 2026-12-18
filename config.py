import math
from pathlib import Path

BASE_SEED          = 4511
BUDGET_S           = 0.1
UCB_C              = math.sqrt(2)
OVERRUN_TOLERANCE  = 0.10
N_OPENINGS         = 100
OPENING_PLACEMENTS = 4

E2_CLASS_WEIGHTS = {"corner": 20, "c_square": -5, "x_square": -8, "edge": 3, "interior": 1}
C_PUCT   = 3.0
CHANNELS = 32
BLOCKS   = 2
MAX_SIMS = 10000

E3_MOBILITY_WEIGHT = 0.5
E3_CORNER_WEIGHT   = 0.5

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"
GAMES_CSV   = RESULTS_DIR / "games.csv"
OPENINGS_CSV = RESULTS_DIR / "openings.csv"
TIMING_CSV   = RESULTS_DIR / "timing.csv"

AGENT_LABELS = {
    "random":      "Random",
    "greedy":      "Greedy",
    "mcts":        "MCTS (plain)",
    "ab_disc":     "AB-disc (E1)",
    "ab_square":   "AB-square (E2)",
    "ab_mobility": "AB-mobility (E3)",
    "learned":     "Learned",
}
