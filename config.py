import math
from pathlib import Path

# The seed is the course number, and every random choice in the project starts from it.
BASE_SEED          = 4511
# Every agent gets the same time per move, so the match time stays inside the schedule.
BUDGET_S           = 0.1
# The theoretical exploration constant of UCB1; plain MCTS uses it untuned.
UCB_C              = math.sqrt(2)
# A move that takes more than this share over its budget is logged as an overrun.
OVERRUN_TOLERANCE  = 0.10
# 100 openings played in both colors give 200 games per pairing.
N_OPENINGS         = 100
OPENING_PLACEMENTS = 4

# Written and frozen before any match, never changed after a result was seen.
E2_CLASS_WEIGHTS = {"corner": 20, "c_square": -5, "x_square": -8, "edge": 3, "interior": 1}
# Kept at the reference value because no pilot setting beat it by the qualifying margin.
C_PUCT   = 3.0
# Small sizes, frozen before the final training run started.
CHANNELS = 32
BLOCKS   = 2
# A safety cap: the time budget ends a move long before this many simulations.
MAX_SIMS = 10000

# Kept for the same reason as C_PUCT: neither alternative qualified in the pilot.
SIMS               = 100
# Noise strength of comparable self-play setups; alpha 1.0 suits a branching factor near ten.
DIRICHLET_ALPHA    = 1.0
DIRICHLET_FRACTION = 0.25
# Moves are sampled by visit count for the first plies, and the most visited move is played after.
TEMPERATURE_PLIES  = 8
# Held-out share of each iteration's games, which never train the network.
VALIDATION_SHARE   = 0.10
# Inference at batch size 1 is fastest on one thread, so parallel games come from processes.
TORCH_THREADS      = 1
WORKERS            = 8

# Fixed probe positions on which the spread of the network output is measured.
PROBE_POSITIONS = 400
PROBE_SEED      = BASE_SEED + 7
# A network whose output spread falls below these floors is collapsed: it gives nearly the same output everywhere.
LIVE_VALUE_STD  = 0.05
LIVE_LOGIT_STD  = 0.01
# A run stops after this many collapsed iterations in a row.
LIVE_PATIENCE   = 2

# Optimizer settings chosen by the grid on validation loss, over networks that are alive.
LEARNING_RATE = 0.05
MOMENTUM      = 0.5
BATCH_SIZE    = 128
SCHEDULE      = "constant"
# Regularization weight chosen by the lambda grid.
L2_LAMBDA     = 1e-5
# Not tuned: the newest positions kept for training.
WINDOW        = 331968
# The run stops early when the next iteration would pass the time budget.
ITERATIONS    = 25
# Sized from the sustained self-play rate so the run fits its time budget.
GAMES         = 1300
STEPS         = 972

# First grid: every combination on one fixed self-play dataset.
TUNE_GAMES       = 100
TUNE_SIMS        = 50
TUNE_STEPS       = 300
TUNE_MOMENTUM    = (0.0, 0.5, 0.9, 0.95, 0.99)
TUNE_RATES       = (0.2, 0.1, 0.05, 0.02, 0.01)
TUNE_BATCHES     = (128, 256, 512)
# The best settings are re-run for more steps before one is chosen.
CONFIRM_STEPS    = 1200
# Second grid, tried when the first winner sat on the edge of its ranges.
ROUND2_MOMENTUM  = (0.9, 0.95, 0.99)
ROUND2_RATES     = (0.5, 0.3, 0.2)
ROUND2_BATCHES   = (64, 128)
ROUND2_SCHEDULES = ("constant", "step_decay")
LAMBDAS          = (0.0, 1e-5, 1e-4, 1e-3)
# Pilot runs: short trainings scored over a few games against Random.
PILOT_C_PUCT     = (1.0, 2.0, 3.0, 5.0)
PILOT_SIMS       = (50, 200)
PILOT_GAMES      = 20
PILOT_ITERATIONS = 4
PILOT_SELFPLAY   = 10
PILOT_STEPS      = 50
PILOT_SEED       = BASE_SEED + 1
# A pilot setting replaces the reference only when it scores this much higher.
QUALIFY_MARGIN   = 0.10

# Equal weights, fixed before any match.
E3_MOBILITY_WEIGHT = 0.5
E3_CORNER_WEIGHT   = 0.5

PROJECT_DIR  = Path(__file__).resolve().parent
RESULTS_DIR  = PROJECT_DIR / "results"
GAMES_CSV    = RESULTS_DIR / "games.csv"
OPENINGS_CSV = RESULTS_DIR / "openings.csv"
TIMING_CSV   = RESULTS_DIR / "timing.csv"
TUNING_CSV   = RESULTS_DIR / "tuning.csv"
TRAINING_CSV = RESULTS_DIR / "training_log.csv"
RUN_INFO     = RESULTS_DIR / "run_info.json"
RUNS_DIR     = PROJECT_DIR / "runs"

AGENT_LABELS = {
    "random":      "Random",
    "greedy":      "Greedy",
    "mcts":        "MCTS (plain)",
    "ab_disc":     "AB-disc (E1)",
    "ab_square":   "AB-square (E2)",
    "ab_mobility": "AB-mobility (E3)",
    "learned":     "Learned",
}
