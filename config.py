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

SIMS               = 100
DIRICHLET_ALPHA    = 1.0
DIRICHLET_FRACTION = 0.25
TEMPERATURE_PLIES  = 8
VALIDATION_SHARE   = 0.10
TORCH_THREADS      = 1
WORKERS            = 8

PROBE_POSITIONS = 400
PROBE_SEED      = BASE_SEED + 7
LIVE_VALUE_STD  = 0.05
LIVE_LOGIT_STD  = 0.01
LIVE_PATIENCE   = 2

LEARNING_RATE = 0.05
MOMENTUM      = 0.5
BATCH_SIZE    = 128
SCHEDULE      = "constant"
L2_LAMBDA     = 1e-5
WINDOW        = 509920
ITERATIONS    = 25
GAMES         = 2000
STEPS         = 1500

TUNE_GAMES       = 100
TUNE_SIMS        = 50
TUNE_STEPS       = 300
TUNE_MOMENTUM    = (0.0, 0.5, 0.9, 0.95, 0.99)
TUNE_RATES       = (0.2, 0.1, 0.05, 0.02, 0.01)
TUNE_BATCHES     = (128, 256, 512)
CONFIRM_STEPS    = 1200
ROUND2_MOMENTUM  = (0.9, 0.95, 0.99)
ROUND2_RATES     = (0.5, 0.3, 0.2)
ROUND2_BATCHES   = (64, 128)
ROUND2_SCHEDULES = ("constant", "step_decay")
LAMBDAS          = (0.0, 1e-5, 1e-4, 1e-3)
PILOT_C_PUCT     = (1.0, 2.0, 3.0, 5.0)
PILOT_SIMS       = (50, 200)
PILOT_GAMES      = 20
PILOT_ITERATIONS = 4
PILOT_SELFPLAY   = 10
PILOT_STEPS      = 50
PILOT_SEED       = BASE_SEED + 1
QUALIFY_MARGIN   = 0.10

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
