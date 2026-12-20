"""Every setting for the project lives here, so nothing is hard-coded elsewhere."""
from pathlib import Path

# ---- Paths -------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"            # API downloads (ignored by Git)
EXTERNAL_DIR = ROOT / "data" / "external"  # DARKO / BPM CSVs (ignored by Git)
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"

# ---- Seasons -----------------------------------------------------------
FIRST_SEASON_START = 2013   # 2013-14: player tracking data starts here
CURRENT_SEASON_START = 2026  # 2026-27 is in progress


def season_label(start_year: int) -> str:
    """2013 -> '2013-14' (the format stats.nba.com expects)."""
    return f"{start_year}-{str(start_year + 1)[-2:]}"


SEASONS = [season_label(y) for y in range(FIRST_SEASON_START, CURRENT_SEASON_START + 1)]
CURRENT_SEASON = season_label(CURRENT_SEASON_START)
CHART_SEASONS = ["2025-26", CURRENT_SEASON]

# ---- API politeness ----------------------------------------------------
SLEEP_BETWEEN_CALLS = 1.5  # seconds
TIMEOUT = 60               # seconds per request
MAX_RETRIES = 3            # waits grow: 5s, 10s, 20s
# The current season changes daily. Its files are re-downloaded only when
# older than this, so running the pipeline twice in a row doesn't re-pull.
REFRESH_HOURS = 12

# The player pulls per season: (file tag, MeasureType, PerMode)
PULLS = [
    ("base_pergame", "Base", "PerGame"),
    ("base_per100", "Base", "Per100Possessions"),
    ("advanced", "Advanced", "Totals"),
    ("scoring", "Scoring", "Totals"),  # phase 2: 3PA share, paint share, unassisted makes
]
# Hustle stats (contests, deflections) exist from this season on.
HUSTLE_FIRST_SEASON = "2015-16"

# ---- Sample size -------------------------------------------------------
# 500 minutes in a full 82-game season. Shortened seasons (2019-20, 2020-21)
# and the current season are scaled by how many games were played.
MIN_MINUTES_FULL_SEASON = 500
FULL_SEASON_GAMES = 82
# Phase 2 scores everyone with at least this many minutes (the team model needs
# bench players too), but leaderboards still only show players above the floor.
MIN_MINUTES_SCORED = 100

# ---- Features ----------------------------------------------------------
CLIP_LOW, CLIP_HIGH = 0.01, 0.99  # clip raw features at 1st/99th percentile
USAGE_VOLUME_CREDIT = 0.5          # Pillar A = z(eff) + 0.5 * z(USG) ...
SELF_CREATION_CREDIT = 0.25        # ... + 0.25 * z(share of makes that were unassisted)
TURNOVER_PENALTY = 0.5             # Pillar B = z(AST%) - 0.5 * z(TOV%)

# Pillar D, defense. Each part is noisy in one season, so it is averaged over
# this season and last season, weighted by minutes.
DEFENSE_PARTS = ["DFG_DIFF", "CONTESTS_36", "DEFLECTIONS_36", "ONOFF_DEF"]

# ---- Role clusters ------------------------------------------------------
ROLE_FEATURES = ["USG_PCT", "AST_PCT", "FG3A_RATE", "REB_PCT", "PAINT_PTS_SHARE"]
N_ROLES = 6
RANDOM_STATE = 42
# Our guess at what each role looks like, in z-scores of ROLE_FEATURES (same
# order). Each K-Means cluster gets the name of the closest guess, one name
# per cluster. First guesses were checked against the real centroids on
# Dec 20, 2026 and renamed to fit (examples are 2025-26 players).
ROLE_PROTOTYPES = {
    "Primary creator":   [1.5, 1.75, -0.15, -0.5, -0.2],   # Maxey, Brunson, Mitchell
    "Frontcourt hub":    [1.1, 0.2, -0.75, 1.05, 0.5],     # Jokic, Giannis, Sengun, Banchero
    "Secondary guard":   [0.2, 0.6, 0.25, -0.75, -0.45],   # Bane, White, Pritchard
    "Spot-up shooter":   [-0.65, -0.55, 1.2, -0.6, -1.05], # DiVincenzo, Camara, AJ Green
    "Versatile forward": [-0.45, -0.6, 0.0, 0.1, 0.2],     # McDaniels, Jabari Smith, Okongwu
    "Rim big":           [-0.6, -0.65, -1.55, 1.5, 1.7],   # Gobert, Duren, Clingan
}

# ---- Shrinkage -----------------------------------------------------------
# shrunk = (minutes * raw + k * prior) / (minutes + k). k is in minutes and is
# learned per pillar: the k whose shrunk scores best predict next season.
SHRINK_K_GRID = [0, 100, 250, 500, 750, 1000, 1500, 2000, 3000]

# ---- Model -------------------------------------------------------------
PILLARS = ["pillar_a", "pillar_b", "pillar_c", "pillar_d"]
# Phase 1's hand-set weights: the fallback, and the comparison for phase 2.
WEIGHTS = {"pillar_a": 0.40, "pillar_b": 0.30, "pillar_c": 0.30}
# Phase 2 learns weights by predicting each team's NEXT-season net rating.
WEIGHTS_FILE = PROCESSED_DIR / "learned_weights.json"
RIDGE_ALPHAS = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]

# ---- Labels ------------------------------------------------------------
ALL_NBA_Z = 2.0       # value z >= 2
UNDERRATED_RESID = 1.0   # residual >= 1
OVERRATED_RESID = -1.0   # residual <= -1 and PPG z > 0

# ---- Benchmark ---------------------------------------------------------
# DARKO CSVs you download by hand go in data/external/ named
# darko_<season>.csv, e.g. darko_2025-26.csv. They are never committed.
DARKO_PATTERN = "darko_*.csv"
