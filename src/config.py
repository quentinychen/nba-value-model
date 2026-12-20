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

# The three pulls per season: (file tag, MeasureType, PerMode)
PULLS = [
    ("base_pergame", "Base", "PerGame"),
    ("base_per100", "Base", "Per100Possessions"),
    ("advanced", "Advanced", "Totals"),
]

# ---- Sample size -------------------------------------------------------
# 500 minutes in a full 82-game season. Shortened seasons (2019-20, 2020-21)
# and the current season are scaled by how many games were played.
MIN_MINUTES_FULL_SEASON = 500
FULL_SEASON_GAMES = 82

# ---- Features ----------------------------------------------------------
CLIP_LOW, CLIP_HIGH = 0.01, 0.99  # clip raw features at 1st/99th percentile
USAGE_VOLUME_CREDIT = 0.5          # Pillar A = z(eff) + 0.5 * z(USG)
TURNOVER_PENALTY = 0.5             # Pillar B = z(AST%) - 0.5 * z(TOV%)

# ---- Model -------------------------------------------------------------
WEIGHTS = {"pillar_a": 0.40, "pillar_b": 0.30, "pillar_c": 0.30}

# ---- Labels ------------------------------------------------------------
ALL_NBA_Z = 2.0       # value z >= 2
UNDERRATED_RESID = 1.0   # residual >= 1
OVERRATED_RESID = -1.0   # residual <= -1 and PPG z > 0
