"""Every setting for the project lives here, so nothing is hard-coded elsewhere."""
import os
from pathlib import Path

# ---- Paths -------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"            # API downloads (ignored by Git)
EXTERNAL_DIR = ROOT / "data" / "external"  # DARKO / BPM CSVs (ignored by Git)
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"

# ---- Seasons -----------------------------------------------------------
FIRST_SEASON_START = 2013   # 2013-14: player tracking data starts here
# The season in progress. `python run_all.py --new-season 2027-28` rewrites
# this line (and clears the right cached files) when a new season starts.
# The environment variable NBA_CURRENT_SEASON_START overrides it for one run.
CURRENT_SEASON_START = 2026  # 2026-27 is in progress
CURRENT_SEASON_START = int(os.environ.get("NBA_CURRENT_SEASON_START", CURRENT_SEASON_START))


def season_label(start_year: int) -> str:
    """2013 -> '2013-14' (the format stats.nba.com expects)."""
    return f"{start_year}-{str(start_year + 1)[-2:]}"


SEASONS = [season_label(y) for y in range(FIRST_SEASON_START, CURRENT_SEASON_START + 1)]
CURRENT_SEASON = season_label(CURRENT_SEASON_START)
LAST_SEASON = season_label(CURRENT_SEASON_START - 1)   # the latest completed season
CHART_SEASONS = [LAST_SEASON, CURRENT_SEASON]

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
SELF_CREATION_CREDIT = 0.0         # ... + this * z(share of makes that were unassisted).
# Was 0.25 until Dec 21, 2026. With the spacing pillar in, dropping it improved
# both team net rating R^2 and DARKO agreement: it double-counted usage and
# docked catch-and-shoot players for being assisted.
TURNOVER_PENALTY = 0.5             # Pillar B = z(AST%) - 0.5 * z(TOV%)

# Pillar E, spacing (Dec 21, 2026): three-pointers made per 100 possessions,
# with 3P% shrunk toward the season average by this many phantom attempts.
# A gravity proxy so low-usage shooters aren't scored as if standing in the
# corner did nothing. Its weight is learned like the other pillars'.
SPACING_PRIOR_ATTEMPTS = 300

# Pillar D, defense. Each part is noisy in one season, so it is averaged over
# this season and last season, weighted by minutes. On/off defense
# (ONOFF_DEF) was dropped on Dec 21, 2026: it mostly measures the lineups a
# player shares (good wings on bad defensive teams were docked for it), and
# removing it improved team net rating R^2 and DARKO agreement. It is still
# computed and shown on the leaderboards.
DEFENSE_PARTS = ["DFG_DIFF", "CONTESTS_36", "DEFLECTIONS_36"]

# ---- Role clusters ------------------------------------------------------
# Style numbers, plus minutes per game. MPG was added on Dec 21, 2026: without
# it, a 17-minute backup point guard (T.J. McConnell) landed in the same
# cluster as 35-minute heliocentric stars, and shrinkage then pulled his small
# sample toward THEIR average. With it, bench creators form their own group.
# Tested against leave-one-season-out team net rating and DARKO (README).
ROLE_FEATURES = ["USG_PCT", "AST_PCT", "FG3A_RATE", "REB_PCT", "PAINT_PTS_SHARE", "MPG"]
N_ROLES = 7
# Extra weight per style number in the clustering (1 = normal). Weights of
# 0.5 and 0.7 on MPG were tested and left bench creators with the stars.
ROLE_FEATURE_WEIGHTS = {"MPG": 1.0}
RANDOM_STATE = 42
# Our guess at what each role looks like, in z-scores of ROLE_FEATURES (same
# order). Each K-Means cluster gets the name of the closest guess, one name
# per cluster. Set from the real centroids on Dec 21, 2026, after MPG was
# added (examples are 2025-26 players).
ROLE_PROTOTYPES = {
    "Primary creator":   [1.55, 1.6, -0.05, -0.45, -0.35, 1.25],  # Maxey, Brunson, Durant
    "Frontcourt hub":    [1.05, 0.2, -0.9, 1.2, 0.7, 0.9],        # Jokic, Barnes, Amen Thompson
    "Starting wing":     [0.2, -0.3, 0.4, -0.45, -0.5, 0.75],     # Bane, Camara, Bridges, White
    "Bench playmaker":   [0.0, 1.2, -0.05, -0.75, -0.1, -0.45],   # McConnell, Davion Mitchell, Shead
    "Spot-up shooter":   [-0.75, -0.55, 1.25, -0.65, -1.05, -0.55],  # DiVincenzo, AJ Green, O'Neale
    "Versatile forward": [-0.5, -0.6, -0.05, 0.15, 0.3, -0.85],   # Wendell Carter, LaRavia, Bruce Brown
    "Rim big":           [-0.6, -0.7, -1.55, 1.55, 1.7, -0.5],    # Gobert, Clingan, Duren
}

# ---- Shrinkage -----------------------------------------------------------
# shrunk = (minutes * raw + k * prior) / (minutes + k). k is in minutes and is
# learned per pillar: the k whose shrunk scores best predict next season.
SHRINK_K_GRID = [0, 100, 250, 500, 750, 1000, 1500, 2000, 3000]
# Priors learn_k may choose from (league average and role average always).
SHRINK_PRIORS = ["minutes", "role+minutes"]

# ---- Model -------------------------------------------------------------
PILLARS = ["pillar_a", "pillar_b", "pillar_c", "pillar_d", "pillar_e"]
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

# ---- Contracts (phase 3) -------------------------------------------------
# Salaries come from the public GitHub repo gabriel1200/site_Data, which
# collects them from Spotrac. Saved to data/external/salaries/ (ignored by
# Git): not ours to redistribute. Only % of cap and our results are published.
SALARY_DIR = EXTERNAL_DIR / "salaries"
SALARY_SOURCE_URL = "https://raw.githubusercontent.com/gabriel1200/site_Data/master/"
SALARY_FILES = [
    "nba_payroll_history.csv",  # every team's payroll per season, 2013-14 to 2025-26
    "nba_salaries.csv",         # current contracts (the 2026-27 column), with nba_id
    "sal_crosswalk.csv",        # Spotrac id -> nba_id for recent players
]
SALARY_REFRESH_DAYS = 7  # current contracts change with trades and signings

# Salary cap by season, from the NBA's yearly announcements (pr.nba.com).
SALARY_CAP = {
    "2013-14": 58_679_000, "2014-15": 63_065_000, "2015-16": 70_000_000,
    "2016-17": 94_143_000, "2017-18": 99_093_000, "2018-19": 101_869_000,
    "2019-20": 109_140_000, "2020-21": 109_140_000, "2021-22": 112_414_000,
    "2022-23": 123_655_000, "2023-24": 136_021_000, "2024-25": 140_588_000,
    "2025-26": 154_647_000, "2026-27": 164_961_000,
}
# Minimum salary for a player with 2 years of service. A one-year minimum deal
# for any veteran counts against the cap at exactly this amount (the league
# pays the rest), so a cap hit at or below it is a minimum deal. 2017-18 on
# from salaryswish.com/minimum-salary-faq; earlier years are the most common
# cap hit in each season's payroll data, which matches the later years too.
MIN_SALARY_2YR = {
    "2013-14": 884_293, "2014-15": 915_243, "2015-16": 947_276,
    "2016-17": 980_431, "2017-18": 1_471_382, "2018-19": 1_512_601,
    "2019-20": 1_620_564, "2020-21": 1_620_564, "2021-22": 1_669_178,
    "2022-23": 1_836_090, "2023-24": 2_019_706, "2024-25": 2_087_519,
    "2025-26": 2_296_274, "2026-27": 2_449_421,
}
# A season missing above (a new season before you've typed in its figures)
# gets an estimate: the last known cap grown 10% a year (the most the CBA
# allows) and the minimum scaled with it. Contracts print a reminder.
CAP_GROWTH_ESTIMATE = 0.10
ESTIMATED_CAP_SEASONS = []
for _s in SEASONS:
    if _s not in SALARY_CAP:
        _last = max(k for k in SALARY_CAP if k < _s)
        _years = int(_s[:4]) - int(_last[:4])
        SALARY_CAP[_s] = round(SALARY_CAP[_last] * (1 + CAP_GROWTH_ESTIMATE) ** _years)
        MIN_SALARY_2YR[_s] = round(MIN_SALARY_2YR[_last] * SALARY_CAP[_s] / SALARY_CAP[_last])
        ESTIMATED_CAP_SEASONS.append(_s)
MAX_CAP_PCT = 35.0          # the biggest contracts start at 35% of the cap
ROOKIE_SCALE_SEASONS = 4    # first-round picks: 2 guaranteed years + 2 team options
# Spotrac and stats.nba.com spell a few names differently. Keys and values
# are normalized names (lowercase, no accents or punctuation). Matching is
# within a season, so Kenyon Martin and his son KJ never get mixed up.
NAME_ALIASES = {
    "nene hilario": "nene",
    "kenyon martin": "kj martin",       # Spotrac: Kenyon Martin Jr.
    "vincent williams": "vince williams",
}
# Fit the market curve on contracts teams and players negotiate in the open
# market (veteran deals and minimum deals). Rookie-scale pay is set by draft
# slot and two-way pay by rule, so they're left out of the fit.
MARKET_TYPES = ["Veteran", "Minimum"]
CONTRACT_CHART_SEASONS = [LAST_SEASON, CURRENT_SEASON]

# ---- Championship archetypes (phase 4) -----------------------------------
# A team's rotation = its 8 players with the most regular-season minutes FOR
# THAT TEAM (from the on/off files, so traded players count only where they
# played). Regular season, not playoffs, so every team (and this season's)
# is described the same way, with nothing that was only known afterwards.
ROTATION_SIZE = 8
DEPTH_SLOTS = (6, 8)  # depth = average value of the 6th to 8th best players
# Conference finals = playoff round 3. "Contender" in this phase means a team
# that reached it: 4 a season, about 52 since 2013-14.
CONTENDER_ROUND = 3
# What each team-season is described by. Every one is z-scored within the
# season across all 30 teams, so a 2014 roster is compared to its own league.
ARCHETYPE_FEATURES = [
    "STAR1",        # best player's value score
    "STAR2",        # second-best player's value score
    "DEPTH",        # average value of the 6th to 8th best
    "THREE_RATE",   # share of the rotation's shots that are threes (minutes-weighted)
    "RIM_PROTECT",  # blocks per 100 possessions (minutes-weighted)
    "DEFENSE",      # pillar D, tracking and on/off defense (minutes-weighted)
    "BIG_SHARE",    # share of rotation minutes played by Rim bigs and Frontcourt hubs
]
N_ARCHETYPES = 3
# Our guess at what each archetype looks like, in the z-scores above (same
# order). Clusters get the closest name, one each, as with roles in phase 2.
# First guesses were checked against the real centres on Dec 20, 2026 (on
# 2013-14 to 2024-25 finalists) and renamed to fit.
ARCHETYPE_PROTOTYPES = {
    "One star and shooters": [1.2, 0.3, -0.4, 0.6, -0.5, -0.3, -0.4],  # LeBron's Cavs, Butler's Heat
    "Two-star core":         [1.7, 2.0, 0.3, 0.8, 0.8, 1.3, -0.7],     # Warriors 2015-19
    "Deep two-way":          [0.0, 0.2, 1.4, 0.3, 0.5, 1.0, 0.0],      # Spurs 2014, Raptors 2019, Celtics 2024
}
# Logistic regression penalty strengths tried (bigger = coefficients pulled
# harder toward 0). Picked inside each training fold, never on the test season.
LOGIT_ALPHA_GRID = [0.3, 1, 3, 10, 30, 100]

# ---- Improve or decline (phase 5) -----------------------------------------
# The question: from what we know at the end of a season, how will a player's
# value score change by the end of the next one? Training pairs are players
# who were regulars (above the minutes floor) in both seasons.
# "Improved" / "declined" = value moved by at least this much (in the same
# z-score units as the value score; about 1 player in 5 each way).
CHANGE_THRESHOLD = 0.5
# Inputs the full model sees, all known at the end of season t.
TRAJECTORY_FEATURES = [
    "AGE", "YEARS_SINCE_DRAFT", "DRAFT_PICK",       # where he is in his career
    "VALUE", "VALUE_PREV", "VALUE_TREND", "RAW_GAP",  # how good, and how sure we are
    "MPG", "GP_SHARE",                               # role size and health
    "pillar_a", "pillar_b", "pillar_c", "pillar_d", "pillar_e",  # what kind of value
    "USG_PCT", "TS_PCT", "AST_PCT", "REB_PCT", "FG3A_RATE",
    "ROLE",
]
UNDRAFTED_PICK = 61  # one past the last pick, so "undrafted" sorts after every pick
# Gradient boosting settings, fixed before testing (not tuned on test seasons).
GBM_PARAMS = {"max_iter": 300, "learning_rate": 0.04, "max_depth": 3,
              "min_samples_leaf": 40, "l2_regularization": 1.0}
# Ages for the age-curve spline in the simpler model.
AGE_KNOTS = 5

# ---- Playoff simulator (phase 6) ------------------------------------------
N_SIMS = 10_000          # simulated seasons; title odds move by under 1 point between runs
SIM_SEED = 42            # same random draws every run, so results are repeatable
SEASON_GAMES = 82
# 2019-20's playoffs were played in the Orlando bubble: no home crowds.
BUBBLE_SEASON = "2019-20"
# Conferences haven't changed since 2004-05 (New Orleans and Charlotte kept
# their sides through their renames), so one list covers every season here.
# Rotation minutes for the simulator (Dec 21, 2026): this season's minutes per
# team game blended with last season's, k games' worth of prior. k = 0 is the
# phase 6 behaviour. Chosen by playoff game log loss in src/simulator.py.
ROTATION_BLEND_K_GRID = [0, 10, 20, 33, 50, 82]
# Optional: your own projections for named players this season (injuries,
# returns, trades not in the data yet). Columns PLAYER_NAME, TEAM, MPG;
# MPG 0 = out for the season. Ignored by Git, like the rest of data/external.
ROTATION_OVERRIDES = EXTERNAL_DIR / "rotation_overrides.csv"
EAST_TEAMS = {"ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DET", "IND",
              "MIA", "MIL", "NYK", "ORL", "PHI", "TOR", "WAS"}
