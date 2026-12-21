"""Score your own players on the model's ruler: a real player from outside
the data, a made-up player, or a real player with one number changed.

Each player is measured against one season's regulars, exactly as the
pipeline measures that season's real players:

  1. the five pillars, from the same formulas (src/features.py)
  2. a role, from the same K-Means clusters (src/roles.py)
  3. shrinkage toward that role's average, with the k learned in
     src/shrink.py (data/processed/shrinkage.json)
  4. the learned weights (data/processed/learned_weights.json), turned
     into a z-score against that season's regulars, plus the rank he
     would have among them and the hype check against points per game

Needs only the files in data/processed/, which are in the repo, so it works
without downloading anything from stats.nba.com.

Run:  python -m src.score_player examples/my_players.csv
      python -m src.score_player examples/my_players.csv --season 2024-25
Or from Python:
      from src.score_player import score_players
      score_players(my_dataframe, season="2025-26")
"""
import argparse
import json

import numpy as np
import pandas as pd

from src import config
from src.features import add_pillars, minutes_floor
from src.model import load_weights
from src.roles import fit_roles, style_z
from src.shrink import role_means, shrink

# What each input means, and where to find it on nba.com/stats.
# Rates are fractions (a 61.5% true shooting is 0.615), not percentages.
REQUIRED = {
    "TOTAL_MIN": "minutes played in the season (drives shrinkage)",
    "MPG": "minutes per game (part of the role: bench creators and star creators are different roles)",
    "TS_PCT": "true shooting %, as a fraction (Advanced: TS%)",
    "USG_PCT": "usage %, as a fraction (Advanced: USG%)",
    "AST_PCT": "assist %, as a fraction (Advanced: AST%)",
    "TOV_PCT": "turnovers per 100 plays, NOT a fraction, e.g. 11.5 (Advanced: TO Ratio)",
    "OREB_PCT": "offensive rebound %, as a fraction (Advanced: OREB%)",
    "DREB_PCT": "defensive rebound %, as a fraction (Advanced: DREB%)",
    "REB_PCT": "total rebound %, as a fraction (Advanced: REB%)",
    "STL_100": "steals per 100 possessions (Traditional, Per 100 Poss: STL)",
    "BLK_100": "blocks per 100 possessions (Traditional, Per 100 Poss: BLK)",
    "FG3A_RATE": "share of shots that are threes = 3PA / FGA, as a fraction",
    "PAINT_PTS_SHARE": "share of points scored in the paint, as a fraction (Scoring: %PTS Paint)",
    "FG3A_100": "three-point attempts per 100 possessions (Traditional, Per 100 Poss: 3PA)",
    "FG3_PCT": "three-point %, as a fraction (Traditional: 3P%)",
}
OPTIONAL = {
    "PLAYER_NAME": "a label for the output",
    "PPG": "points per game, for the hype check (blank = no hype check)",
    "UAST_SHARE": "share of made shots that were unassisted, as a fraction (Scoring: %FGM UAST); blank = average",
    "DFG_DIFF": "opponents' usual FG% minus their FG% against him, as a fraction; positive = good "
                "(Defense dashboard: DIFF%, sign flipped)",
    "CONTESTS_36": "contested shots per 36 minutes (Hustle)",
    "DEFLECTIONS_36": "deflections per 36 minutes (Hustle)",
}
FRACTIONS = ["TS_PCT", "USG_PCT", "AST_PCT", "OREB_PCT", "DREB_PCT", "REB_PCT",
             "FG3A_RATE", "PAINT_PTS_SHARE", "UAST_SHARE", "FG3_PCT"]


def check_inputs(players: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in players]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing)
                         + "\n" + "\n".join(f"  {c}: {REQUIRED[c]}" for c in missing))
    df = players.copy()
    for c in OPTIONAL:
        if c not in df:
            df[c] = np.nan if c != "PLAYER_NAME" else [f"Player {i + 1}" for i in range(len(df))]
    for c in FRACTIONS:
        if (df[c] > 1.5).any():
            raise ValueError(f"{c} looks like a percentage (a value above 1.5). "
                             f"Enter rates as fractions: 61.5% is 0.615.")
    if df[list(REQUIRED)].isna().any().any():
        raise ValueError("Every required column needs a number in every row.")
    if "FG3M_100" not in players:
        df["FG3M_100"] = df["FG3A_100"] * df["FG3_PCT"]
    return df


def score_players(players: pd.DataFrame, season: str = "2025-26") -> pd.DataFrame:
    """Value score, rank and role for each row of `players`, measured against
    the regulars of `season` (any season in data/processed)."""
    feats = pd.read_parquet(config.PROCESSED_DIR / "player_features.parquet")
    if season not in set(feats["SEASON"]):
        raise ValueError(f"No data for {season}. Seasons available: "
                         f"{feats['SEASON'].min()} to {feats['SEASON'].max()}")
    df = check_inputs(players)
    s = feats[feats["SEASON"] == season]
    ref = s[s["ABOVE_FLOOR"]]

    # 1. Pillars, from the unshrunk inputs, on this season's ruler
    df = add_pillars(df, ref)

    # 2. Role: the same clusters the pipeline fits, refit with the same seed
    km, names = fit_roles(feats)
    df["ROLE"] = pd.Series(km.predict(style_z(df, ref)), index=df.index).map(names)

    # 3. Shrinkage toward the role's average (the in-progress season's real
    #    players are pulled toward their own last season instead; your player
    #    has no last season here, so the role average is used for every season)
    with open(config.PROCESSED_DIR / "shrinkage.json") as f:
        choices = json.load(f)
    unshrunk = s.assign(**{p: s[f"{p}_raw"] for p in config.PILLARS})
    for p, c in choices.items():
        if c["prior"] == "role average":
            avg = role_means(unshrunk, p).groupby(s["ROLE"]).first()
            prior = df["ROLE"].map(avg).fillna(0)
        else:
            prior = 0.0
        df[f"{p}_raw"] = df[p]
        df[p] = shrink(df[p], df["TOTAL_MIN"], prior, c["k"])

    # 4. Value: the weighted pillars as a z-score against this season's regulars
    weights = load_weights()
    ref_raw = sum(w * ref[p] for p, w in weights.items())
    mine = sum(w * df[p] for p, w in weights.items())
    df["VALUE"] = (mine - ref_raw.mean()) / ref_raw.std(ddof=0)
    ref_value = (ref_raw - ref_raw.mean()) / ref_raw.std(ddof=0)
    # A small tolerance, so a real player fed in as himself isn't ranked
    # behind his own leaderboard row by a rounding difference.
    df["RANK_AMONG_REGULARS"] = df["VALUE"].map(lambda v: int((ref_value > v + 1e-9).sum()) + 1)
    df["REGULARS"] = len(ref)
    df["PERCENTILE"] = df["VALUE"].map(lambda v: (ref_value < v - 1e-9).mean() * 100)

    # Hype check: the same line of value on scoring as the leaderboard
    slope, intercept = np.polyfit(ref["PPG_Z"], ref_value, deg=1)
    df["RESIDUAL"] = df["VALUE"] - (intercept + slope * df["PPG_Z"])
    df["LABEL"] = ""
    df.loc[df["RESIDUAL"] >= config.UNDERRATED_RESID, "LABEL"] = "Underrated"
    df.loc[(df["RESIDUAL"] <= config.OVERRATED_RESID) & (df["PPG_Z"] > 0), "LABEL"] = "Overrated"
    df.loc[df["VALUE"] >= config.ALL_NBA_Z, "LABEL"] = "All-NBA tier"

    floor = minutes_floor(s)  # 500 minutes, scaled down for short or unfinished seasons
    df["NOTE"] = ""
    df.loc[df["TOTAL_MIN"] < floor, "NOTE"] = (f"under {floor:.0f} min: wouldn't make the leaderboard; "
                                               "mostly the role average")
    df.loc[df["TOTAL_MIN"] < config.MIN_MINUTES_SCORED, "NOTE"] = "under 100 min: the model never scores this few"
    df["SEASON"] = season
    return df


OUT_COLS = ["PLAYER_NAME", "SEASON", "ROLE", "TOTAL_MIN", "VALUE", "RANK_AMONG_REGULARS", "REGULARS",
            "PERCENTILE", "RESIDUAL", "LABEL"] + config.PILLARS + ["NOTE"]


def main() -> pd.DataFrame:
    ap = argparse.ArgumentParser(description="Score your own players against one season's regulars.")
    ap.add_argument("csv", help="one row per player; see REQUIRED and OPTIONAL in src/score_player.py")
    ap.add_argument("--season", default="2025-26", help="season to measure against, e.g. 2024-25")
    args = ap.parse_args()
    out = score_players(pd.read_csv(args.csv), args.season)[OUT_COLS]
    pd.set_option("display.width", 220)
    print(out.round(2).to_string(index=False))
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = config.OUTPUT_DIR / "my_players_scored.csv"
    out.round(3).to_csv(path, index=False)
    print(f"\nSaved to {path}")
    return out


if __name__ == "__main__":
    main()
