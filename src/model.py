"""Combine pillars into a value score and run the hype check.

Phase 2: the pillars are shrunk (src/shrink.py) and the weights are learned
from team results (src/weights.py). If the learned weights file is missing,
the phase 1 hand weights are used. VALUE_P1 keeps the phase 1 style score
(hand weights, no shrinkage) so you can see who moved.

Run:  python -m src.model
"""
import json

import numpy as np
import pandas as pd

from src import config
from src.features import z


def load_weights() -> dict:
    if config.WEIGHTS_FILE.exists():
        with open(config.WEIGHTS_FILE) as f:
            return json.load(f)["weights"]
    print("No learned weights yet: using the phase 1 hand weights.")
    return config.WEIGHTS


def score_season(df: pd.DataFrame, weights: dict) -> pd.DataFrame:
    # Leaderboards show regulars only; bench players were scored to help the
    # team model and shrinkage, not to be ranked on thin samples.
    df = df[df["ABOVE_FLOOR"]].copy()
    # NET_RATING is deliberately NOT a player input: it mostly measures the team.
    df["VALUE"] = z(sum(w * df[p] for p, w in weights.items()))
    df["VALUE_P1"] = z(sum(w * df[f"{p}_raw"] for p, w in config.WEIGHTS.items()))

    # Hype check: what value would we expect from this player's scoring alone?
    slope, intercept = np.polyfit(df["PPG_Z"], df["VALUE"], deg=1)
    df["EXPECTED_VALUE"] = intercept + slope * df["PPG_Z"]
    df["RESIDUAL"] = df["VALUE"] - df["EXPECTED_VALUE"]

    df["LABEL"] = ""
    df.loc[df["RESIDUAL"] >= config.UNDERRATED_RESID, "LABEL"] = "Underrated"
    df.loc[(df["RESIDUAL"] <= config.OVERRATED_RESID) & (df["PPG_Z"] > 0), "LABEL"] = "Overrated"
    df.loc[df["VALUE"] >= config.ALL_NBA_Z, "LABEL"] = "All-NBA tier"  # wins over the others
    df["RANK"] = df["VALUE"].rank(ascending=False, method="first").astype(int)
    df["RANK_P1"] = df["VALUE_P1"].rank(ascending=False, method="first").astype(int)
    return df


LEADERBOARD_COLS = ["RANK", "PLAYER_NAME", "TEAM_ABBREVIATION", "ROLE", "AGE", "GP", "MPG",
                    "TOTAL_MIN", "PPG", "VALUE", "RESIDUAL", "LABEL", "RANK_P1",
                    "pillar_a", "pillar_b", "pillar_c", "pillar_d", "pillar_e",
                    "TS_PCT", "USG_PCT", "AST_PCT", "TOV_PCT", "OREB_PCT", "DREB_PCT",
                    "STL_100", "BLK_100", "FG3A_RATE", "UAST_SHARE", "SPACING"] + config.DEFENSE_PARTS + ["ONOFF_DEF"]


def main() -> pd.DataFrame:
    feats = pd.read_parquet(config.PROCESSED_DIR / "player_features.parquet")
    weights = load_weights()
    print("Weights: " + ", ".join(f"{p} {w:.2f}" for p, w in weights.items()))
    values = pd.concat([score_season(s, weights) for _, s in feats.groupby("SEASON")],
                       ignore_index=True)
    values.to_parquet(config.PROCESSED_DIR / "player_values.parquet", index=False)

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for season, sdf in values.groupby("SEASON"):
        board = sdf.sort_values("RANK")[LEADERBOARD_COLS].round(3)
        board.to_csv(config.OUTPUT_DIR / f"leaderboard_{season}.csv", index=False)
    print(f"Scored {len(values)} player-seasons; leaderboards in {config.OUTPUT_DIR}")
    return values


if __name__ == "__main__":
    main()
