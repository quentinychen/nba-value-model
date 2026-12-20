"""Step 4: combine pillars into a value score and run the hype check.

Run:  python -m src.model
"""
import numpy as np
import pandas as pd

from src import config
from src.features import z


def score_season(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Weighted sum of the pillars, then re-scaled so value is a z-score.
    # NET_RATING is deliberately NOT used: it mostly measures the team.
    raw = sum(w * df[p] for p, w in config.WEIGHTS.items())
    df["VALUE"] = z(raw)

    # Hype check: what value would we expect from this player's scoring alone?
    slope, intercept = np.polyfit(df["PPG_Z"], df["VALUE"], deg=1)
    df["EXPECTED_VALUE"] = intercept + slope * df["PPG_Z"]
    df["RESIDUAL"] = df["VALUE"] - df["EXPECTED_VALUE"]

    df["LABEL"] = ""
    df.loc[df["RESIDUAL"] >= config.UNDERRATED_RESID, "LABEL"] = "Underrated"
    df.loc[(df["RESIDUAL"] <= config.OVERRATED_RESID) & (df["PPG_Z"] > 0), "LABEL"] = "Overrated"
    df.loc[df["VALUE"] >= config.ALL_NBA_Z, "LABEL"] = "All-NBA tier"  # wins over the others
    df["RANK"] = df["VALUE"].rank(ascending=False, method="first").astype(int)
    return df


LEADERBOARD_COLS = ["RANK", "PLAYER_NAME", "TEAM_ABBREVIATION", "AGE", "GP", "MPG", "PPG",
                    "VALUE", "RESIDUAL", "LABEL", "pillar_a", "pillar_b", "pillar_c",
                    "TS_PCT", "USG_PCT", "AST_PCT", "TOV_PCT", "OREB_PCT", "DREB_PCT",
                    "STL_100", "BLK_100"]


def main() -> pd.DataFrame:
    feats = pd.read_parquet(config.PROCESSED_DIR / "player_features.parquet")
    values = pd.concat([score_season(s) for _, s in feats.groupby("SEASON")], ignore_index=True)
    values.to_parquet(config.PROCESSED_DIR / "player_values.parquet", index=False)

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for season, sdf in values.groupby("SEASON"):
        board = sdf.sort_values("RANK")[LEADERBOARD_COLS].round(3)
        board.to_csv(config.OUTPUT_DIR / f"leaderboard_{season}.csv", index=False)
    print(f"Scored {len(values)} player-seasons; leaderboards in {config.OUTPUT_DIR}")
    return values


if __name__ == "__main__":
    main()
