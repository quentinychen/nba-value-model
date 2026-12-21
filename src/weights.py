"""Learn the pillar weights from winning, instead of setting them by hand.

The question: which pillars, measured LAST season, best predict how good a
team is THIS season? For every team-season we build a roster average of each
pillar (each player's previous-season score, weighted by his minutes on the
team this season) and regress the team's net rating on those averages.

Why next season and not the same season? Same-season team results leak into
some player numbers (on/off defense is literally team ratings), so a
same-season fit would reward whatever already measured the team. Using last
season's player scores keeps the inputs and the target apart.

Validation: leave one season out. Fit on every other season, predict the
left-out one, repeat. Random splits would let the model peek at the same
season's teams.

Run:  python -m src.weights
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src import config


def roster_minutes(raw: pd.DataFrame) -> pd.DataFrame:
    """Minutes per player per team-season.

    A traded player counts for each team only by the minutes he played
    there (from data/processed/player_team_minutes.parquet, built from the
    on/off files). Without that file, fall back to the player table, which
    puts all of a traded player's minutes on his last team.
    """
    path = config.PROCESSED_DIR / "player_team_minutes.parquet"
    if path.exists():
        return pd.read_parquet(path)[["SEASON", "TEAM_ID", "PLAYER_ID", "TEAM_MIN"]]
    print("No player_team_minutes.parquet: traded players count fully for their last team.")
    return raw[["SEASON", "TEAM_ID", "PLAYER_ID", "TOTAL_MIN"]].rename(
        columns={"TOTAL_MIN": "TEAM_MIN"})


def team_table(feats: pd.DataFrame, raw: pd.DataFrame, teams: pd.DataFrame) -> pd.DataFrame:
    """One row per team-season: minutes-weighted roster averages of last
    season's pillars, this season's net rating and last season's net rating."""
    raw = roster_minutes(raw)
    raw["YEAR"] = raw["SEASON"].str[:4].astype(int)
    f = feats[["PLAYER_ID", "SEASON"] + config.PILLARS].copy()
    f["YEAR"] = f["SEASON"].str[:4].astype(int) + 1  # last season's score, lined up with this season
    roster = raw.merge(f.drop(columns="SEASON"), on=["PLAYER_ID", "YEAR"], how="left")

    # Players with no score last season (rookies, injured, under 100 minutes)
    # get the average of last season's fringe players: a fair "unknown" guess.
    fringe = feats[~feats["ABOVE_FLOOR"]].copy()
    fringe["YEAR"] = fringe["SEASON"].str[:4].astype(int) + 1
    fringe_mean = fringe.groupby("YEAR")[config.PILLARS].mean()
    for p in config.PILLARS:
        roster[p] = roster[p].fillna(roster["YEAR"].map(fringe_mean[p]))

    roster = roster.dropna(subset=config.PILLARS)  # first season has no "last season"
    roster["W"] = roster["TEAM_MIN"]
    agg = roster.groupby(["SEASON", "TEAM_ID"]).apply(
        lambda g: pd.Series({p: np.average(g[p], weights=g["W"]) for p in config.PILLARS}
                            | {"TEAM_MIN": g["W"].sum()}),
        include_groups=False).reset_index()

    t = teams[["SEASON", "TEAM_ID", "TEAM_NAME", "NET_RATING"]]
    prev = t[["SEASON", "TEAM_ID", "NET_RATING"]].copy()
    prev["SEASON"] = prev["SEASON"].map(
        lambda s: config.season_label(int(s[:4]) + 1))
    out = agg.merge(t, on=["SEASON", "TEAM_ID"]).merge(
        prev.rename(columns={"NET_RATING": "NET_RATING_PREV"}), on=["SEASON", "TEAM_ID"], how="left")
    return out


def loso(df: pd.DataFrame, cols: list, alpha: float, positive: bool = True) -> np.ndarray:
    """Leave-one-season-out predictions."""
    pred = np.empty(len(df))
    for s in df["SEASON"].unique():
        test = (df["SEASON"] == s).values
        m = Ridge(alpha=alpha, positive=positive).fit(df.loc[~test, cols], df.loc[~test, "NET_RATING"])
        pred[test] = m.predict(df.loc[test, cols])
    return pred


def score(y, pred) -> dict:
    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
    r2 = float(1 - np.sum((y - pred) ** 2) / np.sum((y - np.mean(y)) ** 2))
    return {"rmse": round(rmse, 2), "r2": round(r2, 3)}


def main() -> dict:
    feats = pd.read_parquet(config.PROCESSED_DIR / "player_features.parquet")
    raw = pd.read_parquet(config.PROCESSED_DIR / "player_seasons_raw.parquet")
    teams = pd.read_parquet(config.PROCESSED_DIR / "team_seasons.parquet")

    df = team_table(feats, raw, teams)
    df = df[df["SEASON"] != config.CURRENT_SEASON].reset_index(drop=True)  # target not final yet
    print(f"{len(df)} team-seasons from {df['SEASON'].min()} to {df['SEASON'].max()}")
    # Traded players are split by the minutes they played for each team.
    print(f"Roster minutes per team-season: median {df['TEAM_MIN'].median():.0f} "
          f"(a full season is about {48 * 5 * 82})")
    y = df["NET_RATING"].values

    # Pick the ridge strength by the same leave-one-season-out error.
    errs = {a: score(y, loso(df, config.PILLARS, a))["rmse"] for a in config.RIDGE_ALPHAS}
    alpha = min(errs, key=errs.get)
    pred = loso(df, config.PILLARS, alpha)

    # Baselines the learned weights should beat
    df["HAND"] = sum(w * df[p] for p, w in config.WEIGHTS.items())
    df["EQUAL"] = df[config.PILLARS].mean(axis=1)
    results = {
        "learned weights": score(y, pred),
        "phase 1 hand weights": score(y, loso(df, ["HAND"], alpha)),
        "equal weights": score(y, loso(df, ["EQUAL"], alpha)),
        "last season's net rating": score(*_prev_baseline(df)),
        "always predict 0": score(y, np.zeros_like(y)),
    }
    print(f"\nLeave-one-season-out error predicting team net rating (ridge alpha={alpha}):")
    for name, r in results.items():
        print(f"  {name:26s} RMSE {r['rmse']:5.2f}   R^2 {r['r2']:6.3f}")

    final = Ridge(alpha=alpha, positive=True).fit(df[config.PILLARS], y)
    coefs = dict(zip(config.PILLARS, final.coef_))
    total = sum(coefs.values())
    if total <= 0:
        raise RuntimeError("Every learned weight is zero - keep the hand weights and investigate.")
    weights = {p: round(c / total, 3) for p, c in coefs.items()}
    print("\nNet rating points per +1 roster-average z, and the share each pillar gets:")
    for p in config.PILLARS:
        print(f"  {p}: {coefs[p]:6.2f}  -> weight {weights[p]:.3f}")

    out = {"weights": weights, "raw_coefficients": {p: round(float(c), 3) for p, c in coefs.items()},
           "alpha": alpha, "team_seasons": len(df), "validation": results}
    with open(config.WEIGHTS_FILE, "w") as f:
        json.dump(out, f, indent=2)
    return out


def _prev_baseline(df):
    have = df["NET_RATING_PREV"].notna()
    return df.loc[have, "NET_RATING"].values, df.loc[have, "NET_RATING_PREV"].values


if __name__ == "__main__":
    main()
