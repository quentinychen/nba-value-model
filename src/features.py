"""Step 3: filter to real samples and build the three pillars.

Run:  python -m src.features
"""
import numpy as np
import pandas as pd

from src import config


def minutes_floor(season_df: pd.DataFrame) -> float:
    """500 minutes, scaled by games played this season vs a full 82.

    The most games any player has played is a good proxy for how far the
    season got: ~72 in 2020-21, ~75 in 2019-20, and ~30 in December 2026.
    """
    games = min(season_df["GP"].max(), config.FULL_SEASON_GAMES)
    return config.MIN_MINUTES_FULL_SEASON * games / config.FULL_SEASON_GAMES


def clip(s: pd.Series) -> pd.Series:
    """Cap a feature at its 1st and 99th percentile so outliers can't dominate."""
    lo, hi = s.quantile([config.CLIP_LOW, config.CLIP_HIGH])
    return s.clip(lo, hi)


def z(s: pd.Series) -> pd.Series:
    """Standard score: 0 = league average this season, 1 = one std dev above."""
    return (s - s.mean()) / s.std(ddof=0)


def efficiency_vs_load(df: pd.DataFrame) -> pd.Series:
    """How far each player's TS% sits above what's normal for their usage.

    Fit TS% = a + b*USG + c*USG^2 with every player weighted by minutes,
    then return the residual (actual minus expected).
    """
    x, y, w = df["USG_PCT"], df["TS_PCT"], df["TOTAL_MIN"]
    # np.polyfit weights multiply the residuals, so pass sqrt(minutes)
    coefs = np.polyfit(x, y, deg=2, w=np.sqrt(w))
    return y - np.polyval(coefs, x)


def build_season(df: pd.DataFrame) -> pd.DataFrame:
    """All feature work for ONE season (z-scores never mix seasons)."""
    df = df.copy()
    raw_cols = ["TS_PCT", "USG_PCT", "AST_PCT", "TOV_PCT",
                "OREB_PCT", "DREB_PCT", "STL_100", "BLK_100"]
    for col in raw_cols:
        df[col] = clip(df[col])

    df["EFFICIENCY"] = clip(efficiency_vs_load(df))

    df["pillar_a"] = z(df["EFFICIENCY"]) + config.USAGE_VOLUME_CREDIT * z(df["USG_PCT"])
    df["pillar_b"] = z(df["AST_PCT"]) - config.TURNOVER_PENALTY * z(df["TOV_PCT"])
    df["pillar_c"] = pd.concat(
        [z(df["OREB_PCT"]), z(df["DREB_PCT"]), z(df["STL_100"]), z(df["BLK_100"])], axis=1
    ).mean(axis=1)
    df["PPG_Z"] = z(clip(df["PPG"]))
    return df


def main() -> pd.DataFrame:
    data = pd.read_parquet(config.PROCESSED_DIR / "player_seasons_raw.parquet")
    out, counts = [], []
    for season, sdf in data.groupby("SEASON", sort=True):
        floor = minutes_floor(sdf)
        kept = sdf[sdf["TOTAL_MIN"] >= floor]
        counts.append((season, round(floor), len(sdf), len(kept)))
        out.append(build_season(kept))
    features = pd.concat(out, ignore_index=True)
    features.to_parquet(config.PROCESSED_DIR / "player_features.parquet", index=False)

    print(pd.DataFrame(counts, columns=["season", "min_floor", "players", "kept"]).to_string(index=False))
    return features


if __name__ == "__main__":
    main()
