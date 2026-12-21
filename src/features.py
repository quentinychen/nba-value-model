"""Build the four pillars for every player-season.

Phase 2 changes from phase 1:
  - Every player with 100+ minutes gets pillar scores (the team model and
    shrinkage need bench players too). The z-scores still use the players
    above the minutes floor as the reference group, so the scale is the same.
  - Pillar A gets a small credit for self-creation (unassisted makes).
  - New pillar D, defense: tracking, hustle and on/off, averaged over two seasons.

Dec 21, 2026 changes (each checked against team net rating and DARKO):
  - New pillar E, spacing: shrunk three-pointers made per 100 possessions.
  - Pillar A no longer credits self-creation; pillar D no longer uses on/off.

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


def z(s: pd.Series) -> pd.Series:
    """Standard score: 0 = average of this group, 1 = one std dev above."""
    return (s - s.mean()) / s.std(ddof=0)


class Scaler:
    """Clip and z-score using a REFERENCE group (players above the floor),
    then apply the same numbers to everyone. That way a 150-minute player is
    measured on the same ruler as the regulars instead of moving the ruler."""

    def __init__(self, ref: pd.DataFrame):
        self.ref = ref

    def clip(self, s: pd.Series, col: str) -> pd.Series:
        lo, hi = self.ref[col].quantile([config.CLIP_LOW, config.CLIP_HIGH])
        return s.clip(lo, hi)

    def z(self, s: pd.Series, col: str) -> pd.Series:
        r = self.clip(self.ref[col], col)
        return (self.clip(s, col) - r.mean()) / r.std(ddof=0)


def efficiency_curve(ref: pd.DataFrame) -> np.ndarray:
    """Fit TS% = a + b*USG + c*USG^2 on the regulars, weighted by minutes.

    The fit uses clipped values so a few extreme shooters can't bend it.
    np.polyfit weights multiply the residuals, so pass sqrt(minutes).
    """
    x = ref["USG_PCT"].clip(*ref["USG_PCT"].quantile([config.CLIP_LOW, config.CLIP_HIGH]))
    y = ref["TS_PCT"].clip(*ref["TS_PCT"].quantile([config.CLIP_LOW, config.CLIP_HIGH]))
    return np.polyfit(x, y, deg=2, w=np.sqrt(ref["TOTAL_MIN"]))


def two_season_average(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Average each column over this season and last, weighted by minutes.

    One season of defensive tracking is mostly noise; two seasons halves it.
    If a player has no previous season, his single season is used.
    """
    df = df.copy()
    df["YEAR"] = df["SEASON"].str[:4].astype(int)
    prev = df[["PLAYER_ID", "YEAR", "TOTAL_MIN"] + cols].copy()
    prev["YEAR"] += 1  # last season's row lines up with this season
    m = df.merge(prev, on=["PLAYER_ID", "YEAR"], how="left", suffixes=("", "_PREV"))
    for c in cols:
        w_now = m["TOTAL_MIN"].where(m[c].notna(), 0)
        w_prev = m["TOTAL_MIN_PREV"].where(m[f"{c}_PREV"].notna(), 0).fillna(0)
        total = w_now + w_prev
        m[c] = ((m[c].fillna(0) * w_now + m[f"{c}_PREV"].fillna(0) * w_prev) / total).where(total > 0)
    return m.drop(columns=["YEAR", "TOTAL_MIN_PREV"] + [f"{c}_PREV" for c in cols])


def add_defense_parts(data: pd.DataFrame, defense: pd.DataFrame) -> pd.DataFrame:
    df = data.merge(defense, on=["SEASON", "PLAYER_ID"], how="left")
    # Per-36-minute rates, so starters and bench players compare fairly
    if "CONTESTED_SHOTS" in df:
        df["CONTESTS_36"] = df["CONTESTED_SHOTS"] / df["TOTAL_MIN"] * 36
        df["DEFLECTIONS_36"] = df["DEFLECTIONS"] / df["TOTAL_MIN"] * 36
    else:
        df["CONTESTS_36"] = df["DEFLECTIONS_36"] = np.nan
    return two_season_average(df, config.DEFENSE_PARTS)


def spacing(df: pd.DataFrame, ref: pd.DataFrame) -> pd.Series:
    """Spacing / gravity proxy: three-point volume times (shrunk) accuracy.

    A shooter defenders must stay attached to bends the defense even when he
    never touches the ball, which usage and assists can't see. 3P% is noisy
    (it takes ~750 attempts to settle), so each player's 3P% is pulled toward
    the season average by SPACING_PRIOR_ATTEMPTS phantom attempts first.
    """
    lg = (ref["FG3M_100"] * ref["TOTAL_MIN"]).sum() / (ref["FG3A_100"] * ref["TOTAL_MIN"]).sum()
    if {"FG3A", "GP"} <= set(df.columns):
        att = df["FG3A"] * df["GP"]          # season three-point attempts
    else:                                    # src/score_player.py: estimate them
        att = df["FG3A_100"] * df["TOTAL_MIN"] / 48
    pct = (df["FG3M_100"] / df["FG3A_100"]).where(df["FG3A_100"] > 0, lg)
    k = config.SPACING_PRIOR_ATTEMPTS
    pct = (att * pct + k * lg) / (att + k)
    return df["FG3A_100"] * pct


def add_pillars(df: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """The four pillars, measured on the ruler of `ref` (one season's regulars).

    build_season passes that season's own players; src/score_player.py passes
    your own players with the same season's regulars, so both use one formula.
    """
    df, ref = df.copy(), ref.copy()
    df["SPACING"], ref["SPACING"] = spacing(df, ref), spacing(ref, ref)
    # Pillar A: efficiency for the load, plus volume and self-creation
    coefs = efficiency_curve(ref)
    df["EFFICIENCY"] = df["TS_PCT"] - np.polyval(coefs, df["USG_PCT"])
    ref["EFFICIENCY"] = ref["TS_PCT"] - np.polyval(coefs, ref["USG_PCT"])
    sc = Scaler(ref)
    df["pillar_a"] = (sc.z(df["EFFICIENCY"], "EFFICIENCY")
                      + config.USAGE_VOLUME_CREDIT * sc.z(df["USG_PCT"], "USG_PCT")
                      + config.SELF_CREATION_CREDIT * sc.z(df["UAST_SHARE"], "UAST_SHARE").fillna(0))
    # Pillar B: playmaking and ball security
    df["pillar_b"] = sc.z(df["AST_PCT"], "AST_PCT") - config.TURNOVER_PENALTY * sc.z(df["TOV_PCT"], "TOV_PCT")
    # Pillar C: rebounding and box-score defense
    df["pillar_c"] = pd.concat([sc.z(df[c], c) for c in
                                ["OREB_PCT", "DREB_PCT", "STL_100", "BLK_100"]], axis=1).mean(axis=1)
    # Pillar D: tracking and hustle defense. Average of whatever parts
    # exist (hustle starts in 2015-16), 0 = league average if none do.
    parts = [sc.z(df[c], c) for c in config.DEFENSE_PARTS if ref[c].notna().any()]
    df["pillar_d"] = pd.concat(parts, axis=1).mean(axis=1).fillna(0) if parts else 0.0
    df["PPG_Z"] = sc.z(df["PPG"], "PPG")
    # Pillar E: spacing (three-point volume x shrunk accuracy)
    df["pillar_e"] = sc.z(df["SPACING"], "SPACING")
    return df


def build_season(df: pd.DataFrame) -> pd.DataFrame:
    """All feature work for ONE season (z-scores never mix seasons)."""
    df = df.copy()
    floor = minutes_floor(df)
    df["ABOVE_FLOOR"] = df["TOTAL_MIN"] >= floor
    df = df[df["TOTAL_MIN"] >= config.MIN_MINUTES_SCORED].copy()
    return add_pillars(df, df[df["ABOVE_FLOOR"]])


def main() -> pd.DataFrame:
    data = pd.read_parquet(config.PROCESSED_DIR / "player_seasons_raw.parquet")
    defense = pd.read_parquet(config.PROCESSED_DIR / "player_defense_raw.parquet")
    data = add_defense_parts(data, defense)

    out, counts = [], []
    for season, sdf in data.groupby("SEASON", sort=True):
        built = build_season(sdf)
        counts.append((season, round(minutes_floor(sdf)), len(sdf), len(built),
                       int(built["ABOVE_FLOOR"].sum())))
        out.append(built)
    features = pd.concat(out, ignore_index=True)
    features.to_parquet(config.PROCESSED_DIR / "player_features.parquet", index=False)

    print(pd.DataFrame(counts, columns=["season", "min_floor", "players", "scored_100+",
                                        "above_floor"]).to_string(index=False))
    return features


if __name__ == "__main__":
    main()
