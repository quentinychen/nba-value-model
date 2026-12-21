"""Role clusters: group players by HOW they play, not how well.

nba_api has no per-season position, and positions are blurry anyway (is
Jokic a center?). Instead we describe each player-season with five style
numbers and his playing time, and let K-Means find groups of players who
play alike:

  USG_PCT          how much of the offense ends with him
  AST_PCT          how much he sets up teammates
  FG3A_RATE        share of his shots that are threes
  REB_PCT          share of available rebounds he grabs
  PAINT_PTS_SHARE  share of his points scored in the paint
  MPG              minutes per game: separates a bench creator from a star
                   creator, so shrinkage pulls each toward the right group

Run:  python -m src.roles
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src import config


def style_z(df: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """z-scores of the style numbers (clipped) against `ref`, one season's regulars."""
    cols = {}
    for c in config.ROLE_FEATURES:
        lo, hi = ref[c].quantile([config.CLIP_LOW, config.CLIP_HIGH])
        r = ref[c].clip(lo, hi)
        w = config.ROLE_FEATURE_WEIGHTS.get(c, 1.0)
        cols[c] = w * ((df[c].clip(lo, hi) - r.mean()) / r.std(ddof=0)).fillna(0)
    return pd.DataFrame(cols, index=df.index)


def style_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Within-season z-scores of the style numbers (clipped), so a 2014 and a
    2026 player are compared to their own league. Reference = regulars."""
    out = [style_z(s, s[s["ABOVE_FLOOR"]]) for _, s in df.groupby("SEASON")]
    return pd.concat(out).loc[df.index]


def name_clusters(centroids: np.ndarray) -> dict:
    """Give each cluster the name of the closest prototype in config.

    linear_sum_assignment finds the pairing of clusters to names with the
    smallest total distance, so no two clusters get the same name.
    """
    names = list(config.ROLE_PROTOTYPES)
    protos = np.array([config.ROLE_PROTOTYPES[n] for n in names])
    dist = ((centroids[:, None, :] - protos[None, :, :]) ** 2).sum(axis=2)
    rows, cols = linear_sum_assignment(dist)
    return {int(r): names[c] for r, c in zip(rows, cols)}


def fit_roles(feats: pd.DataFrame, X: pd.DataFrame = None):
    """K-Means on the regulars, pooled over all seasons, and a name per cluster.
    Same data and seed give the same clusters, so src/score_player.py can
    refit it instead of saving the model."""
    X = style_matrix(feats) if X is None else X
    km = KMeans(n_clusters=config.N_ROLES, n_init=20, random_state=config.RANDOM_STATE)
    km.fit(X[feats["ABOVE_FLOOR"].values])
    return km, name_clusters(km.cluster_centers_)


def main() -> pd.DataFrame:
    feats = pd.read_parquet(config.PROCESSED_DIR / "player_features.parquet")
    X = style_matrix(feats)

    # Fit on the regulars only (bench players with 100 minutes are noisy),
    # pooled over all seasons, then assign every player to the nearest cluster.
    fit_rows = feats["ABOVE_FLOOR"].values
    print("How well separated are the clusters? (silhouette, higher = cleaner)")
    sample = X[fit_rows].sample(min(3000, fit_rows.sum()), random_state=config.RANDOM_STATE)
    for k in range(4, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_STATE).fit(X[fit_rows])
        print(f"  k={k}: {silhouette_score(sample, km.predict(sample)):.3f}")

    km, names = fit_roles(feats, X)
    feats["ROLE"] = pd.Series(km.predict(X), index=feats.index).map(names)

    cent = pd.DataFrame(km.cluster_centers_, columns=config.ROLE_FEATURES).round(2)
    cent.index = [names[i] for i in range(len(cent))]
    cent["players"] = feats[fit_rows]["ROLE"].value_counts().reindex(cent.index)
    print(f"\nRole centroids (z-scores; k={config.N_ROLES}):")
    print(cent.to_string())

    # Three well-known examples per role from the latest full season help you
    # judge whether the names fit.
    last_full = config.SEASONS[-2]
    s = feats[(feats["SEASON"] == last_full) & feats["ABOVE_FLOOR"]]
    print(f"\nExamples from {last_full} (most minutes in each role):")
    for role, g in s.groupby("ROLE"):
        print(f"  {role:16s} " + ", ".join(g.nlargest(5, "TOTAL_MIN")["PLAYER_NAME"]))

    feats.to_parquet(config.PROCESSED_DIR / "player_features.parquet", index=False)
    return feats


if __name__ == "__main__":
    main()
