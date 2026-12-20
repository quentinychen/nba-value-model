"""Shrinkage: pull small samples toward what we'd expect anyway.

A player with 900 minutes and a great pillar score might be great, or might
have had a lucky stretch. Shrinkage blends his number with a prior guess,
trusting his own number more as his minutes grow:

    shrunk = (minutes * raw + k * prior) / (minutes + k)

k is "how many minutes the prior is worth". At k minutes played, the player
is half his own number and half the prior. We don't guess k: for each pillar
we try a grid and keep the k whose shrunk scores best predict the SAME
player's score next season (that's what "real" skill should do).

Prior for past seasons: the average of the player's role cluster (or the
league average, whichever predicts better). For the in-progress season, the
prior is the player's own shrunk score from last season, when he has one.

Run:  python -m src.shrink
"""
import json

import numpy as np
import pandas as pd

from src import config


def role_means(df: pd.DataFrame, pillar: str) -> pd.Series:
    """Minutes-weighted pillar average of regulars in the same season and role."""
    ref = df[df["ABOVE_FLOOR"]]
    w = ref[pillar] * ref["TOTAL_MIN"]
    means = (w.groupby([ref["SEASON"], ref["ROLE"]]).sum()
             / ref["TOTAL_MIN"].groupby([ref["SEASON"], ref["ROLE"]]).sum())
    idx = pd.MultiIndex.from_frame(df[["SEASON", "ROLE"]])
    return pd.Series(means.reindex(idx).fillna(0).values, index=df.index)


def shrink(raw, minutes, prior, k):
    return (minutes * raw + k * prior) / (minutes + k)


def next_season_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Rows of (this season, next season) for the same player. The target
    season must be complete and the player a regular in it."""
    df = df.copy()
    df["YEAR"] = df["SEASON"].str[:4].astype(int)
    nxt = df[df["ABOVE_FLOOR"] & (df["SEASON"] != config.CURRENT_SEASON)]
    nxt = nxt[["PLAYER_ID", "YEAR"] + config.PILLARS].copy()
    nxt["YEAR"] -= 1
    return df.reset_index().merge(nxt, on=["PLAYER_ID", "YEAR"], suffixes=("", "_NEXT"))


def learn_k(df: pd.DataFrame) -> dict:
    pairs = next_season_pairs(df[df["SEASON"] != config.CURRENT_SEASON])
    print(f"Learning k from {len(pairs)} player pairs (this season -> next season)")
    choices = {}
    for p in config.PILLARS:
        priors = {"league average": pd.Series(0.0, index=pairs.index),
                  "role average": pairs[f"{p}_ROLE_PRIOR"]}
        best = None
        for prior_name, prior in priors.items():
            errs = []
            for k in config.SHRINK_K_GRID:
                pred = shrink(pairs[p], pairs["TOTAL_MIN"], prior, k)
                errs.append(((pred - pairs[f"{p}_NEXT"]) ** 2).mean())
            i = int(np.argmin(errs))
            print(f"  {p} prior={prior_name:14s} error by k: "
                  + " ".join(f"{k}:{e:.3f}" for k, e in zip(config.SHRINK_K_GRID, errs)))
            if best is None or errs[i] < best["error"]:
                best = {"k": config.SHRINK_K_GRID[i], "prior": prior_name,
                        "error": round(float(errs[i]), 4), "error_no_shrink": round(float(errs[0]), 4)}
        choices[p] = best
        print(f"  -> {p}: k = {best['k']} minutes toward the {best['prior']}"
              f" (error {best['error_no_shrink']} -> {best['error']})\n")
    return choices


def main() -> pd.DataFrame:
    feats = pd.read_parquet(config.PROCESSED_DIR / "player_features.parquet")
    for p in config.PILLARS:
        # If this step already ran, start again from the unshrunk scores
        # instead of shrinking twice.
        if f"{p}_raw" in feats:
            feats[p] = feats[f"{p}_raw"]
        feats[f"{p}_raw"] = feats[p]
        feats[f"{p}_ROLE_PRIOR"] = role_means(feats, p)

    choices = learn_k(feats)

    past = feats["SEASON"] != config.CURRENT_SEASON
    for p, c in choices.items():
        prior = feats[f"{p}_ROLE_PRIOR"] if c["prior"] == "role average" else 0.0
        feats.loc[past, p] = shrink(feats[f"{p}_raw"], feats["TOTAL_MIN"], prior, c["k"])[past]

    # In-progress season: lean on last season's (already shrunk) score.
    last = config.SEASONS[-2]
    prev = feats[feats["SEASON"] == last].set_index("PLAYER_ID")
    cur = feats["SEASON"] == config.CURRENT_SEASON
    for p, c in choices.items():
        fallback = feats[f"{p}_ROLE_PRIOR"] if c["prior"] == "role average" else 0.0
        fallback = pd.Series(fallback, index=feats.index)
        prior = feats["PLAYER_ID"].map(prev[p]).fillna(fallback)
        feats.loc[cur, p] = shrink(feats[f"{p}_raw"], feats["TOTAL_MIN"], prior, c["k"])[cur]
    has_prev = feats.loc[cur, "PLAYER_ID"].isin(prev.index).mean()
    print(f"{config.CURRENT_SEASON}: {has_prev:.0%} of players blended with their {last} score")

    feats = feats.drop(columns=[f"{p}_ROLE_PRIOR" for p in config.PILLARS])
    feats.to_parquet(config.PROCESSED_DIR / "player_features.parquet", index=False)
    with open(config.PROCESSED_DIR / "shrinkage.json", "w") as f:
        json.dump(choices, f, indent=2)
    return feats


if __name__ == "__main__":
    main()
