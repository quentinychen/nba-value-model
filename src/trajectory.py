"""Phase 5: will a player improve or decline next season?

For every player who was a regular in two seasons in a row, the target is
how much his value score changed from season t to season t+1. Everything
the models see is known at the end of season t.

Four models, each tested by leaving one target season out (train on every
other season, predict the one it never saw):
  1. No change:            next season = this season.
  2. Regression to mean:   change = a + b * value. Great seasons tend to be
                           followed by less great ones, and the reverse.
  3. Age curve:            regression to the mean + a smooth curve in age
                           + last season's trend.
  4. Full model:           gradient boosting on career stage, value, minutes,
                           pillars and role (config.TRAJECTORY_FEATURES).

The simpler models are the bar to clear: a fancy model that can't beat
"good players drift back toward average, young players get better" isn't
learning anything new.

Run:  python -m src.trajectory
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import SplineTransformer, StandardScaler

from src import config
from src.archetypes import player_scores
from src.model import load_weights

F = config.TRAJECTORY_FEATURES
T = config.CHANGE_THRESHOLD


# ---- 1. One row per player-season, with everything known at its end ---------

def career_info(players: pd.DataFrame) -> pd.DataFrame:
    """Draft year and pick from the NBA's draft history. Undrafted players
    count their career from the first season we see them, unless that's our
    first season (2013-14), where we can't tell when they started."""
    draft = pd.read_parquet(config.RAW_DIR / "draft_history.parquet")
    draft = draft.sort_values("SEASON").drop_duplicates("PERSON_ID")
    draft = draft.set_index("PERSON_ID")
    out = players[["PLAYER_ID", "YEAR"]].copy()
    draft_year = out["PLAYER_ID"].map(draft["SEASON"].astype(int))
    first_seen = out.groupby("PLAYER_ID")["YEAR"].transform("min")
    first_seen = first_seen.where(first_seen > config.FIRST_SEASON_START)
    out["YEARS_SINCE_DRAFT"] = out["YEAR"] - draft_year.fillna(first_seen)
    out["DRAFT_PICK"] = out["PLAYER_ID"].map(draft["OVERALL_PICK"]).fillna(config.UNDRAFTED_PICK)
    return out[["YEARS_SINCE_DRAFT", "DRAFT_PICK"]]


def player_table(feats: pd.DataFrame, weights: dict) -> pd.DataFrame:
    p = player_scores(feats, weights)  # VALUE for every scored player, same ruler as leaderboards
    p["YEAR"] = p["SEASON"].str[:4].astype(int)
    # The same score from the unshrunk pillars. A big gap means shrinkage
    # pulled hard: a small or unusual sample we shouldn't fully trust.
    raw = feats.assign(**{q: feats[f"{q}_raw"] for q in config.PILLARS})
    p["VALUE_RAW"] = player_scores(raw, weights)["VALUE"].values
    p["RAW_GAP"] = p["VALUE_RAW"] - p["VALUE"]
    p["GP_SHARE"] = p["GP"] / p.groupby("SEASON")["GP"].transform("max")
    p[["YEARS_SINCE_DRAFT", "DRAFT_PICK"]] = career_info(p).values

    prev = p[["PLAYER_ID", "YEAR", "VALUE"]].rename(columns={"VALUE": "VALUE_PREV"})
    prev["YEAR"] += 1
    p = p.merge(prev, on=["PLAYER_ID", "YEAR"], how="left")
    p["VALUE_TREND"] = p["VALUE"] - p["VALUE_PREV"]  # NaN when he wasn't scored last season
    p["ROLE"] = pd.Categorical(p["ROLE"], categories=list(config.ROLE_PROTOTYPES))
    return p


def pairs(p: pd.DataFrame) -> pd.DataFrame:
    """Season t -> season t+1, for players who were regulars in both, and
    only when t+1 is a finished season."""
    nxt = p[p["ABOVE_FLOOR"] & (p["SEASON"] != config.CURRENT_SEASON)]
    nxt = nxt[["PLAYER_ID", "YEAR", "VALUE", "TOTAL_MIN", "TEAM_ABBREVIATION"]].copy()
    nxt["YEAR"] -= 1
    out = p[p["ABOVE_FLOOR"]].merge(nxt, on=["PLAYER_ID", "YEAR"], suffixes=("", "_NEXT"))
    out["CHANGE"] = out["VALUE_NEXT"] - out["VALUE"]
    out["TARGET_SEASON"] = out["YEAR"].add(1).map(config.season_label)
    return out.reset_index(drop=True)


# ---- 2. The models -------------------------------------------------------------

class NoChange:
    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.zeros(len(X))


def regression_to_mean():
    return make_pipeline(
        make_column_transformer(("passthrough", ["VALUE"]), remainder="drop"),
        LinearRegression())


def age_curve():
    """Value + a smooth curve in age + last season's trend (0 if unknown)."""
    ct = make_column_transformer(
        (SplineTransformer(n_knots=config.AGE_KNOTS, degree=3), ["AGE"]),
        ("passthrough", ["VALUE", "TREND0"]), remainder="drop")
    return make_pipeline(ct, StandardScaler(), Ridge(alpha=1.0))


def full_model():
    return HistGradientBoostingRegressor(**config.GBM_PARAMS, categorical_features="from_dtype",
                                         random_state=config.RANDOM_STATE)


MODELS = {"No change": NoChange, "Regression to the mean": regression_to_mean,
          "Age curve": age_curve, "Full model": full_model}


def inputs(df: pd.DataFrame) -> pd.DataFrame:
    X = df[F].copy()
    X["TREND0"] = df["VALUE_TREND"].fillna(0)  # the linear model can't take blanks
    return X


def leave_one_season_out(d: pd.DataFrame) -> pd.DataFrame:
    """Out-of-sample predicted change for every pair, from every model."""
    X, y = inputs(d), d["CHANGE"]
    preds = pd.DataFrame(index=d.index, columns=list(MODELS), dtype=float)
    for s in sorted(d["TARGET_SEASON"].unique()):
        test = (d["TARGET_SEASON"] == s).values
        for name, make in MODELS.items():
            m = make().fit(X[~test], y[~test])
            preds.loc[test, name] = m.predict(X[test])
    return preds


def score(d: pd.DataFrame, pred: pd.Series) -> dict:
    y = d["CHANGE"]
    up, down = y >= T, y <= -T
    # How often the model's 25 most likely risers (or fallers) per season actually did.
    hits_up, hits_down = [], []
    for _, g in d.assign(P=pred).groupby("TARGET_SEASON"):
        hits_up.append((g.nlargest(25, "P")["CHANGE"] >= T).mean())
        hits_down.append((g.nsmallest(25, "P")["CHANGE"] <= -T).mean())
    return {
        "rmse": round(float(np.sqrt(((pred - y) ** 2).mean())), 4),
        "r2_change": round(float(1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()), 4),
        "rmse_next_value": round(float(np.sqrt(((d["VALUE"] + pred - d["VALUE_NEXT"]) ** 2).mean())), 4),
        "auc_improve": round(float(roc_auc_score(up, pred)), 4) if pred.std() > 0 else 0.5,
        "auc_decline": round(float(roc_auc_score(down, -pred)), 4) if pred.std() > 0 else 0.5,
        "top25_improve_hit": round(float(np.mean(hits_up)), 4),
        "top25_decline_hit": round(float(np.mean(hits_down)), 4),
    }


def importance(d: pd.DataFrame) -> pd.Series:
    """How much worse the full model gets on unseen seasons when one input is
    shuffled (permutation importance), averaged over the test seasons."""
    X, y = inputs(d)[F], d["CHANGE"]
    rows = []
    for s in sorted(d["TARGET_SEASON"].unique()):
        test = (d["TARGET_SEASON"] == s).values
        m = full_model().fit(X[~test], y[~test])
        r = permutation_importance(m, X[test], y[test], n_repeats=5,
                                   random_state=config.RANDOM_STATE,
                                   scoring="neg_root_mean_squared_error")
        rows.append(r.importances_mean)
    return pd.Series(np.mean(rows, axis=0), index=F).sort_values(ascending=False)


# ---- 3. Projections -------------------------------------------------------------

def chances(pred: np.ndarray, residuals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Chance of improving / declining by the threshold: add every
    out-of-sample miss the model made to this prediction and count how often
    the result crosses the line. No bell-curve assumption needed."""
    out = pred[:, None] + residuals[None, :]
    return (out >= T).mean(axis=1), (out <= -T).mean(axis=1)


def project(p: pd.DataFrame, d: pd.DataFrame, best: str, residuals: np.ndarray,
            from_season: str) -> pd.DataFrame:
    """Train on every pair whose target season is before the one being
    projected, then project the regulars of `from_season` one season ahead."""
    to_season = config.season_label(int(from_season[:4]) + 1)
    train = d[d["TARGET_SEASON"] < to_season]
    m = MODELS[best]().fit(inputs(train), train["CHANGE"])
    cur = p[(p["SEASON"] == from_season) & p["ABOVE_FLOOR"]].copy()
    cur["PRED_CHANGE"] = m.predict(inputs(cur))
    cur["PROJECTED_VALUE"] = cur["VALUE"] + cur["PRED_CHANGE"]
    cur["CHANCE_IMPROVE"], cur["CHANCE_DECLINE"] = chances(cur["PRED_CHANGE"].values, residuals)
    cur["PROJECTION_FOR"] = to_season
    return cur.sort_values("PRED_CHANGE", ascending=False)


def live_check(early: pd.DataFrame, p: pd.DataFrame) -> dict:
    """Projections for this season (made from last season only) against this
    season so far. This season's scores are still blended with last season's,
    which squeezes every change toward zero, so compare ranks, not sizes."""
    now = p[(p["SEASON"] == config.CURRENT_SEASON) & p["ABOVE_FLOOR"]][["PLAYER_ID", "VALUE"]]
    m = early.merge(now, on="PLAYER_ID", suffixes=("", "_NOW"))
    m["CHANGE_SO_FAR"] = m["VALUE_NOW"] - m["VALUE"]
    rho = spearmanr(m["PRED_CHANGE"], m["CHANGE_SO_FAR"]).statistic
    return {"players": int(len(m)), "spearman": round(float(rho), 3),
            "top25_risers_up_so_far": round(float((m.nlargest(25, "PRED_CHANGE")["CHANGE_SO_FAR"] > 0).mean()), 3),
            "top25_fallers_down_so_far": round(float((m.nsmallest(25, "PRED_CHANGE")["CHANGE_SO_FAR"] < 0).mean()), 3)}


# ---- 4. Run ----------------------------------------------------------------------

def main() -> dict:
    feats = pd.read_parquet(config.PROCESSED_DIR / "player_features.parquet")
    p = player_table(feats, load_weights())
    d = pairs(p)
    pd.set_option("display.width", 220)
    print(f"{len(d)} player pairs (regular in season t and t+1), "
          f"{d['TARGET_SEASON'].nunique()} target seasons")
    print(f"Change in value: mean {d['CHANGE'].mean():+.3f}, sd {d['CHANGE'].std():.3f}; "
          f"{(d['CHANGE'] >= T).mean():.0%} improved by {T}+, {(d['CHANGE'] <= -T).mean():.0%} declined by {T}+")

    regulars = p[p["ABOVE_FLOOR"] & (p["YEAR"] < int(config.CURRENT_SEASON[:4]) - 1)]
    kept = regulars.merge(d[["PLAYER_ID", "YEAR"]], on=["PLAYER_ID", "YEAR"], how="left", indicator=True)
    print(f"{(kept['_merge'] == 'left_only').mean():.0%} of regulars were not regulars the next "
          "season (injury, a smaller role or out of the league): not in the training pairs")

    preds = leave_one_season_out(d)
    results = {name: score(d, preds[name]) for name in MODELS}
    print("\nUnseen seasons (leave one target season out):")
    print(pd.DataFrame(results).T.to_string())

    # The model with the smallest error on unseen seasons makes the projections.
    best = min(results, key=lambda n: results[n]["rmse"])
    print(f"\nProjections use: {best}")
    residuals = (d["CHANGE"] - preds[best]).values

    by_age = d.groupby(d["AGE"].clip(19, 37).round())["CHANGE"].agg(["mean", "count"])
    imp = importance(d)
    print("\nWhat the full model leans on (RMSE lost when shuffled):")
    print(imp.round(4).to_string())

    # Back-test table: every pair with its out-of-sample predictions.
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    keep = ["TARGET_SEASON", "PLAYER_NAME", "TEAM_ABBREVIATION", "AGE", "ROLE", "VALUE",
            "VALUE_NEXT", "CHANGE"]
    bt = pd.concat([d[keep], preds.add_prefix("PRED_")], axis=1)
    bt.round(3).to_csv(config.OUTPUT_DIR / "trajectory_backtest.csv", index=False)

    last = config.SEASONS[-2]
    early = project(p, d, best, residuals, last)  # this season, from last season only
    nxt = project(p, d, best, residuals, config.CURRENT_SEASON)  # next season, from this season so far
    live = live_check(early, p)
    print(f"\n{config.CURRENT_SEASON} so far vs projections made from {last}: {live}")

    out_cols = ["PROJECTION_FOR", "PLAYER_NAME", "TEAM_ABBREVIATION", "AGE", "YEARS_SINCE_DRAFT",
                "ROLE", "TOTAL_MIN", "VALUE", "PRED_CHANGE", "PROJECTED_VALUE",
                "CHANCE_IMPROVE", "CHANCE_DECLINE"]
    for proj in (early, nxt):
        season = proj["PROJECTION_FOR"].iloc[0]
        proj[out_cols].round(3).to_csv(config.OUTPUT_DIR / f"projections_{season}.csv", index=False)
    show = ["PLAYER_NAME", "TEAM_ABBREVIATION", "AGE", "VALUE", "PRED_CHANGE",
            "CHANCE_IMPROVE", "CHANCE_DECLINE"]
    print(f"\nMost likely to improve in {nxt['PROJECTION_FOR'].iloc[0]} (from {config.CURRENT_SEASON} so far):")
    print(nxt.head(12)[show].round(2).to_string(index=False))
    print("\nMost likely to decline:")
    print(nxt.tail(12)[::-1][show].round(2).to_string(index=False))

    summary = {
        "pairs": int(len(d)), "target_seasons": int(d["TARGET_SEASON"].nunique()),
        "threshold": T, "change_sd": round(float(d["CHANGE"].std()), 4),
        "share_improved": round(float((d["CHANGE"] >= T).mean()), 4),
        "share_declined": round(float((d["CHANGE"] <= -T).mean()), 4),
        "test": results, "best": best,
        "importance": imp.round(4).to_dict(),
        "by_age": {int(a): {"mean": round(float(r["mean"]), 3), "n": int(r["count"])}
                   for a, r in by_age.iterrows()},
        "live_check": live,
    }
    with open(config.PROCESSED_DIR / "trajectory.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    main()
