"""Phase 4: championship archetypes. How are contenders built?

Steps:
  1. Describe every team-season by its rotation (8 players with the most
     regular-season minutes for that team): its best and second-best player,
     its depth, how much it shoots threes, protects the rim and defends, and
     how many minutes go to big men.
  2. Group the conference finalists (4 a season) into a few archetypes with
     K-Means, and name them after looking at them.
  3. Test whether roster build predicts a deep run: a logistic regression of
     "reached the conference finals", trained on every season but one and
     tested on the season it never saw. It has to beat plain regular-season
     net rating, which already says who was good.
  4. Place this season's teams: nearest archetype and chance of a deep run.

Run:  python -m src.archetypes
"""
import json

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score, silhouette_score

from src import config
from src.model import load_weights

F = config.ARCHETYPE_FEATURES
ROLES = list(config.ROLE_PROTOTYPES)


# ---- 1. Describe each team-season ---------------------------------------------

def player_scores(feats: pd.DataFrame, weights: dict) -> pd.DataFrame:
    """A value score for EVERY scored player (not only the regulars), on the
    same ruler as the leaderboards: z against the regulars of that season."""
    out = []
    for _, s in feats.groupby("SEASON"):
        s = s.copy()
        raw = sum(w * s[p] for p, w in weights.items())
        ref = raw[s["ABOVE_FLOOR"]]
        s["VALUE"] = (raw - ref.mean()) / ref.std(ddof=0)
        out.append(s)
    return pd.concat(out, ignore_index=True)


def rotations(players: pd.DataFrame) -> pd.DataFrame:
    """Top players by minutes for each team, from the on/off files.

    The on/off files list minutes per team, so a player traded in February
    counts only for the minutes he played for each team. Players under 100
    minutes have no score; they almost never make a top 8, and if one does
    he gets the season's 5th-percentile score (a fringe player).
    """
    frames = []
    for season in config.SEASONS:
        files = sorted((config.RAW_DIR / "onoff").glob(f"onoff_{season}_*.parquet"))
        on = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
        on = on[on["COURT_STATUS"] == "On"][["TEAM_ID", "TEAM_ABBREVIATION",
                                              "VS_PLAYER_ID", "MIN"]]
        on = on.rename(columns={"VS_PLAYER_ID": "PLAYER_ID", "MIN": "TEAM_MIN"})
        on.insert(0, "SEASON", season)
        frames.append(on)
    rot = pd.concat(frames, ignore_index=True)
    rot = (rot.sort_values("TEAM_MIN", ascending=False)
              .groupby(["SEASON", "TEAM_ID"]).head(config.ROTATION_SIZE))

    cols = ["SEASON", "PLAYER_ID", "PLAYER_NAME", "ROLE", "VALUE",
            "FG3A_RATE", "BLK_100", "pillar_d"]
    rot = rot.merge(players[cols], on=["SEASON", "PLAYER_ID"], how="left")
    fringe = players.groupby("SEASON")["VALUE"].quantile(0.05)
    missing = rot["VALUE"].isna()
    if missing.any():
        print(f"{missing.sum()} rotation players had no score; given a fringe score.")
    rot["VALUE"] = rot["VALUE"].fillna(rot["SEASON"].map(fringe))
    for c in ["FG3A_RATE", "BLK_100", "pillar_d"]:
        rot[c] = rot[c].fillna(rot.groupby("SEASON")[c].transform("median"))
    return rot


def describe_team(g: pd.DataFrame) -> pd.Series:
    by_value = g.sort_values("VALUE", ascending=False)
    lo, hi = config.DEPTH_SLOTS
    w = g["TEAM_MIN"]
    roles = g.groupby("ROLE")["TEAM_MIN"].sum().reindex(ROLES, fill_value=0) / w.sum()
    out = {
        "TEAM_ABBREVIATION": g["TEAM_ABBREVIATION"].iloc[0],
        "STAR1_NAME": by_value["PLAYER_NAME"].iloc[0],
        "STAR2_NAME": by_value["PLAYER_NAME"].iloc[1],
        "STAR1": by_value["VALUE"].iloc[0],
        "STAR2": by_value["VALUE"].iloc[1],
        "DEPTH": by_value["VALUE"].iloc[lo - 1:hi].mean(),
        "THREE_RATE": np.average(g["FG3A_RATE"], weights=w),
        "RIM_PROTECT": np.average(g["BLK_100"], weights=w),
        "DEFENSE": np.average(g["pillar_d"], weights=w),
        "BIG_SHARE": roles["Rim big"] + roles["Frontcourt hub"],
    }
    out |= {f"SHARE_{r}": roles[r] for r in ROLES}
    return pd.Series(out)


def team_table(rot: pd.DataFrame, teams: pd.DataFrame, playoffs: pd.DataFrame) -> pd.DataFrame:
    """One row per team-season: raw roster numbers, their within-season
    z-scores (columns ending _Z), regular-season net rating and playoff result."""
    t = rot.groupby(["SEASON", "TEAM_ID"]).apply(describe_team, include_groups=False).reset_index()
    t = t.merge(teams[["SEASON", "TEAM_ID", "TEAM_NAME", "NET_RATING"]], on=["SEASON", "TEAM_ID"])
    for c in F + ["NET_RATING"]:
        t[f"{c}_Z"] = t.groupby("SEASON")[c].transform(lambda s: (s - s.mean()) / s.std(ddof=0))

    res = playoffs[["SEASON", "TEAM_ID", "ROUND", "CHAMPION"]]
    t = t.merge(res, on=["SEASON", "TEAM_ID"], how="left")
    t["ROUND"] = t["ROUND"].fillna(0).astype(int)       # 0 = missed the playoffs
    t["CHAMPION"] = t["CHAMPION"].fillna(False).astype(bool)
    t["HAS_RESULT"] = t["SEASON"].isin(playoffs["SEASON"])
    t["CONTENDER"] = t["ROUND"] >= config.CONTENDER_ROUND
    return t


# ---- 2. Archetypes of the conference finalists -------------------------------

def name_archetypes(centroids: np.ndarray) -> dict:
    names = list(config.ARCHETYPE_PROTOTYPES)
    protos = np.array([config.ARCHETYPE_PROTOTYPES[n] for n in names])
    dist = ((centroids[:, None, :] - protos[None, :, :]) ** 2).sum(axis=2)
    rows, cols = linear_sum_assignment(dist)
    return {int(r): names[c] for r, c in zip(rows, cols)}


def find_archetypes(t: pd.DataFrame):
    fz = [f"{c}_Z" for c in F]
    fin = t[t["CONTENDER"]].copy()
    X = fin[fz].values
    print(f"\n{len(fin)} conference finalists from {fin['SEASON'].min()} to {fin['SEASON'].max()}")
    print("How well separated? (silhouette, higher = cleaner; under 0.25 = weak groups)")
    for k in range(2, 6):
        km = KMeans(n_clusters=k, n_init=50, random_state=config.RANDOM_STATE).fit(X)
        print(f"  k={k}: {silhouette_score(X, km.labels_):.3f}")

    km = KMeans(n_clusters=config.N_ARCHETYPES, n_init=50, random_state=config.RANDOM_STATE).fit(X)
    names = name_archetypes(km.cluster_centers_)
    fin["ARCHETYPE"] = [names[i] for i in km.labels_]
    centroids = pd.DataFrame(km.cluster_centers_, columns=F, index=[names[i] for i in range(len(names))])
    return fin, centroids, km.inertia_


def stability(t: pd.DataFrame, runs: int = 50) -> float:
    """Re-cluster on random 80% samples of the finalists. For each pair of
    teams in both samples, do the two runs agree on whether they belong
    together? 1.0 = the same groups every time."""
    fz = [f"{c}_Z" for c in F]
    fin = t[t["CONTENDER"]].reset_index(drop=True)
    X = fin[fz].values
    base = KMeans(n_clusters=config.N_ARCHETYPES, n_init=50,
                  random_state=config.RANDOM_STATE).fit_predict(X)
    rng = np.random.default_rng(config.RANDOM_STATE)
    agree = []
    for _ in range(runs):
        idx = rng.choice(len(X), size=int(0.8 * len(X)), replace=False)
        lab = KMeans(n_clusters=config.N_ARCHETYPES, n_init=10,
                     random_state=int(rng.integers(1e6))).fit_predict(X[idx])
        same_a = base[idx][:, None] == base[idx][None, :]
        same_b = lab[:, None] == lab[None, :]
        iu = np.triu_indices(len(idx), 1)
        agree.append((same_a[iu] == same_b[iu]).mean())
    return float(np.mean(agree))


# ---- 3. Test: does roster build pick out contenders? -------------------------

def fit_logit(X, y, alpha):
    """alpha = how hard the coefficients are pulled toward 0 (the ridge
    idea from phase 2). scikit-learn 1.10 renamed C to alpha = 1/C."""
    return LogisticRegression(alpha=alpha, max_iter=2000).fit(X, y)


def loso_probs(df: pd.DataFrame, cols: list) -> np.ndarray:
    """Leave one season out. Inside each training set, alpha is chosen by
    another leave-one-season-out loop, so the test season never helps
    pick anything (nested cross-validation)."""
    seasons = df["SEASON"].unique()
    y = df["CONTENDER"].values.astype(int)
    probs = np.empty(len(df))
    for s in seasons:
        test = (df["SEASON"] == s).values
        train = df[~test]
        best_alpha, best_loss = None, np.inf
        for alpha in config.LOGIT_ALPHA_GRID:
            p = np.empty(len(train))
            for s2 in train["SEASON"].unique():
                t2 = (train["SEASON"] == s2).values
                m = fit_logit(train.loc[~t2, cols], train.loc[~t2, "CONTENDER"].astype(int), alpha)
                p[t2] = m.predict_proba(train.loc[t2, cols])[:, 1]
            loss = log_loss(train["CONTENDER"].astype(int), p)
            if loss < best_loss:
                best_alpha, best_loss = alpha, loss
        m = fit_logit(train[cols], train["CONTENDER"].astype(int), best_alpha)
        probs[test] = m.predict_proba(df.loc[test, cols])[:, 1]
    return probs


def top4_hits(df: pd.DataFrame, probs: np.ndarray) -> float:
    """Average number of real conference finalists among each season's 4
    highest predicted teams (4 = perfect, about 0.5 = picking at random)."""
    d = df.assign(P=probs)
    return float(d.groupby("SEASON").apply(
        lambda g: g.nlargest(4, "P")["CONTENDER"].sum(), include_groups=False).mean())


def test_models(done: pd.DataFrame) -> dict:
    fz = [f"{c}_Z" for c in F]
    sets = {
        "net rating only": ["NET_RATING_Z"],
        "roster build only": fz,
        "net rating + roster build": ["NET_RATING_Z"] + fz,
    }
    y = done["CONTENDER"].astype(int).values
    base = np.full(len(done), y.mean())
    results = {"base rate (no model)": {"log_loss": round(log_loss(y, base), 4), "auc": 0.5,
                                        "top4_hits": round(4 * 4 / 30, 2)}}
    probs = {}
    for name, cols in sets.items():
        p = loso_probs(done, cols)
        probs[name] = p
        results[name] = {"log_loss": round(log_loss(y, p), 4),
                         "auc": round(roc_auc_score(y, p), 3),
                         "top4_hits": round(top4_hits(done, p), 2)}
    print("\nLeave-one-season-out test: who reaches the conference finals?")
    print("  (log loss: lower is better; AUC: 1 = perfect order, 0.5 = coin flip;"
          " top-4 hits: of each season's 4 most likely teams, how many got there)")
    for name, r in results.items():
        print(f"  {name:26s} log loss {r['log_loss']:.3f}   AUC {r['auc']:.3f}   "
              f"top-4 hits {r['top4_hits']:.2f} / 4")
    return results, probs


# ---- 4. This season ------------------------------------------------------------

def place_current(t: pd.DataFrame, done: pd.DataFrame, centroids: pd.DataFrame,
                  model_cols: list) -> pd.DataFrame:
    fz = [f"{c}_Z" for c in F]
    cur = t[t["SEASON"] == config.CURRENT_SEASON].copy()
    # alpha picked the same way as in the test, on every completed season.
    y = done["CONTENDER"].astype(int)
    best_alpha = min(config.LOGIT_ALPHA_GRID, key=lambda a: log_loss(
        y, _loso_fixed(done, model_cols, a)))
    m = fit_logit(done[model_cols], y, best_alpha)
    cur["P_CONF_FINALS"] = m.predict_proba(cur[model_cols])[:, 1]

    dist = ((cur[fz].values[:, None, :] - centroids.values[None, :, :]) ** 2).sum(axis=2) ** 0.5
    cur["NEAREST_ARCHETYPE"] = centroids.index[dist.argmin(axis=1)]
    cur["DISTANCE"] = dist.min(axis=1)
    # For scale: how far were real finalists from their own archetype's centre?
    return cur.sort_values("P_CONF_FINALS", ascending=False), m, best_alpha


def _loso_fixed(df, cols, alpha):
    p = np.empty(len(df))
    for s in df["SEASON"].unique():
        test = (df["SEASON"] == s).values
        m = fit_logit(df.loc[~test, cols], df.loc[~test, "CONTENDER"].astype(int), alpha)
        p[test] = m.predict_proba(df.loc[test, cols])[:, 1]
    return p


def main() -> dict:
    feats = pd.read_parquet(config.PROCESSED_DIR / "player_features.parquet")
    teams = pd.read_parquet(config.PROCESSED_DIR / "team_seasons.parquet")
    playoffs = pd.read_parquet(config.PROCESSED_DIR / "playoff_results.parquet")

    players = player_scores(feats, load_weights())
    rot = rotations(players)
    t = team_table(rot, teams, playoffs)
    t.to_parquet(config.PROCESSED_DIR / "team_rosters.parquet", index=False)

    done = t[t["HAS_RESULT"]].reset_index(drop=True)
    pd.set_option("display.width", 220)

    # How do contenders differ from everyone else? Average z within season.
    fz = [f"{c}_Z" for c in F]
    gap = done.groupby(done["ROUND"].clip(upper=4))[fz + ["NET_RATING_Z"]].mean()
    gap.index = gap.index.map({0: "Missed playoffs", 1: "Out in round 1", 2: "Out in round 2",
                               3: "Lost conf finals", 4: "Made the Finals"})
    print("\nAverage roster (z within season) by how far the team went:")
    print(gap.round(2).to_string())

    fin, centroids, _ = find_archetypes(done)
    stab = stability(done)
    print(f"\nStability on 80% resamples: {stab:.2f} (1 = same groups every time)")
    print(f"\nArchetype centres (z within season, k={config.N_ARCHETYPES}):")
    prof = centroids.copy()
    prof["finalists"] = fin["ARCHETYPE"].value_counts().reindex(prof.index)
    prof["made Finals"] = fin[fin["ROUND"] >= 4]["ARCHETYPE"].value_counts().reindex(prof.index).fillna(0).astype(int)
    prof["champions"] = fin[fin["CHAMPION"]]["ARCHETYPE"].value_counts().reindex(prof.index).fillna(0).astype(int)
    print(prof.round(2).to_string())
    for name, g in fin.groupby("ARCHETYPE"):
        ex = g.sort_values("ROUND", ascending=False).head(6)
        print(f"  {name}: " + "; ".join(f"{r.SEASON} {r.TEAM_ABBREVIATION} ({r.STAR1_NAME}, {r.STAR2_NAME})"
                                        for r in ex.itertuples()))

    results, probs = test_models(done)
    # Use roster build in the current-season model only if it beat net rating alone.
    use_build = (results["net rating + roster build"]["log_loss"]
                 < results["net rating only"]["log_loss"])
    model_cols = ["NET_RATING_Z"] + (fz if use_build else [])
    print(f"\nThis season's model: {'net rating + roster build' if use_build else 'net rating only'}"
          " (whichever predicted unseen seasons better)")

    cur, m, best_alpha = place_current(t, done, centroids, model_cols)
    fin_dist = np.sqrt(((fin[fz].values - centroids.loc[fin["ARCHETYPE"]].values) ** 2).sum(axis=1))

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_cols = ["SEASON", "TEAM_ABBREVIATION", "ROUND", "CHAMPION", "ARCHETYPE", "STAR1_NAME",
                "STAR2_NAME", "NET_RATING"] + F
    fin.sort_values(["SEASON", "ROUND"], ascending=[True, False])[out_cols].round(3).to_csv(
        config.OUTPUT_DIR / "finalist_archetypes.csv", index=False)
    cur_cols = ["TEAM_ABBREVIATION", "P_CONF_FINALS", "NEAREST_ARCHETYPE", "DISTANCE",
                "STAR1_NAME", "STAR2_NAME", "NET_RATING"] + F
    cur[cur_cols].round(3).to_csv(config.OUTPUT_DIR / f"contenders_{config.CURRENT_SEASON}.csv",
                                  index=False)
    print(f"\n{config.CURRENT_SEASON} so far (finalists sat a median "
          f"{np.median(fin_dist):.2f} from their archetype's centre):")
    print(cur[cur_cols[:7]].head(10).round(2).to_string(index=False))

    summary = {
        "finalists": len(fin), "seasons": int(done["SEASON"].nunique()),
        "k": config.N_ARCHETYPES, "stability": round(stab, 3),
        "centroids": centroids.round(3).to_dict(orient="index"),
        "counts": prof[["finalists", "made Finals", "champions"]].to_dict(orient="index"),
        "test": results, "current_model": "net rating + roster build" if use_build else "net rating only",
        "current_model_alpha": best_alpha,
        "coefficients": dict(zip(model_cols, np.round(m.coef_[0], 3).tolist())),
        "finalist_median_distance": round(float(np.median(fin_dist)), 3),
    }
    with open(config.PROCESSED_DIR / "archetypes.json", "w") as f:
        json.dump(summary, f, indent=2, default=int)
    return summary


if __name__ == "__main__":
    main()
