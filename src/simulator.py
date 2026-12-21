"""Phase 6: playoff simulator. Who wins the title, and how sure can we be?

The plan, in four parts:
  1. Team strength, in net rating points (points per 100 possessions better
     than an average team). Two measurements of the same thing:
       - the team's own regular-season net rating (what happened), and
       - its roster rating: its 8 most-used players' value scores, weighted
         by minutes and converted to net rating points (who they have).
     They are blended the way phase 2 blended a player's numbers with a
     prior: the fewer games played, the more the roster rating counts.
  2. A game model: the chance the home team wins one playoff game, from the
     strength gap and home court. A logistic curve fit on every playoff game
     since 2013-14. Phase 4's roster build (stars, depth, defense...) is
     tested as an extra input and kept only if it predicts unseen seasons
     better.
  3. A bracket simulator: play every series game by game, 10,000 times, and
     count how often each team reaches each round. For this season it first
     plays out the rest of the regular season and the play-in.
  4. A backtest: run the simulator on each past bracket (with a game model
     that never saw that season) and score its title odds against what
     really happened.

Run:  python -m src.simulator
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from src import config
from src.archetypes import player_scores
from src.model import load_weights

ROSTER_FEATURES = [f"{c}_Z" for c in config.ARCHETYPE_FEATURES]


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# ---- 1. Team strength ----------------------------------------------------------

def minutes_k(raw: pd.DataFrame, teams: pd.DataFrame) -> tuple[float, dict]:
    """How many games is last season's minutes rate worth? Learned like
    shrinkage's k: the k whose blend of this season's and last season's
    minutes per team game best predicts the player's NEXT season."""
    r = raw[["SEASON", "PLAYER_ID", "TOTAL_MIN"]].copy()
    games = teams.groupby("SEASON")["GP"].max()
    r["G"] = r["SEASON"].map(games)
    r["RATE"] = r["TOTAL_MIN"] / r["G"]
    r["YEAR"] = r["SEASON"].str[:4].astype(int)
    a = r[["PLAYER_ID", "YEAR", "RATE"]]
    m = (r.merge(a.assign(YEAR=a["YEAR"] + 1).rename(columns={"RATE": "PREV"}), on=["PLAYER_ID", "YEAR"])
          .merge(a.assign(YEAR=a["YEAR"] - 1).rename(columns={"RATE": "NEXT"}), on=["PLAYER_ID", "YEAR"]))
    m = m[m["SEASON"] < config.SEASONS[-2]]   # the next season must be complete
    errs = {k: float(np.sqrt((((m["G"] * m["RATE"] + k * m["PREV"]) / (m["G"] + k)
                               - m["NEXT"]) ** 2).mean()))
            for k in config.ROTATION_BLEND_K_GRID}
    return min(errs, key=errs.get), {k: round(e, 3) for k, e in errs.items()}


def projected_rotations(players: pd.DataFrame, raw: pd.DataFrame, teams: pd.DataFrame,
                        k_current: float, last_team_only: bool, overrides: pd.DataFrame = None,
                        k_done: float = 0.0) -> pd.DataFrame:
    """Each team's 8 players with the most PROJECTED minutes per team game.

    Phase 6 ranked players by minutes already played for the team. In a
    season still in progress that hides a star who missed the first weeks
    (Anthony Edwards: 4 of Minnesota's first 29 games), so his team looked
    like a longshot. Now, in the season in progress, each player's minutes
    per team game are blended with last season's, the same way shrinkage
    blends a player's numbers:

        rate = (team games * this season's rate + k * last season's rate) / (team games + k)

    k_current (in games) comes from minutes_k. Finished seasons use k_done,
    0 by default: blending them made the playoff game model worse (a star
    who missed the season's end usually misses the playoffs too, so the
    minutes already played are the better guide). With last_team_only, a player
    traded away counts only for the team he finished with. `overrides`
    (data/external/rotation_overrides.csv) replaces the projection for named
    players in the current season: MPG 0 = out for the season.
    """
    tm = pd.read_parquet(config.PROCESSED_DIR / "player_team_minutes.parquet")
    team_gp = teams.set_index(["SEASON", "TEAM_ID"])["GP"]
    tm["TEAM_GAMES"] = pd.MultiIndex.from_frame(tm[["SEASON", "TEAM_ID"]]).map(team_gp)
    tm["RATE_NOW"] = tm["TEAM_MIN"] / tm["TEAM_GAMES"]

    r = raw[["SEASON", "PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TOTAL_MIN"]].copy()
    season_games = teams.groupby("SEASON")["GP"].max()
    r["RATE"] = r["TOTAL_MIN"] / r["SEASON"].map(season_games)
    nxt = {s: config.season_label(int(s[:4]) + 1) for s in config.SEASONS}
    prev = r.assign(SEASON=r["SEASON"].map(nxt))[["SEASON", "PLAYER_ID", "RATE"]]
    tm = tm.merge(prev.rename(columns={"RATE": "RATE_PREV"}), on=["SEASON", "PLAYER_ID"], how="left")
    tm["RATE_PREV"] = tm["RATE_PREV"].fillna(tm["RATE_NOW"])
    k = np.where(tm["SEASON"] == config.CURRENT_SEASON, k_current, k_done)
    tm["PROJ"] = ((tm["TEAM_GAMES"] * tm["RATE_NOW"] + k * tm["RATE_PREV"])
                  / (tm["TEAM_GAMES"] + k))

    if last_team_only:
        last = r.set_index(["SEASON", "PLAYER_ID"])["TEAM_ID"]
        tm = tm[pd.MultiIndex.from_frame(tm[["SEASON", "PLAYER_ID"]]).map(last) == tm["TEAM_ID"]]

    tm = tm[["SEASON", "TEAM_ID", "TEAM_ABBREVIATION", "PLAYER_ID", "PROJ"]]
    if overrides is not None and len(overrides):
        tm = apply_overrides(tm, overrides, raw, teams)

    # Value score: this season's, else last season's (known at the time),
    # else a fringe player's (the season's 5th percentile).
    vals = players[["SEASON", "PLAYER_ID", "PLAYER_NAME", "VALUE"]]
    tm = tm.merge(vals, on=["SEASON", "PLAYER_ID"], how="left")
    pv = vals.assign(SEASON=vals["SEASON"].map(nxt))[["SEASON", "PLAYER_ID", "VALUE"]]
    tm = tm.merge(pv.rename(columns={"VALUE": "VALUE_PREV"}), on=["SEASON", "PLAYER_ID"], how="left")
    fringe = players.groupby("SEASON")["VALUE"].quantile(0.05)
    tm["VALUE"] = tm["VALUE"].fillna(tm["VALUE_PREV"]).fillna(tm["SEASON"].map(fringe))
    rot = (tm.sort_values("PROJ", ascending=False)
             .groupby(["SEASON", "TEAM_ID"]).head(config.ROTATION_SIZE))
    return rot


def apply_overrides(tm: pd.DataFrame, overrides: pd.DataFrame, raw: pd.DataFrame,
                    teams: pd.DataFrame) -> pd.DataFrame:
    """Set projected minutes per game for named current-season players.

    overrides has columns PLAYER_NAME, TEAM (abbreviation) and MPG. A player
    already on the team gets the new MPG; one who isn't (back from a long
    injury with no minutes yet, or just traded in) is added with it.
    """
    from src.benchmark import normalize_name
    cur = raw[raw["SEASON"] == config.CURRENT_SEASON]
    ids = {}
    for _, row in raw.sort_values("SEASON").iterrows():
        ids[normalize_name(row["PLAYER_NAME"])] = row["PLAYER_ID"]
    abbr = tm[tm["SEASON"] == config.CURRENT_SEASON].groupby("TEAM_ABBREVIATION")["TEAM_ID"].first()
    tm = tm.copy()
    for _, o in overrides.iterrows():
        key = normalize_name(o["PLAYER_NAME"])
        if key not in ids:
            raise ValueError(f"rotation_overrides.csv: no player called {o['PLAYER_NAME']!r} in the data.")
        if o["TEAM"] not in abbr.index:
            raise ValueError(f"rotation_overrides.csv: unknown team {o['TEAM']!r} (use e.g. MIN, BOS).")
        pid, tid = ids[key], abbr[o["TEAM"]]
        here = (tm["SEASON"] == config.CURRENT_SEASON) & (tm["PLAYER_ID"] == pid)
        tm = tm[~here]  # drop him from every team, then add him where he plays now
        tm = pd.concat([tm, pd.DataFrame([{
            "SEASON": config.CURRENT_SEASON, "TEAM_ID": tid, "TEAM_ABBREVIATION": o["TEAM"],
            "PLAYER_ID": pid, "PROJ": float(o["MPG"])}])], ignore_index=True)
        print(f"  override: {o['PLAYER_NAME']} ({o['TEAM']}) projected at {float(o['MPG']):.0f} MPG")
    return tm


def load_overrides() -> pd.DataFrame:
    path = config.ROTATION_OVERRIDES
    if not path.exists():
        return None
    o = pd.read_csv(path, comment="#")
    need = {"PLAYER_NAME", "TEAM", "MPG"}
    if not need <= set(o.columns):
        raise ValueError(f"{path.name} needs columns {sorted(need)}; it has {list(o.columns)}")
    print(f"Rotation overrides from {path.name}: {len(o)} players")
    return o


def roster_ratings(rot: pd.DataFrame) -> pd.DataFrame:
    """Projected-minutes-weighted average value score of each team's top 8,
    plus its two best players' scores (star power), z-scored within season.
    ROSTER_RAW is in value-score z's, not points yet."""
    rot = rot.copy()
    rot["SHARE"] = rot["PROJ"] / rot.groupby(["SEASON", "TEAM_ID"])["PROJ"].transform("sum")
    rot["W"] = rot["SHARE"] * rot["VALUE"]
    g = rot.groupby(["SEASON", "TEAM_ID"])
    out = g["W"].sum().rename("ROSTER_RAW").to_frame()
    top2 = rot.sort_values("VALUE", ascending=False).groupby(["SEASON", "TEAM_ID"])["VALUE"]
    out["STAR1"] = top2.apply(lambda v: v.iloc[0])
    out["STAR2"] = top2.apply(lambda v: v.iloc[1] if len(v) > 1 else v.iloc[0])
    out = out.reset_index()
    for c in ["STAR1", "STAR2"]:
        out[f"{c}_Z"] = out.groupby("SEASON")[c].transform(lambda s: (s - s.mean()) / s.std(ddof=0))
    return out[["SEASON", "TEAM_ID", "ROSTER_RAW", "STAR1_Z", "STAR2_Z"]]


def playoff_games() -> pd.DataFrame:
    """One row per playoff game, seen from the home team.

    Possessions per team ~ FGA + 0.44 * FTA - OREB + TOV (the standard
    estimate: a possession ends with a shot, a trip to the line or a
    turnover, and an offensive rebound keeps it alive). The margin per 100
    possessions puts single games on the same ruler as net rating.
    """
    frames = []
    for season in config.SEASONS:
        path = config.RAW_DIR / f"playoffs_{season}.parquet"
        if not path.exists():
            continue
        g = pd.read_parquet(path)
        g = g[g["GAME_ID"].astype(str).str.startswith("004")].copy()
        g["POSS"] = g["FGA"] + 0.44 * g["FTA"] - g["OREB"] + g["TOV"]
        home = g[g["MATCHUP"].str.contains("vs.")]
        away = g[g["MATCHUP"].str.contains("@")]
        m = home.merge(away[["GAME_ID", "TEAM_ID", "POSS"]], on="GAME_ID", suffixes=("", "_AWAY"))
        m = m.rename(columns={"TEAM_ID": "HOME_ID", "TEAM_ID_AWAY": "AWAY_ID"})
        m["SEASON"] = season
        m["ROUND"] = m["GAME_ID"].astype(str).str[7].astype(int)
        m["SERIES"] = m["GAME_ID"].astype(str).str[7:9]
        m["HOME_WIN"] = (m["WL"] == "W").astype(int)
        m["MARGIN_100"] = m["PLUS_MINUS"] / ((m["POSS"] + m["POSS_AWAY"]) / 2) * 100
        # 2019-20 was played in the Orlando bubble: no crowds, no travel.
        m["HOME"] = 0 if season == config.BUBBLE_SEASON else 1
        frames.append(m[["SEASON", "GAME_ID", "ROUND", "SERIES", "HOME_ID", "AWAY_ID",
                         "HOME", "HOME_WIN", "PLUS_MINUS", "MARGIN_100"]])
    return pd.concat(frames, ignore_index=True)


def team_strength(teams: pd.DataFrame, roster: pd.DataFrame, games: pd.DataFrame,
                  done_seasons: list) -> tuple[pd.DataFrame, dict]:
    """Blend each team's net rating with its roster rating.

    Same formula as phase 2's shrinkage, with games in place of minutes:

        strength = (GP * net rating + k * roster rating) / (GP + k)

    Here k isn't searched on a grid: it falls out of two variances we can
    measure. One game's result is very noisy (sigma_game, measured from
    playoff games). The roster rating is a decent but imperfect guess of a
    team's true level (sigma_prior). k = sigma_game^2 / sigma_prior^2 is the
    number of games after which the team's own results count as much as
    the roster guess.
    """
    t = teams.merge(roster, on=["SEASON", "TEAM_ID"], how="left")
    t["W_PCT"] = t["W"] / t["GP"]
    done = t[t["SEASON"].isin(done_seasons)]

    # Roster rating in net rating points: a straight line fit on finished seasons.
    line = LinearRegression().fit(done[["ROSTER_RAW"]], done["NET_RATING"])
    t["ROSTER_NR"] = line.predict(t[["ROSTER_RAW"]])
    done = t[t["SEASON"].isin(done_seasons)]

    # sigma_game: how far a single game lands from what the two teams'
    # season net ratings expected (home court taken out by the regression).
    g = games.merge(t[["SEASON", "TEAM_ID", "NET_RATING"]].rename(
        columns={"TEAM_ID": "HOME_ID", "NET_RATING": "NR_H"}), on=["SEASON", "HOME_ID"])
    g = g.merge(t[["SEASON", "TEAM_ID", "NET_RATING"]].rename(
        columns={"TEAM_ID": "AWAY_ID", "NET_RATING": "NR_A"}), on=["SEASON", "AWAY_ID"])
    X = np.column_stack([g["HOME"], g["NR_H"] - g["NR_A"]])
    fit = LinearRegression().fit(X, g["MARGIN_100"])
    sigma_game = float(np.std(g["MARGIN_100"] - fit.predict(X), ddof=3))

    # sigma_prior: the spread of true strength around the roster rating.
    # The gap we see (net rating - roster rating) also contains each
    # season's own game-to-game luck, sigma_game^2 / GP, so take that out.
    gap_var = float(np.var(done["NET_RATING"] - done["ROSTER_NR"], ddof=2))
    luck_var = float(np.mean(sigma_game ** 2 / done["GP"]))
    prior_var = max(gap_var - luck_var, 1.0)
    k = sigma_game ** 2 / prior_var

    t["STRENGTH"] = (t["GP"] * t["NET_RATING"] + k * t["ROSTER_NR"]) / (t["GP"] + k)
    # How unsure we still are about the true strength (standard deviation):
    t["STRENGTH_SD"] = np.sqrt(1 / (t["GP"] / sigma_game ** 2 + 1 / prior_var))
    info = {
        "roster_line": {"intercept": round(float(line.intercept_), 3),
                        "slope": round(float(line.coef_[0]), 3),
                        "r2": round(float(line.score(done[["ROSTER_RAW"]], done["NET_RATING"])), 3)},
        "sigma_game": round(sigma_game, 2),
        "home_margin_100": round(float(fit.coef_[0]), 2),
        "sigma_prior": round(prior_var ** 0.5, 2),
        "k_games": round(k, 1),
        "regular_season_noise_sd": round(luck_var ** 0.5, 2),
    }
    return t, info


# ---- 2. The game model -----------------------------------------------------------

def game_table(games: pd.DataFrame, t: pd.DataFrame, rosters: pd.DataFrame) -> pd.DataFrame:
    """Attach both teams' strengths (three versions) and roster-build gaps."""
    cols = ["NET_RATING", "ROSTER_NR", "STRENGTH"]
    side = t[["SEASON", "TEAM_ID"] + cols].merge(
        rosters[["SEASON", "TEAM_ID"] + ROSTER_FEATURES], on=["SEASON", "TEAM_ID"], how="left")
    side["STARS_Z"] = side["STAR1_Z"] + side["STAR2_Z"]
    h = side.add_suffix("_H").rename(columns={"SEASON_H": "SEASON", "TEAM_ID_H": "HOME_ID"})
    a = side.add_suffix("_A").rename(columns={"SEASON_A": "SEASON", "TEAM_ID_A": "AWAY_ID"})
    g = games.merge(h, on=["SEASON", "HOME_ID"]).merge(a, on=["SEASON", "AWAY_ID"])
    for c in cols + ROSTER_FEATURES + ["STARS_Z"]:
        g[f"D_{c}"] = g[f"{c}_H"] - g[f"{c}_A"]
    return g


def fit_game_model(X, y, alpha):
    """No intercept: the HOME column (1, or 0 in the bubble) is the home-court
    edge, and with equal teams on a neutral floor the chance is exactly 50%."""
    return LogisticRegression(alpha=alpha, fit_intercept=False, max_iter=2000).fit(X, y)


def loso_game_probs(g: pd.DataFrame, cols: list, alphas: list) -> tuple[np.ndarray, list]:
    """Leave one season out. alpha (the penalty) is chosen inside the
    training seasons by another leave-one-season-out loop, as in phase 4."""
    y = g["HOME_WIN"].values
    probs = np.empty(len(g))
    chosen = []
    for s in g["SEASON"].unique():
        test = (g["SEASON"] == s).values
        tr = g[~test]
        best, best_loss = alphas[0], np.inf
        if len(alphas) > 1:
            for alpha in alphas:
                p = np.empty(len(tr))
                for s2 in tr["SEASON"].unique():
                    t2 = (tr["SEASON"] == s2).values
                    m = fit_game_model(tr.loc[~t2, cols], tr.loc[~t2, "HOME_WIN"], alpha)
                    p[t2] = m.predict_proba(tr.loc[t2, cols])[:, 1]
                loss = log_loss(tr["HOME_WIN"], p)
                if loss < best_loss:
                    best, best_loss = alpha, loss
        m = fit_game_model(tr[cols], tr["HOME_WIN"], best)
        probs[test] = m.predict_proba(g.loc[test, cols])[:, 1]
        chosen.append(best)
    return probs, chosen


def series_prob(p_home: np.ndarray, p_away: np.ndarray) -> np.ndarray:
    """Exact chance that the team WITH home court wins a best-of-7.

    Home court means games 1, 2, 5 and 7 at home (2-2-1-1-1). A trick: the
    winner of a best-of-7 is the same as if all 7 games were always played
    (whoever wins 4 can't be caught), so: P(home wins h of its 4 home games
    and a of its 3 away games, with h + a >= 4).
    """
    from scipy.stats import binom
    total = 0
    for h in range(5):
        for a in range(4):
            if h + a >= 4:
                total = total + binom.pmf(h, 4, p_home) * binom.pmf(a, 3, p_away)
    return total


def series_table(g: pd.DataFrame, prob_home_fn) -> pd.DataFrame:
    """One row per real series: who had home court (hosted game 1), who won,
    and the model's chance for the home-court team."""
    g = g.sort_values("GAME_ID")
    first = g.groupby(["SEASON", "SERIES"]).first().reset_index()
    wins = g.assign(WINNER=np.where(g["HOME_WIN"] == 1, g["HOME_ID"], g["AWAY_ID"]))
    winner = wins.groupby(["SEASON", "SERIES"])["WINNER"].agg(lambda s: s.value_counts().idxmax())
    first = first.merge(winner.rename("WINNER").reset_index(), on=["SEASON", "SERIES"])
    first["HC_WON"] = (first["WINNER"] == first["HOME_ID"]).astype(int)
    p_h, p_a = prob_home_fn(first)
    first["P_HC"] = series_prob(p_h, p_a)
    return first


def choose_game_model(g: pd.DataFrame) -> tuple[dict, dict, np.ndarray]:
    """Compare game models on seasons they never saw. Two questions:
    which strength measure, and does roster build add anything?"""
    y = g["HOME_WIN"].values
    tiny = [0.01]  # two inputs and ~1,100 games: barely any penalty needed
    results, probs = {}, {}
    candidates = {
        "home court only": (["HOME"], tiny),
        "net rating": (["HOME", "D_NET_RATING"], tiny),
        "roster rating": (["HOME", "D_ROSTER_NR"], tiny),
        "blend (strength)": (["HOME", "D_STRENGTH"], tiny),
    }
    for name, (cols, alphas) in candidates.items():
        probs[name], _ = loso_game_probs(g, cols, alphas)
    # Which strength wins decides what the roster-build tests are added to.
    strength_names = ["net rating", "roster rating", "blend (strength)"]
    best_strength = min(strength_names, key=lambda n: log_loss(y, probs[n]))
    base_cols = candidates[best_strength][0]
    extras = {
        "+ star power": base_cols + ["D_STARS_Z"],
        "+ full roster build": base_cols + [f"D_{c}" for c in ROSTER_FEATURES],
    }
    for name, cols in extras.items():
        candidates[name] = (cols, config.LOGIT_ALPHA_GRID)
        probs[name], _ = loso_game_probs(g, cols, config.LOGIT_ALPHA_GRID)

    for name, (cols, _) in candidates.items():
        p = probs[name]
        results[name] = {"log_loss": round(log_loss(y, p), 4),
                         "brier": round(brier_score_loss(y, p), 4),
                         "accuracy": round(float(((p > 0.5) == y).mean()), 3)}
    results["coin flip"] = {"log_loss": round(np.log(2), 4), "brier": 0.25, "accuracy": 0.5}

    best_extra = min(extras, key=lambda n: log_loss(y, probs[n]))
    use_extra = log_loss(y, probs[best_extra]) < log_loss(y, probs[best_strength])
    chosen = best_extra if use_extra else best_strength
    print("\nOne playoff game, seasons left out one at a time (lower log loss = better):")
    for name, r in results.items():
        mark = "  <- chosen" if name == chosen else ""
        print(f"  {name:22s} log loss {r['log_loss']:.4f}   Brier {r['brier']:.4f}   "
              f"right {r['accuracy']:.1%}{mark}")
    return {"chosen": chosen, "cols": candidates[chosen][0], "alphas": candidates[chosen][1],
            "best_strength": best_strength, "strength_col": base_cols[1].removeprefix("D_")}, \
        results, probs


# ---- 3. The bracket simulator -------------------------------------------------------

def play_series(a, b, S, bonus, key, home_edge, beta, rng, home_on=1.0):
    """Play best-of-7 series between team indices a and b, one per simulation.

    S: strengths (sims x teams). bonus: extra logit per team (roster build,
    0 if not used). key: what decides home court (sims x teams, bigger =
    home court). Returns the winners' indices.
    """
    n = np.arange(len(a))
    a_home = key[n, a] >= key[n, b]
    hi = np.where(a_home, a, b)   # team with home court
    lo = np.where(a_home, b, a)
    edge = beta * (S[n, hi] - S[n, lo]) + bonus[hi] - bonus[lo]
    p_home = sigmoid(edge + home_edge * home_on)   # hi plays at home
    p_away = sigmoid(edge - home_edge * home_on)   # hi plays away
    wins = (rng.random((len(a), 4)) < p_home[:, None]).sum(axis=1) \
        + (rng.random((len(a), 3)) < p_away[:, None]).sum(axis=1)
    return np.where(wins >= 4, hi, lo)


def play_game(home, away, S, bonus, home_edge, beta, rng):
    """One game (the play-in). Returns (winner, loser)."""
    n = np.arange(len(home))
    p = sigmoid(home_edge + beta * (S[n, home] - S[n, away]) + bonus[home] - bonus[away])
    w = rng.random(len(home)) < p
    return np.where(w, home, away), np.where(w, away, home)


def run_bracket(r1_pairs, feeds, S, bonus, key, home_edge, beta, rng, home_on=1.0):
    """r1_pairs: list of (a, b) arrays (one per round-1 series, in bracket
    order). feeds: for rounds 2-4, which two earlier series meet, e.g.
    [(0, 1), (2, 3), ...]. Returns {round: [winner arrays]} and the reach
    counts per team: how many sims each team reached round 2, 3, 4 and won."""
    n_teams = S.shape[1]
    reached = {r: np.zeros(n_teams) for r in (2, 3, 4, 5)}  # 5 = champion
    winners = [play_series(a, b, S, bonus, key, home_edge, beta, rng, home_on) for a, b in r1_pairs]
    for w in winners:
        reached[2] += np.bincount(w, minlength=n_teams)
    for rnd, pairs in zip((3, 4, 5), feeds):
        winners = [play_series(winners[i], winners[j], S, bonus, key, home_edge, beta, rng, home_on)
                   for i, j in pairs]
        for w in winners:
            reached[rnd] += np.bincount(w, minlength=n_teams)
    return reached


def real_bracket(sg: pd.DataFrame):
    """Rebuild one past season's bracket from its games: the 8 round-1
    series, then which series fed which in rounds 2, 3 and the Finals
    (found by following the teams that really advanced)."""
    series = sg.groupby("SERIES").agg(ROUND=("ROUND", "first"), A=("HOME_ID", "first"),
                                      B=("AWAY_ID", "first")).reset_index()
    by_round = {r: series[series["ROUND"] == r].reset_index(drop=True) for r in (1, 2, 3, 4)}
    feeds = []
    for r in (2, 3, 4):
        prev = by_round[r - 1]
        pairs = []
        for row in by_round[r].itertuples():
            ia = prev.index[(prev["A"] == row.A) | (prev["B"] == row.A)][0]
            ib = prev.index[(prev["A"] == row.B) | (prev["B"] == row.B)][0]
            pairs.append((ia, ib))
        feeds.append(pairs)
    return by_round[1][["A", "B"]].values, feeds


def backtest(g: pd.DataFrame, t: pd.DataFrame, game: dict, playoffs: pd.DataFrame) -> pd.DataFrame:
    """For every finished season: fit the game model WITHOUT that season,
    then simulate its real bracket from the first round. Strengths are the
    end-of-regular-season numbers, known before the playoffs start."""
    rng = np.random.default_rng(config.SIM_SEED)
    cols, s_col = game["cols"], game["strength_col"]
    rows = []
    for season in sorted(g["SEASON"].unique()):
        tr = g[g["SEASON"] != season]
        # alpha: the one picked most often in the leave-one-out test above.
        m = fit_game_model(tr[cols], tr["HOME_WIN"], game["alpha"])
        coef = dict(zip(cols, m.coef_[0]))
        st = t[t["SEASON"] == season].reset_index(drop=True)
        idx = {tid: i for i, tid in enumerate(st["TEAM_ID"])}
        S = np.tile(st[s_col].values, (config.N_SIMS, 1))
        key = np.tile(st["W_PCT"].values + st["NET_RATING"].values * 1e-4, (config.N_SIMS, 1))
        bonus = team_bonus(st, coef)
        r1, feeds = real_bracket(g[g["SEASON"] == season])
        r1_pairs = [(np.full(config.N_SIMS, idx[a]), np.full(config.N_SIMS, idx[b])) for a, b in r1]
        home_on = 0.0 if season == config.BUBBLE_SEASON else 1.0
        reached = run_bracket(r1_pairs, feeds, S, bonus, key, coef["HOME"],
                              coef[f"D_{s_col}"], rng, home_on)
        res = playoffs[playoffs["SEASON"] == season].set_index("TEAM_ID")
        for tid in set(np.ravel(r1)):
            i = idx[tid]
            rows.append({"SEASON": season, "TEAM_ID": tid,
                         "TEAM_ABBREVIATION": res.loc[tid, "TEAM_ABBREVIATION"],
                         "STRENGTH": round(st.loc[i, s_col], 2), "W_PCT": round(st.loc[i, "W_PCT"], 3),
                         **{f"P_ROUND{r}": reached[r][i] / config.N_SIMS for r in (2, 3, 4)},
                         "P_TITLE": reached[5][i] / config.N_SIMS,
                         "ROUND": int(res.loc[tid, "ROUND"]),
                         "CHAMPION": bool(res.loc[tid, "CHAMPION"])})
    return pd.DataFrame(rows)


def team_bonus(st: pd.DataFrame, coef: dict) -> np.ndarray:
    """Roster-build part of the game model, per team, in logit units.
    All zeros when the chosen model has no roster-build input."""
    b = np.zeros(len(st))
    for c, w in coef.items():
        feat = c.removeprefix("D_")
        if c == "HOME" or feat in ("NET_RATING", "ROSTER_NR", "STRENGTH"):
            continue
        vals = st["STAR1_Z"] + st["STAR2_Z"] if feat == "STARS_Z" else st[feat]
        b += w * vals.fillna(0).values
    return b


def score_backtest(bt: pd.DataFrame) -> dict:
    """How good were the title odds? Log loss of the champion's probability
    (lower = better), compared with treating all 16 teams as equal."""
    champ = bt[bt["CHAMPION"]]
    p = champ["P_TITLE"].clip(1e-4)
    fav = bt.loc[bt.groupby("SEASON")["P_TITLE"].idxmax()]
    rank = bt.groupby("SEASON")["P_TITLE"].rank(ascending=False)
    # Every (team, round) chance against what happened: a reliability check.
    long = []
    for r in (2, 3, 4):
        long.append(pd.DataFrame({"P": bt[f"P_ROUND{r}"], "HIT": (bt["ROUND"] >= r).astype(int)}))
    long.append(pd.DataFrame({"P": bt["P_TITLE"], "HIT": bt["CHAMPION"].astype(int)}))
    long = pd.concat(long)
    return {
        "seasons": int(bt["SEASON"].nunique()),
        "title_log_loss": round(float(-np.log(p).mean()), 3),
        "title_log_loss_equal_odds": round(float(np.log(16)), 3),
        "avg_title_chance_of_champion": round(float(p.mean()), 3),
        "favourite_won": int(fav["CHAMPION"].sum()),
        "champion_rank_median": float(rank[bt["CHAMPION"]].median()),
        "all_rounds_brier": round(brier_score_loss(long["HIT"], long["P"].clip(0, 1)), 4),
        "all_rounds_brier_equal_odds": round(brier_score_loss(
            long["HIT"], np.repeat([0.5, 0.25, 0.125, 0.0625], len(bt))), 4),
    }


# ---- 4. This season ---------------------------------------------------------------

def simulate_current(t: pd.DataFrame, rosters: pd.DataFrame, game: dict, coef: dict,
                     full_sd: float, win_slope: float) -> pd.DataFrame:
    """Play out the rest of the regular season, the play-in and the playoffs.

    Each simulation draws every team's TRUE strength around its blended
    strength. Only the uncertainty beyond a full season's is drawn
    (strength_sd^2 - full_sd^2), because the game model was fit on
    full-season strengths and already allows for that much error.
    """
    rng = np.random.default_rng(config.SIM_SEED)
    n = config.N_SIMS
    st = t[t["SEASON"] == config.CURRENT_SEASON].merge(
        rosters[["SEASON", "TEAM_ID", "TEAM_ABBREVIATION"]],
        on=["SEASON", "TEAM_ID"], how="left").reset_index(drop=True)
    s_col = game["strength_col"]
    extra_sd = np.sqrt(np.clip(st["STRENGTH_SD"] ** 2 - full_sd ** 2, 0, None)).values
    S = st[s_col].values + extra_sd * rng.standard_normal((n, len(st)))

    # Rest of the regular season: each remaining game is won with a chance
    # set by true strength (win% = 0.5 + win_slope * strength, fit on past
    # seasons). Schedule strength and trades are ignored.
    left = (config.SEASON_GAMES - st["GP"]).clip(lower=0).values
    p_win = np.clip(0.5 + win_slope * S, 0.02, 0.98)
    wins = st["W"].values + rng.binomial(left, p_win)
    key = wins + rng.random((n, len(st))) * 0.01   # random tie-breaks
    bonus = team_bonus(st, coef)
    home_edge, beta = coef["HOME"], coef[f"D_{s_col}"]

    reached = {r: np.zeros(len(st)) for r in ("PLAYOFFS", "TOP6", 2, 3, 4, 5)}
    conf_r1 = []
    east = st["TEAM_ABBREVIATION"].isin(config.EAST_TEAMS).values
    if east.sum() != 15:
        raise RuntimeError(f"Expected 15 Eastern teams, found {east.sum()}: check EAST_TEAMS.")
    for conf in (east, ~east):
        ids = np.where(conf)[0]
        order = ids[np.argsort(-key[:, ids], axis=1)]        # sims x 15, best record first
        reached["TOP6"] += np.bincount(order[:, :6].ravel(), minlength=len(st))
        # Play-in: 7 hosts 8 (winner = 7th seed); 9 hosts 10 (loser out);
        # the 7-8 loser hosts the 9-10 winner for the 8th seed.
        s7, l78 = play_game(order[:, 6], order[:, 7], S, bonus, home_edge, beta, rng)
        w910, _ = play_game(order[:, 8], order[:, 9], S, bonus, home_edge, beta, rng)
        s8, _ = play_game(l78, w910, S, bonus, home_edge, beta, rng)
        seeds = np.column_stack([order[:, :6], s7, s8])     # sims x 8
        reached["PLAYOFFS"] += np.bincount(seeds.ravel(), minlength=len(st))
        # Bracket order 1-8, 4-5, 3-6, 2-7, so 1-8 meets 4-5 in round 2.
        conf_r1 += [(seeds[:, 0], seeds[:, 7]), (seeds[:, 3], seeds[:, 4]),
                    (seeds[:, 2], seeds[:, 5]), (seeds[:, 1], seeds[:, 6])]
    feeds = [[(0, 1), (2, 3), (4, 5), (6, 7)], [(0, 1), (2, 3)], [(0, 1)]]
    out = run_bracket(conf_r1, feeds, S, bonus, key, home_edge, beta, rng)
    for r in (2, 3, 4, 5):
        reached[r] = out[r]

    res = pd.DataFrame({
        "TEAM_ABBREVIATION": st["TEAM_ABBREVIATION"],
        "CONF": np.where(east, "East", "West"),
        "W": st["W"], "L": st["L"], "PROJ_W": wins.mean(axis=0).round(1),
        "NET_RATING": st["NET_RATING"], "ROSTER_NR": st["ROSTER_NR"].round(1),
        "STRENGTH": st[s_col].round(1), "STRENGTH_SD": st["STRENGTH_SD"].round(1),
        "P_TOP6": reached["TOP6"] / n, "P_PLAYOFFS": reached["PLAYOFFS"] / n,
        "P_ROUND2": reached[2] / n, "P_CONF_FINALS": reached[3] / n,
        "P_FINALS": reached[4] / n, "P_TITLE": reached[5] / n,
    })
    return res.sort_values("P_TITLE", ascending=False)


def main() -> dict:
    feats = pd.read_parquet(config.PROCESSED_DIR / "player_features.parquet")
    raw = pd.read_parquet(config.PROCESSED_DIR / "player_seasons_raw.parquet")
    teams = pd.read_parquet(config.PROCESSED_DIR / "team_seasons.parquet")
    playoffs = pd.read_parquet(config.PROCESSED_DIR / "playoff_results.parquet")
    rosters = pd.read_parquet(config.PROCESSED_DIR / "team_rosters.parquet")
    pd.set_option("display.width", 220)

    games = playoff_games()
    done_seasons = sorted(games["SEASON"].unique())
    print(f"{len(games):,} playoff games from {done_seasons[0]} to {done_seasons[-1]}; "
          f"home team won {games.loc[games['HOME'] == 1, 'HOME_WIN'].mean():.1%} "
          f"(bubble season left out of that number)")

    # 1. Strength, from projected rotations. Pick the minutes blend (k) and
    #    whether traded-away players count, by the playoff game model's
    #    leave-one-season-out log loss.
    players = player_scores(feats, load_weights())
    overrides = load_overrides()

    k_now, k_errs = minutes_k(raw, teams)
    print(f"\nRotation minutes in {config.CURRENT_SEASON}: last season's minutes per team game "
          f"count as {k_now} games (error predicting next season's minutes by k: "
          + ", ".join(f"{k}: {e}" for k, e in k_errs.items()) + ")")

    def build(k_done, last_team_only, quiet=True):
        rot = projected_rotations(players, raw, teams, k_now, last_team_only,
                                  None if quiet else overrides, k_done=k_done)
        roster = roster_ratings(rot)
        t, info = team_strength(teams, roster[["SEASON", "TEAM_ID", "ROSTER_RAW"]], games, done_seasons)
        # Star power from the same rotation; the rest of the roster build
        # (depth, threes, defense...) from phase 4.
        r = rosters.drop(columns=["STAR1_Z", "STAR2_Z"]).merge(
            roster[["SEASON", "TEAM_ID", "STAR1_Z", "STAR2_Z"]], on=["SEASON", "TEAM_ID"], how="left")
        t = t.merge(r[["SEASON", "TEAM_ID"] + ROSTER_FEATURES], on=["SEASON", "TEAM_ID"], how="left")
        return t, info, r, rot

    # Finished seasons: does blending (k_done > 0) or dropping traded-away
    # players help the playoff game model on seasons it never saw?
    print("Finished seasons' rotations, by playoff game log loss (leave one season out):")
    tried = {}
    for last_team_only in (False, True):
        for k in config.ROTATION_BLEND_K_GRID:
            t, _, r, _ = build(k, last_team_only)
            g = game_table(games, t, r)
            p, _ = loso_game_probs(g, ["HOME", "D_STRENGTH", "D_STARS_Z"], [10])
            tried[(k, last_team_only)] = log_loss(g["HOME_WIN"], p)
            print(f"  blend k={k:>3}  traded-away players dropped={str(last_team_only):5s}  "
                  f"log loss {tried[(k, last_team_only)]:.4f}")
    k_done, last_best = min(tried, key=tried.get)
    print(f"  -> finished seasons: k = {k_done}; traded-away players dropped = {last_best}")
    t, info, rosters, rot = build(k_done, last_best, quiet=False)
    info |= {"rotation_k_current": k_now, "rotation_k_finished": k_done,
             "rotation_last_team_only": last_best,
             "rotation_tests": {f"k={k}, last_team_only={lt}": round(v, 4) for (k, lt), v in tried.items()}}
    cur_rot = rot[rot["SEASON"] == config.CURRENT_SEASON]
    cur_rot[["TEAM_ABBREVIATION", "PLAYER_NAME", "PROJ", "VALUE"]].round(2).to_csv(
        config.OUTPUT_DIR / f"rotations_{config.CURRENT_SEASON}.csv", index=False)

    print(f"\nRoster rating -> net rating: NR = {info['roster_line']['intercept']} + "
          f"{info['roster_line']['slope']} x roster score (R^2 {info['roster_line']['r2']})")
    print(f"One game's noise: {info['sigma_game']} points per 100 possessions; true strength "
          f"varies {info['sigma_prior']} around the roster rating")
    print(f"=> k = {info['k_games']} games: after {info['k_games']:.0f} games a team's own "
          f"results count as much as its roster")

    # 2. Game model
    g = game_table(games, t, rosters)
    game, results, probs = choose_game_model(g)
    _, chosen_alphas = loso_game_probs(g, game["cols"], game["alphas"])
    game["alpha"] = max(set(chosen_alphas), key=chosen_alphas.count)
    final = fit_game_model(g[game["cols"]], g["HOME_WIN"], game["alpha"])
    coef = dict(zip(game["cols"], final.coef_[0]))
    beta = coef[f"D_{game['strength_col']}"]
    print(f"\nFinal game model ({game['chosen']}): " + ", ".join(f"{c} {w:.3f}" for c, w in coef.items()))
    examples = {f"{gap:+d} points, at home": round(float(sigmoid(coef["HOME"] + beta * gap)), 3)
                for gap in (0, 3, 6, 10)}
    examples |= {f"{gap:+d} points, away": round(float(sigmoid(-coef["HOME"] + beta * gap)), 3)
                 for gap in (3, 6, 10)}
    print("Chance to win one game: " + "; ".join(f"{k} {v:.0%}" for k, v in examples.items()))

    # Series check: the exact best-of-7 chance from the game model, per real series.
    def prob_fn(first):
        p = probs[game["chosen"]]
        lookup = dict(zip(g["GAME_ID"], p))
        p1 = np.array([lookup[gid] for gid in first["GAME_ID"]])   # game 1, home-court team at home
        # Same matchup away: flip the home-court term's sign.
        logit = np.log(p1 / (1 - p1))
        home = coef["HOME"] * first["HOME"].values
        return p1, sigmoid(logit - 2 * home)
    ser = series_table(g, prob_fn)
    series_res = {
        "series": len(ser),
        "home_court_team_won": round(float(ser["HC_WON"].mean()), 3),
        "log_loss": round(log_loss(ser["HC_WON"], ser["P_HC"]), 4),
        "log_loss_home_rate": round(log_loss(ser["HC_WON"], np.full(len(ser), ser["HC_WON"].mean())), 4),
        "favourite_won": round(float(((ser["P_HC"] > 0.5) == ser["HC_WON"]).mean()), 3),
    }
    print(f"\n{len(ser)} real series: the model's favourite won {series_res['favourite_won']:.0%}; "
          f"log loss {series_res['log_loss']:.3f} vs {series_res['log_loss_home_rate']:.3f} for "
          f"'home court wins {series_res['home_court_team_won']:.0%} of the time'")

    # 3-4. Backtest every past bracket, then this season.
    bt = backtest(g, t, game, playoffs)
    bt_score = score_backtest(bt)
    print(f"\nBacktest, {bt_score['seasons']} past brackets (game model never saw the season):")
    print(f"  average title chance given to the real champion: {bt_score['avg_title_chance_of_champion']:.0%}"
          f" (equal odds: 6%)")
    print(f"  pre-playoff favourite won it: {bt_score['favourite_won']} of {bt_score['seasons']}")
    print(f"  title log loss {bt_score['title_log_loss']} vs {bt_score['title_log_loss_equal_odds']} "
          f"for equal odds; every-round Brier {bt_score['all_rounds_brier']} vs "
          f"{bt_score['all_rounds_brier_equal_odds']}")
    champs = bt[bt["CHAMPION"]].merge(
        bt.loc[bt.groupby("SEASON")["P_TITLE"].idxmax(), ["SEASON", "TEAM_ABBREVIATION", "P_TITLE"]],
        on="SEASON", suffixes=("", "_FAV"))
    print(champs[["SEASON", "TEAM_ABBREVIATION", "P_TITLE", "TEAM_ABBREVIATION_FAV", "P_TITLE_FAV"]]
          .rename(columns={"TEAM_ABBREVIATION": "champion", "P_TITLE": "its chance",
                           "TEAM_ABBREVIATION_FAV": "favourite", "P_TITLE_FAV": "fav chance"})
          .round(2).to_string(index=False))

    full_sd = float(t.loc[t["SEASON"].isin(done_seasons), "STRENGTH_SD"].median())
    done_t = t[t["SEASON"].isin(done_seasons)]
    win_slope = float(np.polyfit(done_t["NET_RATING"], done_t["W_PCT"] - 0.5, 1)[0])
    cur = simulate_current(t, rosters, game, coef, full_sd, win_slope)

    # Cross-check with phase 4's conference-finals chances.
    p4_path = config.OUTPUT_DIR / f"contenders_{config.CURRENT_SEASON}.csv"
    agree = None
    if p4_path.exists():
        p4 = pd.read_csv(p4_path)[["TEAM_ABBREVIATION", "P_CONF_FINALS"]]
        both = cur.merge(p4, on="TEAM_ABBREVIATION", suffixes=("", "_P4"))
        agree = round(float(both["P_CONF_FINALS"].corr(both["P_CONF_FINALS_P4"], method="spearman")), 3)
        cur = cur.merge(p4.rename(columns={"P_CONF_FINALS": "P_CONF_FINALS_PHASE4"}),
                        on="TEAM_ABBREVIATION", how="left")

    gp = int(t.loc[t["SEASON"] == config.CURRENT_SEASON, "GP"].median())
    print(f"\n{config.CURRENT_SEASON} after about {gp} games, {config.N_SIMS:,} simulated seasons:")
    show = ["TEAM_ABBREVIATION", "CONF", "W", "L", "PROJ_W", "NET_RATING", "ROSTER_NR", "STRENGTH",
            "P_PLAYOFFS", "P_CONF_FINALS", "P_FINALS", "P_TITLE"]
    print(cur[show].head(12).round(3).to_string(index=False))
    if agree is not None:
        print(f"Rank agreement with phase 4's conference-finals chances (Spearman): {agree}")

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cur.round(4).to_csv(config.OUTPUT_DIR / f"title_odds_{config.CURRENT_SEASON}.csv", index=False)
    bt.round(4).to_csv(config.OUTPUT_DIR / "playoff_backtest.csv", index=False)

    summary = {
        "games": len(games), "seasons": len(done_seasons), "sims": config.N_SIMS,
        "strength": info, "full_season_sd": round(full_sd, 2), "win_slope": round(win_slope, 4),
        "game_tests": results, "game_model": game["chosen"], "game_alpha": game["alpha"],
        "coefficients": {c: round(float(w), 4) for c, w in coef.items()},
        "win_chance_examples": examples, "series": series_res, "backtest": bt_score,
        "current_games_played": gp, "agreement_with_phase4": agree,
    }
    with open(config.PROCESSED_DIR / "simulator.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)
    return summary


if __name__ == "__main__":
    main()
