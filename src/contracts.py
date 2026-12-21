"""Phase 3: contract value. Who gives their team the most for the money?

Steps:
  1. Load each season's salaries and match them to nba_api player ids.
  2. Tag each contract: Rookie scale, Minimum, Two-way or Veteran.
  3. Turn the value score into VALUE_ADDED: value above a minimum-salary
     player, times the share of the season the player was on the court.
  4. Learn the market: what teams pay (as % of the cap) in negotiated
     contracts for each level of VALUE_ADDED, from every completed season.
  5. Fair pay = the market curve, re-anchored so replacement level costs
     the minimum salary. Surplus = fair pay minus actual pay. Positive = a
     bargain for the team.

Run:  python -m src.contracts
"""
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from src import config


# ---- 1. Salaries and player ids --------------------------------------------

def normalize_name(name: str) -> str:
    """'Nikola Jokić' -> 'nikola jokic', 'J.R. Smith' -> 'jr smith',
    'Jaren Jackson Jr.' -> 'jaren jackson'."""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[.'`]", "", s)       # J.R. -> jr, O'Neale -> oneale
    s = re.sub(r"[,-]", " ", s)       # Kidd-Gilchrist -> kidd gilchrist
    s = re.sub(r"\s+(jr|sr|ii|iii|iv|v)$", "", s.strip())  # suffix at the end only
    s = " ".join(s.split())
    return config.NAME_ALIASES.get(s, s)


def season_from_end_year(end_year: int) -> str:
    return config.season_label(end_year - 1)


def load_salaries() -> pd.DataFrame:
    """One row per player-season: SEASON, SPOTRAC_ID, NBA_ID (if known),
    SAL_NAME, SAL_TEAM, CAP_HIT, SPOTRAC_TYPE."""
    hist = pd.read_csv(config.SALARY_DIR / "nba_payroll_history.csv")
    # "active" = on the roster; "exempt" = a few 2019-20 rows (same contracts);
    # "unknown" = 2 unlabeled rows that are real contracts (Joakim Noah 2016-17).
    # Dead money and cap holds are pay for players NOT playing, so they're left out.
    hist = hist[hist["section"].isin(["active", "exempt", "unknown"])]
    past = pd.DataFrame({
        "SEASON": hist["season_end"].map(season_from_end_year),
        "SPOTRAC_ID": hist["spotrac_id"],
        "SAL_NAME": hist["player"],
        "SAL_TEAM": hist["team"],
        "CAP_HIT": hist["cap_hit"],
        "SPOTRAC_TYPE": hist["type"],
    })
    past = past[past["SEASON"] != config.CURRENT_SEASON]

    cur = pd.read_csv(config.SALARY_DIR / "nba_salaries.csv")
    if config.CURRENT_SEASON not in cur.columns:
        raise RuntimeError(f"nba_salaries.csv has no {config.CURRENT_SEASON} column - "
                           "the source may have rolled over to a new season.")
    cur = cur[cur[config.CURRENT_SEASON] > 0]
    now = pd.DataFrame({
        "SEASON": config.CURRENT_SEASON,
        "SPOTRAC_ID": cur["spotrac_id"],
        "NBA_ID": cur["nba_id"],
        "SAL_NAME": cur["Player"],
        "SAL_TEAM": cur["Team"],
        "CAP_HIT": cur[config.CURRENT_SEASON],
        "SPOTRAC_TYPE": np.nan,
    })
    sal = pd.concat([past, now], ignore_index=True)
    sal = sal[sal["SEASON"].isin(config.SEASONS) & sal["CAP_HIT"].notna()]

    # A few players are listed twice in a season (a source glitch, or a
    # waived-and-re-signed player). Keep the bigger cap hit.
    sal = (sal.sort_values("CAP_HIT", ascending=False)
              .drop_duplicates(["SEASON", "SPOTRAC_ID"])
              .reset_index(drop=True))
    return sal


def match_ids(sal: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """Give every salary row an nba_api PLAYER_ID, in four passes:
      a. the source's own Spotrac -> nba_id crosswalk
      b. exact normalized name, unique within the season
      c. same season, same team, same last name and first initial
         (catches 'Cameron Thomas' vs 'Cam Thomas')
      d. a Spotrac id matched in any season is reused in every season
    """
    sal = sal.copy()
    known = pd.concat([
        pd.read_csv(config.SALARY_DIR / "sal_crosswalk.csv")[["spotrac_id", "nba_id"]],
        pd.read_csv(config.SALARY_DIR / "nba_salaries.csv")[["spotrac_id", "nba_id"]],
    ]).dropna().drop_duplicates("spotrac_id")
    crosswalk = dict(zip(known["spotrac_id"], known["nba_id"]))
    if "NBA_ID" not in sal:
        sal["NBA_ID"] = np.nan
    sal["NBA_ID"] = sal["NBA_ID"].fillna(sal["SPOTRAC_ID"].map(crosswalk))
    sal["HOW"] = np.where(sal["NBA_ID"].notna(), "crosswalk", "")

    p = players[["SEASON", "PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION"]].copy()
    p["KEY"] = p["PLAYER_NAME"].map(normalize_name)
    sal["KEY"] = sal["SAL_NAME"].map(normalize_name)

    # b. exact name within season (skip names two players share that season).
    # Where the crosswalk disagrees with an exact name match, trust the name:
    # the crosswalk is someone else's work and has a few errors (it gives
    # KJ Martin his father's id).
    unique = p.drop_duplicates(["SEASON", "KEY"], keep=False)
    by_name = dict(zip(zip(unique["SEASON"], unique["KEY"]), unique["PLAYER_ID"]))
    named = pd.Series([by_name.get(k, np.nan) for k in zip(sal["SEASON"], sal["KEY"])],
                      index=sal.index, dtype=float)
    wrong = sal["NBA_ID"].notna() & named.notna() & (sal["NBA_ID"] != named)
    if wrong.any():
        print(f"Crosswalk ids overruled by an exact name match: {int(wrong.sum())} rows "
              f"({', '.join(sal.loc[wrong, 'SAL_NAME'].unique()[:5])})")
    sal.loc[wrong, "NBA_ID"] = named[wrong]
    sal.loc[wrong, "HOW"] = "name (crosswalk fixed)"
    todo = sal["NBA_ID"].isna()
    sal.loc[todo, "NBA_ID"] = named[todo]
    sal.loc[todo & sal["NBA_ID"].notna(), "HOW"] = "name"

    # c. last name + first initial + team, unique on both sides
    def short(key: pd.Series) -> pd.Series:
        return key.str[0] + " " + key.str.split().str[-1]
    taken = set(zip(sal["SEASON"], sal["NBA_ID"].dropna()))
    free = p[[(s, i) not in taken for s, i in zip(p["SEASON"], p["PLAYER_ID"])]].copy()
    free["SHORT"] = short(free["KEY"])
    free = free.drop_duplicates(["SEASON", "TEAM_ABBREVIATION", "SHORT"], keep=False)
    by_short = dict(zip(zip(free["SEASON"], free["TEAM_ABBREVIATION"], free["SHORT"]),
                        free["PLAYER_ID"]))
    todo = sal["NBA_ID"].isna()
    left = sal[todo].assign(SHORT=short(sal.loc[todo, "KEY"]))
    left = left.drop_duplicates(["SEASON", "SAL_TEAM", "SHORT"], keep=False)
    found = {i: by_short.get((r.SEASON, r.SAL_TEAM, r.SHORT)) for i, r in left.iterrows()}
    found = {i: v for i, v in found.items() if v is not None}
    sal.loc[list(found), "NBA_ID"] = [float(v) for v in found.values()]
    sal.loc[list(found), "HOW"] = "team+surname"

    # d. reuse any match for the same Spotrac id in other seasons
    learned = sal.dropna(subset=["NBA_ID"]).drop_duplicates("SPOTRAC_ID")
    learned = dict(zip(learned["SPOTRAC_ID"], learned["NBA_ID"]))
    todo = sal["NBA_ID"].isna()
    sal.loc[todo, "NBA_ID"] = sal.loc[todo, "SPOTRAC_ID"].map(learned)
    sal.loc[todo & sal["NBA_ID"].notna(), "HOW"] = "other season"

    sal = sal.dropna(subset=["NBA_ID"])
    sal["PLAYER_ID"] = sal["NBA_ID"].astype(int)
    # Two salary rows can't claim the same player in one season
    sal = sal.sort_values("CAP_HIT", ascending=False).drop_duplicates(["SEASON", "PLAYER_ID"])
    return sal.drop(columns=["NBA_ID", "KEY"])


def print_unmatched_reasons(missing: pd.DataFrame) -> None:
    """Why graded players have no salary. Audited Dec 21, 2026: none were
    name mismatches (no unmatched player had a close name among the unused
    salary rows of his season). They are gaps in the source: Charlotte's
    2013-14 payroll (a copy of New Orleans'), players who appear only as
    another team's dead money (waived, then signed elsewhere, usually for
    the minimum), and two-way or 10-day deals the source never lists."""
    hist = pd.read_csv(config.SALARY_DIR / "nba_payroll_history.csv")
    hist = hist.assign(SEASON=hist["season_end"].map(season_from_end_year),
                       KEY=hist["player"].map(normalize_name))
    dead = set(zip(hist.loc[hist["section"] == "dead_money", "SEASON"],
                   hist.loc[hist["section"] == "dead_money", "KEY"]))
    keys = list(zip(missing["SEASON"], missing["PLAYER_NAME"].map(normalize_name)))
    cha = (missing["SEASON"] == config.SEASONS[0]) & (missing["TEAM_ABBREVIATION"] == "CHA")
    only_dead = pd.Series([k in dead for k in keys], index=missing.index) & ~cha
    print(f"Unmatched: {len(missing)} player-seasons. {int(cha.sum())} are the 2013-14 Charlotte "
          f"payroll gap, {int(only_dead.sum())} appear only as another team's dead money, "
          f"{int((~cha & ~only_dead).sum())} are not in the source at all (two-way / 10-day deals).")


# ---- 2. Contract types --------------------------------------------------------

def rookie_scale_seasons(draft: pd.DataFrame) -> set:
    """(PLAYER_ID, SEASON) pairs inside a first-round pick's first 4 seasons."""
    first = draft[draft["ROUND_NUMBER"] == 1]
    pairs = set()
    for pid, year in zip(first["PERSON_ID"], first["SEASON"].astype(int)):
        for k in range(config.ROOKIE_SCALE_SEASONS):
            pairs.add((int(pid), config.season_label(year + k)))
    return pairs


def tag_contracts(df: pd.DataFrame, draft: pd.DataFrame) -> pd.Series:
    """Rookie scale > Two-way > Minimum > Veteran, in that order."""
    rookie = rookie_scale_seasons(draft)
    is_rookie = pd.Series([(p, s) in rookie for p, s in zip(df["PLAYER_ID"], df["SEASON"])],
                          index=df.index)
    min_2yr = df["SEASON"].map(config.MIN_SALARY_2YR)
    tag = pd.Series("Veteran", index=df.index)
    tag[df["CAP_HIT"] <= min_2yr + 1] = "Minimum"   # +1: rounding in the source
    tag[df["SPOTRAC_TYPE"] == "2W"] = "Two-way"
    tag[is_rookie] = "Rookie scale"
    return tag


def check_tags(df: pd.DataFrame) -> None:
    """Our draft-based rule vs Spotrac's own labels, where Spotrac has them."""
    has = df[df["SPOTRAC_TYPE"].notna()]
    rk = has["SPOTRAC_TYPE"] == "RK-1ST"
    ours = has["CONTRACT"] == "Rookie scale"
    print(f"Rookie-scale check vs Spotrac labels ({len(has)} player-seasons): "
          f"both say rookie {int((rk & ours).sum())}, only Spotrac {int((rk & ~ours).sum())}, "
          f"only us {int((~rk & ours).sum())}")


# ---- 3. Value added -------------------------------------------------------------

def add_value_added(df: pd.DataFrame) -> pd.DataFrame:
    """VALUE is a quality score per minute played (a z-score). A contract pays
    for quality AND playing time, so:

        VALUE_ADDED = (VALUE - replacement level) x share of the season played

    Replacement level = the median VALUE of minimum-salary players that season:
    what any team can sign at any time for the least money. Share of the season
    = minutes / (games so far x 48), so 1.0 means every minute of every game.
    """
    out = []
    for season, s in df.groupby("SEASON"):
        s = s.copy()
        games = min(s["GP"].max(), config.FULL_SEASON_GAMES)
        s["MIN_SHARE"] = s["TOTAL_MIN"] / (games * 48)
        repl = s.loc[s["CONTRACT"] == "Minimum", "VALUE"].median()
        s["REPLACEMENT"] = repl
        s["VALUE_ADDED"] = (s["VALUE"] - repl) * s["MIN_SHARE"]
        out.append(s)
    return pd.concat(out)


# ---- 4. Market rate and fair pay -------------------------------------------------

def fit_market(df: pd.DataFrame) -> IsotonicRegression:
    """Market curve: CAP_PCT teams pay in negotiated contracts for a VALUE_ADDED.

    Isotonic regression fits the best curve that only ever goes up (more value
    never costs less), without assuming a shape such as a straight line.
    Fit on completed seasons only; the current season is still moving.
    """
    train = df[df["CONTRACT"].isin(config.MARKET_TYPES) & (df["SEASON"] != config.CURRENT_SEASON)]
    model = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=config.MAX_CAP_PCT)
    model.fit(train["VALUE_ADDED"], train["CAP_PCT"])
    return model


def fair_pay(df: pd.DataFrame, market: IsotonicRegression) -> pd.Series:
    """Fair pay, % of cap, for each player's VALUE_ADDED.

    Why not just read the market curve? At the bottom it sits near 6% of the
    cap, because many veterans are paid for what they did in past seasons.
    A replacement-level player can always be signed for the minimum, so the
    bottom of the curve is moved down to the minimum while the top stays where
    the market puts the best players. Every point in between is stretched in
    proportion, keeping the curve's shape:

        fair = min + (market - market at 0) x (top - min) / (top - market at 0)
    """
    min_pct = 100 * df["SEASON"].map(config.MIN_SALARY_2YR) / df["SEASON"].map(config.SALARY_CAP)
    at_zero = market.predict([0.0])[0]
    top = market.y_thresholds_.max()  # the curve's highest level
    above = df["VALUE_ADDED"].clip(lower=0)  # below replacement is worth the minimum
    stretch = (top - min_pct) / (top - at_zero)
    return np.minimum(min_pct + (market.predict(above) - at_zero) * stretch, config.MAX_CAP_PCT)


def check_market(df: pd.DataFrame) -> pd.DataFrame:
    """How much of pay does production explain? Refit the curve leaving one
    season out each time and score the held-out season (R^2 = share of pay
    differences the curve explains). Compare with a curve that uses the raw
    VALUE score, which ignores playing time."""
    market = df[df["CONTRACT"].isin(config.MARKET_TYPES) & (df["SEASON"] != config.CURRENT_SEASON)]
    rows = []
    for x in ["VALUE_ADDED", "VALUE"]:
        errs, tots = 0.0, 0.0
        for season in market["SEASON"].unique():
            tr, te = market[market["SEASON"] != season], market[market["SEASON"] == season]
            m = IsotonicRegression(out_of_bounds="clip").fit(tr[x], tr["CAP_PCT"])
            errs += ((te["CAP_PCT"] - m.predict(te[x])) ** 2).sum()
            tots += ((te["CAP_PCT"] - tr["CAP_PCT"].mean()) ** 2).sum()
        rows.append({"predictor": x, "held-out R2": round(1 - errs / tots, 3)})
    return pd.DataFrame(rows)


# ---- 5. Put it together ----------------------------------------------------------

OUT_COLS = ["SEASON", "PLAYER_NAME", "TEAM_ABBREVIATION", "AGE", "ROLE", "GP", "TOTAL_MIN",
            "VALUE", "RANK", "CONTRACT", "CAP_PCT", "VALUE_ADDED", "FAIR_PCT",
            "SURPLUS_PCT", "SURPLUS_M_NOW"]


def main() -> pd.DataFrame:
    values = pd.read_parquet(config.PROCESSED_DIR / "player_values.parquet")
    raw = pd.read_parquet(config.PROCESSED_DIR / "player_seasons_raw.parquet")
    draft = pd.read_parquet(config.RAW_DIR / "draft_history.parquet")
    if config.ESTIMATED_CAP_SEASONS:
        print(f"Reminder: no salary cap figures for {', '.join(config.ESTIMATED_CAP_SEASONS)} in "
              "src/config.py yet; using estimates (last cap + 10% a year). Add the real ones.")

    sal = load_salaries()
    sal = match_ids(sal, raw)
    print("Salary rows matched to a player id, by method:")
    print(sal["HOW"].value_counts().to_string())

    df = values.merge(sal[["SEASON", "PLAYER_ID", "CAP_HIT", "SPOTRAC_TYPE"]],
                      on=["SEASON", "PLAYER_ID"], how="left")
    cover = df.groupby("SEASON")["CAP_HIT"].apply(lambda s: s.notna().mean())
    print("\nShare of graded players with a salary:")
    print(cover.round(3).to_string())
    missing = df[df["CAP_HIT"].isna()].nlargest(10, "TOTAL_MIN")
    print("\nMost minutes without a salary match (check these):")
    print(missing[["SEASON", "PLAYER_NAME", "TEAM_ABBREVIATION", "TOTAL_MIN"]].to_string(index=False))
    print_unmatched_reasons(df[df["CAP_HIT"].isna()])
    df = df.dropna(subset=["CAP_HIT"]).copy()

    df["CAP_PCT"] = 100 * df["CAP_HIT"] / df["SEASON"].map(config.SALARY_CAP)
    df["CONTRACT"] = tag_contracts(df, draft)
    check_tags(df)
    df = add_value_added(df)

    print("\nMarket curve, tested one held-out season at a time:")
    print(check_market(df).to_string(index=False))
    market = fit_market(df)
    print(f"Market pay at replacement level: {market.predict([0.0])[0]:.1f}% of cap "
          "(fair pay starts at the minimum instead)")
    df["FAIR_PCT"] = fair_pay(df, market)
    df["SURPLUS_PCT"] = df["FAIR_PCT"] - df["CAP_PCT"]
    # In today's money, so seasons compare: % of cap x this season's cap
    df["SURPLUS_M_NOW"] = df["SURPLUS_PCT"] / 100 * config.SALARY_CAP[config.CURRENT_SEASON] / 1e6

    # The saved table is committed to the public repo, so it keeps only our
    # own numbers (% of cap, our tags), not the source's dollar figures or labels.
    df.drop(columns=["CAP_HIT", "SPOTRAC_TYPE"]).to_parquet(
        config.PROCESSED_DIR / "player_contracts.parquet", index=False)
    board = df.sort_values(["SEASON", "SURPLUS_PCT"], ascending=[True, False])[OUT_COLS]
    board.round(3).to_csv(config.OUTPUT_DIR / "contract_value.csv", index=False)
    summarize(df)
    team_surplus(df)
    unplayed(values, sal)
    return df


def summarize(df: pd.DataFrame) -> None:
    pd.set_option("display.width", 200)
    print("\nReplacement level (median value of minimum-salary players) by season:")
    print(df.groupby("SEASON")["REPLACEMENT"].first().round(2).to_string())

    done = df[df["SEASON"] != config.CURRENT_SEASON]
    print("\nAverage surplus by contract type, completed seasons (% of cap):")
    print(done.groupby("CONTRACT").agg(players=("PLAYER_ID", "size"),
                                       cap_pct=("CAP_PCT", "mean"),
                                       surplus_pct=("SURPLUS_PCT", "mean"),
                                       above_repl=("VALUE_ADDED", lambda s: (s > 0).mean()),
                                       share_bargain=("SURPLUS_PCT", lambda s: (s > 0).mean()))
          .round(2).to_string())

    cols = ["PLAYER_NAME", "TEAM_ABBREVIATION", "CONTRACT", "TOTAL_MIN", "VALUE",
            "VALUE_ADDED", "CAP_PCT", "FAIR_PCT", "SURPLUS_PCT", "SURPLUS_M_NOW"]
    for season in config.CONTRACT_CHART_SEASONS:
        s = df[df["SEASON"] == season]
        print(f"\n== {season}: best contracts ==")
        print(s.nlargest(10, "SURPLUS_PCT")[cols].round(2).to_string(index=False))
        print(f"\n== {season}: best veteran contracts ==")
        print(s[s["CONTRACT"] == "Veteran"].nlargest(10, "SURPLUS_PCT")[cols].round(2).to_string(index=False))
        print(f"\n== {season}: worst contracts (among players who played enough to grade) ==")
        print(s.nsmallest(10, "SURPLUS_PCT")[cols].round(2).to_string(index=False))


def team_surplus(df: pd.DataFrame) -> None:
    """Which front offices get the most for their money this season?"""
    cur = df[df["SEASON"] == config.CURRENT_SEASON]
    t = (cur.groupby("TEAM_ABBREVIATION")
            .agg(players=("PLAYER_ID", "size"), surplus_pct=("SURPLUS_PCT", "sum"))
            .sort_values("surplus_pct", ascending=False).round(1))
    print(f"\n== {config.CURRENT_SEASON}: total surplus by team (graded players, % of cap) ==")
    print(pd.concat([t.head(5), t.tail(5)]).to_string())


def unplayed(values: pd.DataFrame, sal: pd.DataFrame) -> None:
    """Contracts the value table can't see: big salaries for players below the
    minutes floor (injured, or out of the rotation)."""
    graded = set(zip(values["SEASON"], values["PLAYER_ID"]))
    s = sal[[(a, b) not in graded for a, b in zip(sal["SEASON"], sal["PLAYER_ID"])]].copy()
    s["CAP_PCT"] = 100 * s["CAP_HIT"] / s["SEASON"].map(config.SALARY_CAP)
    for season in config.CONTRACT_CHART_SEASONS:
        top = s[s["SEASON"] == season].nlargest(8, "CAP_PCT")
        print(f"\n== {season}: biggest salaries below the minutes floor (not graded) ==")
        print(top[["SAL_NAME", "SAL_TEAM", "CAP_PCT"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
