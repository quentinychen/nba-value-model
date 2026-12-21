"""Download stats from stats.nba.com and cache them as Parquet.

Phase 1 pulled three player tables per season. Phase 2 adds:
  - scoring:  shot mix (3PA share, paint points share, unassisted makes)
  - ptdefend: opponent FG% when this player is the closest defender
  - hustle:   contested shots and deflections (from 2015-16)
  - team:     each team's net rating, the target for learning weights
  - onoff:    team defensive rating with each player on vs off the court
              (one call per team per season, so ~420 calls the first time)

Phase 3 adds:
  - draft:    every draft pick ever (one call), to tag rookie-scale contracts
  - salaries: three CSV files from GitHub (not stats.nba.com), see config.py

Phase 4 adds:
  - playoffs: every playoff game's team box score, one call per completed
              season, to see which round each team reached

Run:  python -m src.ingest
"""
import time
import urllib.request

import pandas as pd
from nba_api.stats.endpoints import (drafthistory, leaguedashplayerstats, leaguegamelog,
                                     leaguedashptdefend, leaguedashteamstats,
                                     leaguehustlestatsplayer, teamplayeronoffsummary)
from nba_api.stats.static import teams as static_teams

from src import config


# ---- Calling the API politely -------------------------------------------

def call_with_retry(make_call, what: str) -> pd.DataFrame:
    """Run one API call, retried with a growing wait if it fails."""
    for attempt in range(1, config.MAX_RETRIES + 1):
        try:
            return make_call()
        except Exception as err:  # network errors, timeouts, bad JSON
            wait = 5 * 2 ** (attempt - 1)
            print(f"  {what}: attempt {attempt} failed ({type(err).__name__}: {err}); waiting {wait}s")
            if attempt == config.MAX_RETRIES:
                raise
            time.sleep(wait)


def needs_download(path, season: str) -> bool:
    """Past seasons never change: download once. The current season is
    refreshed when its file is older than REFRESH_HOURS."""
    if not path.exists():
        return True
    if season != config.CURRENT_SEASON:
        return False
    age_hours = (time.time() - path.stat().st_mtime) / 3600
    return age_hours > config.REFRESH_HOURS


def save(df: pd.DataFrame, path, what: str, allow_empty: bool = False) -> None:
    if df.empty and not allow_empty:
        raise RuntimeError(f"{what} came back empty - stopping.")
    df.to_parquet(path, index=False)
    time.sleep(config.SLEEP_BETWEEN_CALLS)


# ---- One function per kind of download ----------------------------------

def fetch_player_stats(season: str, measure: str, per_mode: str) -> pd.DataFrame:
    return call_with_retry(lambda: leaguedashplayerstats.LeagueDashPlayerStats(
        season=season,
        season_type_all_star="Regular Season",
        measure_type_detailed_defense=measure,
        per_mode_detailed=per_mode,
        timeout=config.TIMEOUT,
    ).get_data_frames()[0], f"{season} {measure} {per_mode}")


def fetch_ptdefend(season: str) -> pd.DataFrame:
    return call_with_retry(lambda: leaguedashptdefend.LeagueDashPtDefend(
        season=season,
        season_type_all_star="Regular Season",
        defense_category="Overall",
        per_mode_simple="Totals",
        timeout=config.TIMEOUT,
    ).league_dash_p_tdefend.get_data_frame(), f"{season} ptdefend")


def fetch_hustle(season: str) -> pd.DataFrame:
    return call_with_retry(lambda: leaguehustlestatsplayer.LeagueHustleStatsPlayer(
        season=season,
        season_type_all_star="Regular Season",
        per_mode_time="Totals",
        timeout=config.TIMEOUT,
    ).hustle_stats_player.get_data_frame(), f"{season} hustle")


def fetch_team(season: str) -> pd.DataFrame:
    return call_with_retry(lambda: leaguedashteamstats.LeagueDashTeamStats(
        season=season,
        season_type_all_star="Regular Season",
        measure_type_detailed_defense="Advanced",
        per_mode_detailed="Totals",
        timeout=config.TIMEOUT,
    ).league_dash_team_stats.get_data_frame(), f"{season} team")


def fetch_onoff(season: str, team_id: int) -> pd.DataFrame:
    """On and off rows for every player on one team, stacked together."""
    def call():
        resp = teamplayeronoffsummary.TeamPlayerOnOffSummary(
            team_id=team_id,
            season=season,
            season_type_all_star="Regular Season",
            measure_type_detailed_defense="Base",
            per_mode_detailed="Totals",
            timeout=config.TIMEOUT,
        )
        on = resp.players_on_court_team_player_on_off_summary.get_data_frame()
        off = resp.players_off_court_team_player_on_off_summary.get_data_frame()
        return pd.concat([on, off], ignore_index=True)
    return call_with_retry(call, f"{season} onoff team {team_id}")


def fetch_playoff_games(season: str) -> pd.DataFrame:
    """One row per team per playoff game (two rows per game)."""
    return call_with_retry(lambda: leaguegamelog.LeagueGameLog(
        season=season,
        season_type_all_star="Playoffs",
        player_or_team_abbreviation="T",
        timeout=config.TIMEOUT,
    ).league_game_log.get_data_frame(), f"{season} playoff games")


def fetch_draft() -> pd.DataFrame:
    return call_with_retry(lambda: drafthistory.DraftHistory(
        league_id="00",
        timeout=config.TIMEOUT,
    ).draft_history.get_data_frame(), "draft history")


def download_salaries() -> None:
    """Copy the salary CSVs from GitHub. Past seasons never change, but the
    current contracts file is refreshed weekly (trades, signings)."""
    config.SALARY_DIR.mkdir(parents=True, exist_ok=True)
    for name in config.SALARY_FILES:
        path = config.SALARY_DIR / name
        age_days = (time.time() - path.stat().st_mtime) / 86400 if path.exists() else None
        if age_days is not None and age_days < config.SALARY_REFRESH_DAYS:
            continue
        print(f"Downloading salaries: {name} ...")
        def call():
            with urllib.request.urlopen(config.SALARY_SOURCE_URL + name,
                                        timeout=config.TIMEOUT) as resp:
                return resp.read()
        data = call_with_retry(call, name)
        if len(data) < 1000:
            raise RuntimeError(f"{name} looks too small ({len(data)} bytes) - stopping.")
        path.write_bytes(data)


def download_all() -> None:
    """Download every file that is missing (or stale, for the current season)."""
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    onoff_dir = config.RAW_DIR / "onoff"
    onoff_dir.mkdir(exist_ok=True)
    team_ids = [t["id"] for t in static_teams.get_teams()]

    # Phase 3. The draft file only changes once a year: delete it after each
    # June draft to pick up the new rookies.
    path = config.RAW_DIR / "draft_history.parquet"
    if not path.exists():
        print("Downloading draft history ...")
        save(fetch_draft(), path, "draft history")
    download_salaries()

    for season in config.SEASONS:
        for tag, measure, per_mode in config.PULLS:
            path = config.RAW_DIR / f"{tag}_{season}.parquet"
            if needs_download(path, season):
                print(f"Downloading {season} {tag} ...")
                save(fetch_player_stats(season, measure, per_mode), path, f"{season} {tag}")

        path = config.RAW_DIR / f"ptdefend_{season}.parquet"
        if needs_download(path, season):
            print(f"Downloading {season} ptdefend ...")
            save(fetch_ptdefend(season), path, f"{season} ptdefend")

        path = config.RAW_DIR / f"hustle_{season}.parquet"
        if season >= config.HUSTLE_FIRST_SEASON and needs_download(path, season):
            print(f"Downloading {season} hustle ...")
            hustle = fetch_hustle(season)
            if hustle.empty:
                print(f"  (no hustle stats for {season}; defense uses the other parts)")
            save(hustle, path, f"{season} hustle", allow_empty=True)

        path = config.RAW_DIR / f"team_{season}.parquet"
        if needs_download(path, season):
            print(f"Downloading {season} team ...")
            save(fetch_team(season), path, f"{season} team")

        # Phase 4: playoff games. The current season has none yet, and a
        # finished season's playoffs never change, so each is pulled once.
        path = config.RAW_DIR / f"playoffs_{season}.parquet"
        if season != config.CURRENT_SEASON and not path.exists():
            print(f"Downloading {season} playoff games ...")
            save(fetch_playoff_games(season), path, f"{season} playoff games")

        # One file per team, so an interrupted run picks up where it stopped.
        todo = [t for t in team_ids
                if needs_download(onoff_dir / f"onoff_{season}_{t}.parquet", season)]
        if todo:
            print(f"Downloading {season} on/off for {len(todo)} teams ...")
        for team_id in todo:
            path = onoff_dir / f"onoff_{season}_{team_id}.parquet"
            save(fetch_onoff(season, team_id), path, f"{season} onoff {team_id}")


# ---- Combining the downloads into tidy tables ---------------------------

def combine() -> pd.DataFrame:
    """Join the player pulls into one row per PLAYER_ID and SEASON."""
    frames = []
    for season in config.SEASONS:
        pg = pd.read_parquet(config.RAW_DIR / f"base_pergame_{season}.parquet")
        p100 = pd.read_parquet(config.RAW_DIR / f"base_per100_{season}.parquet")
        adv = pd.read_parquet(config.RAW_DIR / f"advanced_{season}.parquet")
        sc = pd.read_parquet(config.RAW_DIR / f"scoring_{season}.parquet")

        # TEAM_ID is the player's LAST team this season; TEAM_COUNT > 1 means traded.
        pg = pg[["PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION", "TEAM_COUNT",
                 "AGE", "GP", "MIN", "PTS", "FGA", "FG3A"]]
        pg = pg.rename(columns={"MIN": "MPG", "PTS": "PPG"})
        p100 = p100[["PLAYER_ID", "STL", "BLK", "FG3M", "FG3A"]].rename(
            columns={"STL": "STL_100", "BLK": "BLK_100", "FG3M": "FG3M_100", "FG3A": "FG3A_100"})
        # TM_TOV_PCT is turnovers per 100 plays; older nba_api versions call it TOV_PCT
        tov_col = "TM_TOV_PCT" if "TM_TOV_PCT" in adv.columns else "TOV_PCT"
        # Note: the Advanced table reports MIN per game even when asked for Totals,
        # so total minutes are computed below from the per-game table instead.
        adv = adv[["PLAYER_ID", "TS_PCT", "USG_PCT", "AST_PCT", tov_col,
                   "OREB_PCT", "DREB_PCT", "REB_PCT"]]
        adv = adv.rename(columns={tov_col: "TOV_PCT"})
        sc = sc[["PLAYER_ID", "PCT_PTS_PAINT", "PCT_UAST_FGM"]].rename(
            columns={"PCT_PTS_PAINT": "PAINT_PTS_SHARE", "PCT_UAST_FGM": "UAST_SHARE"})

        df = (pg.merge(p100, on="PLAYER_ID", how="inner")
                .merge(adv, on="PLAYER_ID", how="inner")
                .merge(sc, on="PLAYER_ID", how="left"))
        df["TOTAL_MIN"] = df["MPG"] * df["GP"]
        # Share of shots that are threes (0 when a player took no shots)
        df["FG3A_RATE"] = (df["FG3A"] / df["FGA"]).where(df["FGA"] > 0, 0.0)
        df.insert(0, "SEASON", season)
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)

    # Traded players should appear once per season (the endpoint sums their teams).
    dupes = data.duplicated(["PLAYER_ID", "SEASON"]).sum()
    if dupes:
        raise RuntimeError(f"{dupes} duplicate PLAYER_ID/SEASON rows - check the joins.")
    return data


def combine_defense() -> pd.DataFrame:
    """One row per player-season with the raw defense numbers (may be missing)."""
    frames = []
    for season in config.SEASONS:
        pt = pd.read_parquet(config.RAW_DIR / f"ptdefend_{season}.parquet")
        pt = pt.rename(columns={"CLOSE_DEF_PERSON_ID": "PLAYER_ID"})
        # PCT_PLUSMINUS = opponents' FG% vs this defender minus their usual FG%.
        # Negative is good defense, so flip the sign: higher DFG_DIFF = better.
        df = pt[["PLAYER_ID", "D_FGA"]].copy()
        df["DFG_DIFF"] = -pt["PCT_PLUSMINUS"]
        df = one_row_per_player(df)

        hustle_path = config.RAW_DIR / f"hustle_{season}.parquet"
        if hustle_path.exists() and len(pd.read_parquet(hustle_path)):
            hu = pd.read_parquet(hustle_path)[["PLAYER_ID", "CONTESTED_SHOTS", "DEFLECTIONS"]]
            df = df.merge(hu, on="PLAYER_ID", how="outer")

        onoff = pd.concat([pd.read_parquet(p) for p in
                           sorted((config.RAW_DIR / "onoff").glob(f"onoff_{season}_*.parquet"))],
                          ignore_index=True)
        df = df.merge(onoff_defense(onoff), on="PLAYER_ID", how="outer")
        df.insert(0, "SEASON", season)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    dupes = out.duplicated(["PLAYER_ID", "SEASON"]).sum()
    if dupes:
        raise RuntimeError(f"{dupes} duplicate PLAYER_ID/SEASON defense rows - check the joins.")
    return out


def one_row_per_player(df: pd.DataFrame) -> pd.DataFrame:
    """The tracking-defense table lists a few traded players once per team.
    Combine them: shots defended add up, and DFG_DIFF is averaged weighted by
    shots defended. Without this, those players appeared twice downstream."""
    dup = df["PLAYER_ID"].duplicated(keep=False)
    if not dup.any():
        return df
    d = df[dup].assign(W=df["DFG_DIFF"] * df["D_FGA"])
    g = d.groupby("PLAYER_ID", as_index=False)[["D_FGA", "W"]].sum()
    g["DFG_DIFF"] = (g["W"] / g["D_FGA"]).where(g["D_FGA"] > 0)
    return pd.concat([df[~dup], g[["PLAYER_ID", "D_FGA", "DFG_DIFF"]]], ignore_index=True)


def onoff_defense(onoff: pd.DataFrame) -> pd.DataFrame:
    """ONOFF_DEF = team DEF_RATING with the player OFF minus ON the court.

    Positive means the team allowed fewer points with him playing. A traded
    player has a row per team; those are averaged, weighted by on-court minutes.
    """
    on = onoff[onoff["COURT_STATUS"] == "On"]
    off = onoff[onoff["COURT_STATUS"] == "Off"]
    keys = ["TEAM_ID", "VS_PLAYER_ID"]
    m = on[keys + ["MIN", "DEF_RATING"]].merge(
        off[keys + ["DEF_RATING"]], on=keys, suffixes=("_ON", "_OFF"))
    m["ONOFF_DEF"] = m["DEF_RATING_OFF"] - m["DEF_RATING_ON"]
    m["W"] = m["MIN"] * m["ONOFF_DEF"]
    g = m.groupby("VS_PLAYER_ID")[["W", "MIN"]].sum()
    out = (g["W"] / g["MIN"]).rename("ONOFF_DEF").reset_index()
    return out.rename(columns={"VS_PLAYER_ID": "PLAYER_ID"})


def combine_teams() -> pd.DataFrame:
    frames = []
    for season in config.SEASONS:
        t = pd.read_parquet(config.RAW_DIR / f"team_{season}.parquet")
        t = t[["TEAM_ID", "TEAM_NAME", "GP", "W", "L", "NET_RATING"]].copy()
        t.insert(0, "SEASON", season)
        frames.append(t)
    return pd.concat(frames, ignore_index=True)


def combine_team_minutes() -> pd.DataFrame:
    """Minutes each player played FOR EACH TEAM, from the on/off files.

    The player tables list a traded player once, under his last team, with
    his minutes summed over every team. The on/off files have one row per
    team he played for, so the team weights model can split him correctly.
    Saved to data/processed/ so the model reruns on a fresh clone.
    """
    frames = []
    for season in config.SEASONS:
        files = sorted((config.RAW_DIR / "onoff").glob(f"onoff_{season}_*.parquet"))
        if not files:
            continue
        on = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
        on = on[on["COURT_STATUS"] == "On"]
        on = on[["TEAM_ID", "TEAM_ABBREVIATION", "VS_PLAYER_ID", "GP", "MIN"]].rename(
            columns={"VS_PLAYER_ID": "PLAYER_ID", "MIN": "TEAM_MIN", "GP": "TEAM_GP"})
        on.insert(0, "SEASON", season)
        frames.append(on)
    out = pd.concat(frames, ignore_index=True)
    dupes = out.duplicated(["SEASON", "TEAM_ID", "PLAYER_ID"]).sum()
    if dupes:
        raise RuntimeError(f"{dupes} duplicate player/team/season rows in the on/off files.")
    return out


def combine_playoffs() -> pd.DataFrame:
    """One row per playoff team-season: the furthest round reached and
    whether it won the title.

    A playoff GAME_ID looks like 0042400315: '004' = playoffs, '24' = the
    2024-25 season, then '00', then the round (3 = conference finals), the
    series and the game number. Play-in games start with '005', so they
    are left out.
    """
    frames = []
    for season in config.SEASONS:
        path = config.RAW_DIR / f"playoffs_{season}.parquet"
        if not path.exists():
            continue
        g = pd.read_parquet(path)
        g = g[g["GAME_ID"].astype(str).str.startswith("004")].copy()
        g["ROUND"] = g["GAME_ID"].astype(str).str[7].astype(int)
        teams = g.groupby("TEAM_ID").agg(TEAM_ABBREVIATION=("TEAM_ABBREVIATION", "first"),
                                         ROUND=("ROUND", "max")).reset_index()
        finals = g[g["ROUND"] == 4]
        finals_wins = finals[finals["WL"] == "W"].groupby("TEAM_ID").size()
        teams["CHAMPION"] = teams["TEAM_ID"].map(finals_wins).fillna(0).eq(4)
        n_round = teams.groupby("ROUND").size().reindex([1, 2, 3, 4], fill_value=0).tolist()
        if n_round != [8, 4, 2, 2] or teams["CHAMPION"].sum() != 1:
            raise RuntimeError(f"{season} playoffs look wrong: teams by last round {n_round}, "
                               f"{teams['CHAMPION'].sum()} champions - stopping.")
        teams.insert(0, "SEASON", season)
        frames.append(teams)
    return pd.concat(frames, ignore_index=True)


def main(download: bool = True) -> pd.DataFrame:
    if download:
        download_all()
    data = combine()
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    data.to_parquet(config.PROCESSED_DIR / "player_seasons_raw.parquet", index=False)
    defense = combine_defense()
    defense.to_parquet(config.PROCESSED_DIR / "player_defense_raw.parquet", index=False)
    team = combine_teams()
    team.to_parquet(config.PROCESSED_DIR / "team_seasons.parquet", index=False)
    playoffs = combine_playoffs()
    playoffs.to_parquet(config.PROCESSED_DIR / "playoff_results.parquet", index=False)
    combine_team_minutes().to_parquet(config.PROCESSED_DIR / "player_team_minutes.parquet",
                                      index=False)

    print("\nRows per season (players / with tracking defense / teams):")
    summary = pd.DataFrame({
        "players": data.groupby("SEASON").size(),
        "defense": defense.dropna(subset=["DFG_DIFF"]).groupby("SEASON").size(),
        "hustle": defense.dropna(subset=["CONTESTED_SHOTS"]).groupby("SEASON").size()
        if "CONTESTED_SHOTS" in defense else 0,
        "onoff": defense.dropna(subset=["ONOFF_DEF"]).groupby("SEASON").size(),
        "teams": team.groupby("SEASON").size(),
        "playoff teams": playoffs.groupby("SEASON").size(),
    }).fillna(0).astype(int)
    print(summary.to_string())
    return data


if __name__ == "__main__":
    main()
