"""Step 2: download player stats from stats.nba.com and cache them as Parquet.

Run:  python -m src.ingest
"""
import time

import pandas as pd
from nba_api.stats.endpoints import leaguedashplayerstats

from src import config


def fetch_one(season: str, measure: str, per_mode: str) -> pd.DataFrame:
    """One API call, retried with a growing wait if it fails."""
    for attempt in range(1, config.MAX_RETRIES + 1):
        try:
            resp = leaguedashplayerstats.LeagueDashPlayerStats(
                season=season,
                season_type_all_star="Regular Season",
                measure_type_detailed_defense=measure,
                per_mode_detailed=per_mode,
                timeout=config.TIMEOUT,
            )
            return resp.get_data_frames()[0]
        except Exception as err:  # network errors, timeouts, bad JSON
            wait = 5 * 2 ** (attempt - 1)
            print(f"  attempt {attempt} failed ({type(err).__name__}: {err}); waiting {wait}s")
            if attempt == config.MAX_RETRIES:
                raise
            time.sleep(wait)


def download_all() -> None:
    """Download every season x pull that is not cached yet."""
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    for season in config.SEASONS:
        for tag, measure, per_mode in config.PULLS:
            path = config.RAW_DIR / f"{tag}_{season}.parquet"
            # The current season changes daily, so always refresh it.
            if path.exists() and season != config.CURRENT_SEASON:
                continue
            print(f"Downloading {season} {tag} ...")
            df = fetch_one(season, measure, per_mode)
            if df.empty:
                raise RuntimeError(f"{season} {tag} came back empty - stopping.")
            df.to_parquet(path, index=False)
            time.sleep(config.SLEEP_BETWEEN_CALLS)


def combine() -> pd.DataFrame:
    """Join the three pulls into one row per PLAYER_ID and SEASON."""
    frames = []
    for season in config.SEASONS:
        pg = pd.read_parquet(config.RAW_DIR / f"base_pergame_{season}.parquet")
        p100 = pd.read_parquet(config.RAW_DIR / f"base_per100_{season}.parquet")
        adv = pd.read_parquet(config.RAW_DIR / f"advanced_{season}.parquet")

        pg = pg[["PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION", "AGE", "GP", "MIN", "PTS"]]
        pg = pg.rename(columns={"MIN": "MPG", "PTS": "PPG"})
        p100 = p100[["PLAYER_ID", "STL", "BLK"]].rename(
            columns={"STL": "STL_100", "BLK": "BLK_100"})
        # TM_TOV_PCT is turnovers per 100 plays; older nba_api versions call it TOV_PCT
        tov_col = "TM_TOV_PCT" if "TM_TOV_PCT" in adv.columns else "TOV_PCT"
        # Note: the Advanced table reports MIN per game even when asked for Totals,
        # so total minutes are computed below from the per-game table instead.
        adv = adv[["PLAYER_ID", "TS_PCT", "USG_PCT", "AST_PCT", tov_col,
                   "OREB_PCT", "DREB_PCT"]]
        adv = adv.rename(columns={tov_col: "TOV_PCT"})

        df = pg.merge(p100, on="PLAYER_ID", how="inner").merge(adv, on="PLAYER_ID", how="inner")
        df["TOTAL_MIN"] = df["MPG"] * df["GP"]
        df.insert(0, "SEASON", season)
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)

    # Traded players should appear once per season (the endpoint sums their teams).
    dupes = data.duplicated(["PLAYER_ID", "SEASON"]).sum()
    if dupes:
        raise RuntimeError(f"{dupes} duplicate PLAYER_ID/SEASON rows - check the joins.")
    return data


def main() -> pd.DataFrame:
    download_all()
    data = combine()
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    data.to_parquet(config.PROCESSED_DIR / "player_seasons_raw.parquet", index=False)
    print("\nRows per season:")
    print(data.groupby("SEASON").size().to_string())
    return data


if __name__ == "__main__":
    main()
