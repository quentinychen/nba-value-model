"""Benchmark: how closely does our value score track DARKO?

DARKO (darko.app, by Kostya Medvedovsky) is a respected public estimate of
each player's impact (DPM). We don't expect to match it - it uses play-by-play
and years of history - but a better score should agree with it more. We
compare three scores against DARKO with Spearman rank correlation (1 = same
order, 0 = unrelated):

  points per game   the "hype" baseline any score should beat
  phase 1 value     hand weights, no shrinkage, no defense pillar
  phase 2 value     learned weights, shrinkage, defense pillar

DARKO files are downloaded by hand from darko.app (pick a season, then
Download CSV) and saved as data/external/darko_<season>.csv. They are not
ours to share, so Git ignores them; only the correlations are published.

Run:  python -m src.benchmark
"""
import re
import unicodedata

import pandas as pd

from src import config

ID_COLS = ["nba_id", "player_id", "nbaid", "id"]
NAME_COLS = ["player_name", "player", "name"]
DPM_COLS = ["dpm", "darko_dpm", "x_dpm", "tot_dpm"]


def normalize_name(name: str) -> str:
    """'Nikola Jokić' -> 'nikola jokic'; drops punctuation and Jr./III."""
    name = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    name = re.sub(r"[^a-z ]", "", name.lower())
    return re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", name).strip()


def find_col(df: pd.DataFrame, options: list):
    lower = {c.lower().replace(" ", "_"): c for c in df.columns}
    return next((lower[o] for o in options if o in lower), None)


def load_darko() -> pd.DataFrame:
    frames = []
    for path in sorted(config.EXTERNAL_DIR.glob(config.DARKO_PATTERN)):
        season = path.stem.replace("darko_", "")
        d = pd.read_csv(path)
        dpm = find_col(d, DPM_COLS)
        if dpm is None:
            raise RuntimeError(f"{path.name}: no DPM column. Columns are {list(d.columns)}")
        out = pd.DataFrame({"SEASON": season, "DPM": pd.to_numeric(d[dpm], errors="coerce")})
        id_col, name_col = find_col(d, ID_COLS), find_col(d, NAME_COLS)
        out["PLAYER_ID"] = pd.to_numeric(d[id_col], errors="coerce") if id_col else None
        out["NAME_KEY"] = d[name_col].map(normalize_name) if name_col else None
        frames.append(out)
        print(f"Loaded {path.name}: {len(out)} players (matching on "
              f"{'player id' if id_col else 'name'}, DPM column '{dpm}')")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main() -> pd.DataFrame:
    darko = load_darko()
    if darko.empty:
        print(f"No DARKO files in {config.EXTERNAL_DIR}. See the README for how to add them.")
        return darko

    values = pd.read_parquet(config.PROCESSED_DIR / "player_values.parquet")
    values["NAME_KEY"] = values["PLAYER_NAME"].map(normalize_name)
    if darko["PLAYER_ID"].notna().any():
        m = values.merge(darko.drop(columns="NAME_KEY").dropna(subset=["PLAYER_ID"]),
                         on=["SEASON", "PLAYER_ID"])
    else:
        m = values.merge(darko.drop(columns="PLAYER_ID"), on=["SEASON", "NAME_KEY"])
    m = m.dropna(subset=["DPM"])

    rows = []
    for season, g in m.groupby("SEASON"):
        n_ours = (values["SEASON"] == season).sum()
        rows.append({
            "season": season, "matched": len(g), "of_our_players": n_ours,
            "points_per_game": g["PPG"].corr(g["DPM"], method="spearman"),
            "phase_1_value": g["VALUE_P1"].corr(g["DPM"], method="spearman"),
            "phase_2_value": g["VALUE"].corr(g["DPM"], method="spearman"),
        })
    res = pd.DataFrame(rows).round(3)
    print("\nSpearman correlation with DARKO DPM (higher = closer to DARKO):")
    print(res.to_string(index=False))
    res.to_csv(config.OUTPUT_DIR / "benchmark_darko.csv", index=False)

    # Where do we disagree most? Compare ranks within the latest season.
    latest = m[m["SEASON"] == m["SEASON"].max()].copy()
    latest["OUR_PCTL"] = latest["VALUE"].rank(pct=True)
    latest["DARKO_PCTL"] = latest["DPM"].rank(pct=True)
    latest["GAP"] = latest["OUR_PCTL"] - latest["DARKO_PCTL"]
    cols = ["PLAYER_NAME", "ROLE", "TOTAL_MIN", "VALUE", "DPM", "GAP"]
    print(f"\n{latest['SEASON'].iloc[0]}: we rate higher than DARKO does")
    print(latest.nlargest(8, "GAP")[cols].round(2).to_string(index=False))
    print("\n... and lower than DARKO does")
    print(latest.nsmallest(8, "GAP")[cols].round(2).to_string(index=False))
    return res


if __name__ == "__main__":
    main()
