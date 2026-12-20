"""Print lists to eyeball. Run:  python -m src.sense_check [season]"""
import sys

import pandas as pd

from src import config

season = sys.argv[1] if len(sys.argv) > 1 else "2025-26"
v = pd.read_parquet(config.PROCESSED_DIR / "player_values.parquet")
v = v[v["SEASON"] == season]
cols = ["RANK", "RANK_P1", "PLAYER_NAME", "TEAM_ABBREVIATION", "ROLE", "TOTAL_MIN", "PPG",
        "VALUE", "RESIDUAL", "pillar_a", "pillar_b", "pillar_c", "pillar_d", "LABEL"]
pd.set_option("display.width", 220)
print(f"\n== {season} top 15 (RANK_P1 = rank with phase 1 method) ==")
print(v.nsmallest(15, "RANK")[cols].round(2).to_string(index=False))
print("\n== Most underrated ==")
print(v.nlargest(5, "RESIDUAL")[cols].round(2).to_string(index=False))
print("\n== Most overrated (above-average scorers) ==")
print(v[v["PPG_Z"] > 0].nsmallest(5, "RESIDUAL")[cols].round(2).to_string(index=False))
v = v.assign(MOVE=v["RANK_P1"] - v["RANK"])
print("\n== Biggest drops since phase 1 (among phase 1's top 60) ==")
print(v[v["RANK_P1"] <= 60].nsmallest(8, "MOVE")[cols].round(2).to_string(index=False))
print("\n== Biggest rises (now in the top 60) ==")
print(v[v["RANK"] <= 60].nlargest(8, "MOVE")[cols].round(2).to_string(index=False))
print("\n== Average rank by role (top 100 only) ==")
top = v[v["RANK"] <= 100]
print(top.groupby("ROLE")["RANK"].agg(["count", "mean"]).round(1).to_string())
