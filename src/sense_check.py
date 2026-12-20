"""Step 6: print lists to eyeball. Run:  python -m src.sense_check [season]"""
import sys

import pandas as pd

from src import config

season = sys.argv[1] if len(sys.argv) > 1 else "2025-26"
v = pd.read_parquet(config.PROCESSED_DIR / "player_values.parquet")
v = v[v["SEASON"] == season]
cols = ["RANK", "PLAYER_NAME", "TEAM_ABBREVIATION", "GP", "TOTAL_MIN", "PPG", "VALUE",
        "RESIDUAL", "pillar_a", "pillar_b", "pillar_c", "LABEL"]
pd.set_option("display.width", 200)
print(f"\n== {season} top 15 ==")
print(v.nsmallest(15, "RANK")[cols].round(2).to_string(index=False))
print("\n== Most underrated ==")
print(v.nlargest(5, "RESIDUAL")[cols].round(2).to_string(index=False))
print("\n== Most overrated (above-average scorers) ==")
print(v[v["PPG_Z"] > 0].nsmallest(5, "RESIDUAL")[cols].round(2).to_string(index=False))
