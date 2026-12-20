# NBA player value model

A Python model that grades every NBA player from 2013-14 to the current 2026-27 season on one value score built from box-score rate stats, then flags players who are better or worse than their scoring suggests. Data comes from stats.nba.com through [nba_api](https://github.com/swar/nba_api); the pipeline rebuilds from a local cache with one command.

![Value vs points per game, 2025-26](outputs/value_vs_ppg_2025-26.png)

Each dot is a player with enough minutes. The black line is the value you would expect from a player's scoring alone; green dots sit well above it (underrated by points), red dots well below it (overrated by points).

## Findings (2025-26 regular season)

**Top 10 by value:** Nikola Jokić, Giannis Antetokounmpo, Shai Gilgeous-Alexander, Luka Dončić, Victor Wembanyama, Jimmy Butler III, Jalen Duren, Paul Reed, T.J. McConnell, Kawhi Leonard.

- **Jokić** leads by a wide margin (3.85 standard deviations above average) because he is elite on all three pillars at once: efficient at high usage, a top playmaker, and a strong rebounder.
- **Gilgeous-Alexander and Dončić** get there on efficient high-usage scoring and playmaking; neither adds much on the rebounding and box-defense pillar.
- **Paul Reed and T.J. McConnell** make the top 10 in under 1,000 minutes. Their per-possession numbers are excellent in bench roles, which is exactly the small-sample effect phase 2 addresses.

**Most underrated among regular rotation players (1,500+ minutes):**

- **Cam Spencer (MEM), 11.1 PPG:** efficient scoring and strong playmaking for his role.
- **Neemias Queta (BOS), 10.2 PPG:** efficient finishing plus rebounding and rim protection.
- **Tre Jones (CHI), 14.1 PPG:** strong playmaking (assists against turnovers) and efficient scoring for his role.

**Most overrated by scoring (above-average scorers):**

- **Dillon Brooks (PHX), 20.2 PPG:** about average on efficiency for his load, and below average on playmaking and rebounding.
- **Shaedon Sharpe (POR), 20.8 PPG:** scoring volume without matching efficiency or playmaking.
- **Jaylen Brown (BOS), 28.7 PPG:** still above average overall (value +0.78), but well short of what his scoring suggests.

The 2026-27 leaderboard is in [outputs/](outputs/), but about 29 games in it is a small sample.

## How to run

Requires Python 3.10+.

```
py -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python run_all.py
```

The first run downloads 42 tables (about 3 minutes, sleeping between calls to respect the API). Later runs read the cache and only refresh the current season. stats.nba.com blocks most cloud servers, so run it from a home connection.

## Method

1. **Data:** for each season, three versions of `LeagueDashPlayerStats`: per game, per 100 possessions and Advanced. They are joined into one row per player-season.
2. **Sample size:** players need 500 minutes in a full season, scaled down by games played for 2019-20, 2020-21 and the current season.
3. **Outliers and eras:** each stat is clipped at its 1st and 99th percentile, and every z-score is computed within a season, so a 2014 player is only compared with 2014 players.
4. **Three pillars:**
   - **A, efficiency vs load (40%):** a minutes-weighted curve of true shooting % against usage % is fitted each season. A player's efficiency is how far they sit above that curve, plus half-weight credit for usage. This rewards efficient high-usage scorers without punishing efficient role players.
   - **B, playmaking (30%):** assist % minus half-weight turnover %.
   - **C, rebounding and box-score defense (30%):** the average of offensive and defensive rebound %, steals and blocks per 100 possessions.
5. **Value:** the weighted sum of the pillars, re-scaled to a z-score within season.
6. **Hype check:** a line of value on points per game is fitted each season. The residual (actual minus expected value) drives the labels: *Underrated* at +1 or more, *Overrated* at -1 or less for above-average scorers, *All-NBA tier* at value 2 or more.

Team net rating is deliberately left out: it mostly measures a player's team, not the player. All settings live in [src/config.py](src/config.py).

## Data sources

- **[stats.nba.com](https://www.nba.com/stats)** via the [nba_api](https://github.com/swar/nba_api) package: all player statistics. Downloads are cached in `data/raw/` and not committed.
- **[DARKO](https://www.darko.app)**, by Kostya Medvedovsky: the planned benchmark for validating the score in phase 2. DARKO's files are used locally for checks only and are not redistributed here; only summary results (such as rank correlations) will be published.

## Limits

- **Defense is box-score only.** Steals, blocks and defensive rebounds miss most of what good defenders do.
- **Weights are hand-set** (40/30/30), not learned from data.
- **Small samples rank high.** Bench players with strong rate stats in 900 minutes can outrank starters, and the current season is about a third done.
- **No position or role adjustment yet,** so rebounding favours centres and playmaking favours guards.

## Roadmap

1. **Phase 2, better score:** role clusters, tracking and hustle defense, on/off data, weights learned by predicting next season's team net rating, and a benchmark check against DARKO.
2. **Phase 3, contract value:** salary as a share of the cap, with rookie-scale and minimum deals tagged.
3. **Phase 4, championship archetypes:** what the top-8 rotations of past contenders share, and which current teams match.
4. **Phase 5, next season:** which players are likely to improve or decline, tested season by season.
5. **Phase 6, playoff simulator** (optional).

## License

Code is released under the [MIT License](LICENSE). NBA data belongs to the NBA; DARKO data belongs to its author.
