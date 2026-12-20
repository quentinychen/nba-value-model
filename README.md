# NBA player value model

A Python model that grades every NBA player from 2013-14 to the current 2026-27 season on one value score built from box-score, tracking and on/off stats, with weights learned from team results, then flags players who are better or worse than their scoring suggests. Data comes from stats.nba.com through [nba_api](https://github.com/swar/nba_api); the pipeline rebuilds from a local cache with one command.

![Value vs points per game, 2025-26](outputs/value_vs_ppg_2025-26.png)

Each dot is a player with enough minutes. The black line is the value you would expect from a player's scoring alone; green dots sit well above it (underrated by points), red dots well below it (overrated by points).

## Findings (2025-26 regular season)

**Top 10 by value:** Shai Gilgeous-Alexander, Nikola Jokić, Victor Wembanyama, Luka Dončić, Giannis Antetokounmpo, T.J. McConnell, Cade Cunningham, Tyrese Maxey, Kevin Porter Jr., Donovan Mitchell.

- **Gilgeous-Alexander edges Jokić** for first. Both are elite at efficient high-usage scoring and playmaking. The learned weights cut the value of rebounding (Jokić's extra edge) and add a defense pillar where Gilgeous-Alexander is above average and Jokić is about average.
- **Wembanyama rises from 9th to 3rd**, because the new defense pillar sees what box scores miss: opponents shoot far worse than usual against him.
- **T.J. McConnell still ranks 6th on 963 minutes.** His playmaking rate is the best in the league, and shrinkage pulls him toward the primary-creator average, which is itself high. DARKO rates him lower; treat this as a known weak spot.

**Backup centres fixed (mostly).** Phase 1 ranked several low-minute centres in the top 30. With shrinkage, Goga Bitadze drops from 25th to 47th and Jonas Valanciunas from 31st to 73rd. Robert Williams III and Day'Ron Sharpe drop to 39th and 38th. Paul Reed stays 12th, now because of strong tracking defense rather than rebounding alone.

**Most underrated among regular rotation players (1,500+ minutes):**

- **Tre Jones (CHI), 14.1 PPG:** efficient scoring and strong playmaking with few turnovers.
- **Cam Spencer (MEM), 11.1 PPG:** efficient scoring and strong playmaking for a secondary guard.
- **Neemias Queta (BOS), 10.2 PPG:** efficient finishing, rebounding and above-average tracking defense.

**Most overrated by scoring (above-average scorers):** Toumani Camara, Aaron Nesmith, Jabari Smith Jr., Dillon Brooks and Ace Bailey all score more than their efficiency, playmaking and measured defense support. Camara and Nesmith are also where this model and DARKO disagree most (see Limits).

The 2026-27 leaderboard is in [outputs/](outputs/). About 30 games in, each player's numbers are blended with last season's until enough minutes build up.

## How well it works

**Against winning.** The pillar weights are learned by predicting each team's *next-season* net rating from its players' previous-season pillars, testing on one held-out season at a time:

| Predicting team net rating | Error (RMSE) | R² |
|---|---|---|
| Phase 2 learned weights | 3.60 | 0.47 |
| Equal weights | 3.61 | 0.47 |
| Phase 1 hand weights (40/30/30) | 3.74 | 0.43 |
| Last season's net rating | 4.49 | 0.18 |

The player-based scores beat last season's team result by a wide margin. The learned weights beat the phase 1 weights, but only tie equal weights. The bigger lesson is in the weights themselves (chart below): rebounding and box-score defense matter much less than phase 1 assumed, and tracking defense matters about as much as scoring.

![Hand-set vs learned pillar weights](outputs/pillar_weights.png)

**Against DARKO.** Spearman rank correlation with [DARKO](https://www.darko.app)'s DPM (1 = same order):

| Season | Points per game | Phase 1 | Phase 2 |
|---|---|---|---|
| 2021-22 | 0.42 | 0.51 | 0.51 |
| 2022-23 | 0.48 | 0.58 | 0.59 |
| 2023-24 | 0.48 | 0.56 | 0.57 |
| 2024-25 | 0.45 | 0.54 | 0.57 |
| 2025-26 | 0.44 | 0.45 | 0.49 |

Phase 2 agrees with DARKO more than phase 1 in every season checked, and both beat points per game.

## How to run

Requires Python 3.10+.

```
py -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python run_all.py
```

The first run downloads about 530 tables (about 25 minutes, sleeping between calls to respect the API; most are on/off splits, one per team per season). An interrupted run resumes where it stopped. Later runs read the cache and refresh the current season at most every 12 hours.

To run the DARKO benchmark, download season CSVs from [darko.app](https://www.darko.app) (season dropdown, then Download CSV) and save them as `data/external/darko_<season>.csv`, for example `darko_2025-26.csv`. Without them, the benchmark step is skipped. stats.nba.com blocks most cloud servers, so run it from a home connection.

## Method

1. **Data:** for each season, four versions of `LeagueDashPlayerStats` (per game, per 100 possessions, Advanced and Scoring), plus tracking defense (`LeagueDashPtDefend`), hustle stats (`LeagueHustleStatsPlayer`, from 2015-16), on/off splits (`TeamPlayerOnOffSummary`) and team net rating (`LeagueDashTeamStats`).
2. **Who gets scored:** everyone with 100+ minutes is scored, so the team model sees bench players. Leaderboards show players above 500 minutes, scaled down by games played for 2019-20, 2020-21 and the current season.
3. **Outliers and eras:** each stat is clipped at its 1st and 99th percentile and z-scored within a season, using that season's regulars as the reference.
4. **Four pillars:**
   - **A, efficiency for the load:** how far true shooting % sits above a minutes-weighted curve of TS% on usage %, plus half-weight credit for usage and quarter-weight credit for unassisted makes (self-creation).
   - **B, playmaking:** assist % minus half-weight turnover %.
   - **C, rebounding and box-score defense:** offensive and defensive rebound %, steals and blocks per 100 possessions.
   - **D, tracking and on/off defense:** opponents' FG% against him vs their usual FG%, contests and deflections per 36 minutes, and the team's defensive rating with him off vs on. Each part is averaged over two seasons because one season is mostly noise.
5. **Role clusters:** K-Means on usage, assist %, three-point rate, rebound % and paint scoring share groups players into six roles: primary creator, frontcourt hub, secondary guard, spot-up shooter, versatile forward and rim big.
6. **Shrinkage:** each pillar is blended with its role's average as `(minutes × own + k × role average) / (minutes + k)`. The strength k is chosen per pillar as the value that best predicts the same players' scores the next season: 1,000 minutes for scoring efficiency, 500 for playmaking and defense, 250 for rebounding. The in-progress season is blended with each player's previous season instead.
7. **Learned weights:** ridge regression of next-season team net rating on minutes-weighted roster averages of the four pillars, validated by leaving one season out. Result: A 32%, B 27%, C 9%, D 32%.
8. **Value and hype check:** the weighted sum is re-scaled to a z-score within season. A line of value on points per game gives each player's expected value from scoring; the residual drives the labels (*Underrated* at +1 or more, *Overrated* at -1 or less for above-average scorers, *All-NBA tier* at value 2 or more).

Team net rating is never a player input: it's only the target for learning the weights, one season ahead, so team quality can't leak into a player's score. All settings live in [src/config.py](src/config.py).

## Data sources

- **[stats.nba.com](https://www.nba.com/stats)** via the [nba_api](https://github.com/swar/nba_api) package: all player statistics. Downloads are cached in `data/raw/` and not committed.
- **[DARKO](https://www.darko.app)**, by Kostya Medvedovsky: the benchmark used to validate the score. DARKO's files were downloaded by hand, are used locally for checks only and are not redistributed here; only summary results (rank correlations) are published.

## Limits

- **Low-usage 3-and-D players are underrated.** The players DARKO rates far above this model are defensive wings who shoot open threes (Toumani Camara, Herbert Jones, Josh Okogie). No spot-up shooter or versatile forward makes the 2025-26 top 100. Box-score and tracking numbers miss the value of spacing and of guarding the other team's best player.
- **Young high-usage players on weak teams are overrated** compared with DARKO (Keyonte George, Isaiah Collier).
- **Playmaking specialists in bench roles** (T.J. McConnell) still rank high, because the primary-creator role average they're shrunk toward is high.
- **The learned weights only tie equal weights,** so the exact numbers aren't precise. The finding that rebounding matters little is consistent across folds.
- **Traded players** count fully for their last team in the team model.

## Roadmap

1. **Phase 2, better score (done):** role clusters, tracking and hustle defense, on/off data, shrinkage of small samples, weights learned from team results, and a DARKO benchmark.
2. **Phase 3, contract value:** salary as a share of the cap, with rookie-scale and minimum deals tagged.
3. **Phase 4, championship archetypes:** what the top-8 rotations of past contenders share, and which current teams match.
4. **Phase 5, next season:** which players are likely to improve or decline, tested season by season.
5. **Phase 6, playoff simulator** (optional).

## License

Code is released under the [MIT License](LICENSE). NBA data belongs to the NBA; DARKO data belongs to its author.
