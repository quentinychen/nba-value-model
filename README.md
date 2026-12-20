# NBA player value model

A Python model that grades every NBA player from 2013-14 to the current 2026-27 season on one value score built from box-score, tracking and on/off stats, with weights learned from team results, then flags players who are better or worse than their scoring suggests, which contracts give teams the most for their money, and how championship contenders are built. Data comes from stats.nba.com through [nba_api](https://github.com/swar/nba_api); the pipeline rebuilds from a local cache with one command.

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

## Contract value (phase 3)

![Value added vs salary, 2025-26](outputs/value_vs_pay_2025-26.png)

Each dot is a graded player, placed by salary (% of the cap) and **value added**: his value score above a minimum-salary player, times the share of the season he was on the court. The black line is **fair pay** for that much value. Dots left of the line are bargains; dots right of it cost more than they gave.

- **Veterans are paid for the past.** Across 13 completed seasons, veteran contracts cost about 5% of the cap more than their production that season was worth, and only 1 in 5 beat fair pay. Minimum deals beat it 85% of the time.
- **Rookie deals are a coin flip that pays off big.** Only 55% of rookie-scale players play above replacement level, but 70% of those are bargains. In 2025-26, Amen Thompson, Victor Wembanyama and Stephon Castle were each worth 13 to 16% of the cap more than they were paid.
- **Best veteran deals in 2025-26:** Ryan Rollins (MIL) gave the value of a 23%-of-cap player for 2.6%. Tre Jones (CHI), Neemias Queta (BOS) and Cam Spencer (MEM) were close behind.
- **Worst deals are mostly injuries.** Jayson Tatum, Anthony Davis and Joel Embiid played well when healthy, but max salaries for 500 to 1,200 minutes can't pay off. Zach LaVine and Khris Middleton are the exceptions: they played most of the season at or below replacement level.
- **Stars hit a ceiling.** The best players are paid near the max, and the max caps what anyone can earn, so the model can't show how much more than the max a Jokić is worth (see Limits).

![Average surplus by contract type](outputs/surplus_by_contract_type.png)

Every player-season, with salary, tag, fair pay and surplus, is in [outputs/contract_value.csv](outputs/contract_value.csv). Surplus in millions is shown at the 2026-27 cap so seasons compare.

## Championship archetypes (phase 4)

![Three ways conference finalists were built](outputs/archetype_profiles.png)

Each team-season is described by its **rotation**, the 8 players with the most regular-season minutes for that team: its best and second-best player's value score, its depth (the 6th to 8th best), its three-point rate, rim protection, defense, and the share of minutes played by big men. Every number is compared with the other teams that season. K-Means then groups the 52 conference finalists from 2013-14 to 2025-26 into three types:

| Archetype | What it looks like | Examples | Finalists | Made the Finals | Titles |
|---|---|---|---|---|---|
| **Two-star core** | Two stars (both about 2 standard deviations above an average team's), elite defense, few minutes for big men | Warriors 2015-18, 2020 Lakers, 2025 Thunder | 13 | 8 | 6 |
| **Deep two-way** | No standout star, but the deepest bench and strong defense | 2014 Spurs, 2019 Raptors, 2024 Celtics | 18 | 7 | 4 |
| **One star and shooters** | One star, threes around him, below-average defense and rim protection | LeBron's Cavaliers, 2023 Nuggets, 2026 Knicks | 21 | 11 | 3 |

- **Two stars win titles most often:** 6 of 13 two-star finalists won it all, against 7 of the other 39. With this few teams that gap is suggestive, not proven (Fisher's exact test, p = 0.06).
- **Stars, not depth, separate the Finals teams from the conference finals losers.** Teams that reached the Finals had a best player 1.26 standard deviations above an average team's, against 0.68 for teams that lost a round earlier. Their depth was about the same (0.43 vs 0.36).
- **The types blur into each other.** The silhouette score is 0.19 (under 0.25 means weak groups), so these are three corners of a continuum rather than clean boxes. They are stable, though: re-clustering random 80% samples puts the same teams together 91% of the time.

**Does roster build predict a deep run?** A logistic regression of "reached the conference finals" was trained on all seasons but one and tested on the season it never saw, for every season. It has to beat the team's plain regular-season net rating:

| Predicting conference finalists, unseen seasons | Log loss (lower is better) | AUC | Real finalists among each season's top 4 |
|---|---|---|---|
| Base rate, no model | 0.393 | 0.50 | 0.5 |
| Net rating only | 0.264 | 0.889 | 2.15 |
| Roster build only | 0.299 | 0.832 | 1.69 |
| Net rating + roster build | **0.256** | **0.894** | 2.00 |

Roster build alone does far better than chance, but net rating does better still, and adding roster build to net rating improves the probabilities only slightly. Of the roster features, only the best player's score (and, negatively, minutes to big men) adds much once net rating is known. **So the archetypes mostly describe contenders rather than predict them:** good regular-season teams make deep runs, and the best player is the one part of roster build that adds to that.

![Contender chances, 2026-27 so far](outputs/contenders_2026-27.png)

**This season so far:** San Antonio (72%), Boston (66%) and the Lakers (57%) have the best chance of reaching the conference finals, then Houston (40%). San Antonio and the Lakers are closest to the two-star core. These numbers move as the season goes on, and a star who has missed games (Anthony Edwards so far) drops out of his team's rotation. The full table is in [outputs/contenders_2026-27.csv](outputs/contenders_2026-27.csv) and every finalist's archetype is in [outputs/finalist_archetypes.csv](outputs/finalist_archetypes.csv).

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

The first run downloads about 545 tables from stats.nba.com plus three salary files from GitHub (about 25 minutes, sleeping between calls to respect the API; most are on/off splits, one per team per season). An interrupted run resumes where it stopped. Later runs read the cache and refresh the current season at most every 12 hours.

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

9. **Contract value (phase 3):**
   - **Salary** is each player's cap hit as a share of that season's salary cap, so a 2014 salary and a 2026 salary compare.
   - **Contract tags:** *rookie scale* is a first-round pick's first four seasons (from the NBA's draft history; it agrees with Spotrac's own labels on 98% of player-seasons). *Minimum* is a cap hit at or below the two-year minimum salary, which is what every one-year veteran minimum deal counts against the cap. *Two-way* comes from the source's labels. Everything else is *veteran*.
   - **Value added** = (value score − replacement level) × minutes ÷ (games × 48). Replacement level is the median value of minimum-salary players that season, about −0.4: what any team can sign at any time for the least money.
   - **Market curve:** isotonic regression (the best-fitting curve that only goes up) of salary on value added, fit on veteran and minimum contracts from completed seasons. Rookie-scale pay is set by draft slot, so it's left out. Held out one season at a time, it explains 38% of pay differences; the value score alone, ignoring minutes, explains 31%.
   - **Fair pay** is that curve with its bottom moved to the minimum salary, because the market pays even replacement-level veterans about 6% of the cap for past seasons. The top stays where the market pays its best players. **Surplus** = fair pay − actual salary.

10. **Championship archetypes (phase 4):**
   - **Playoff results:** `LeagueGameLog` with season type Playoffs, one call per completed season. A playoff game id holds the round (`0042400315` is round 3, the conference finals), so each team's furthest round and the champion come straight from the game list.
   - **Rotation:** each team's 8 players with the most regular-season minutes for that team, from the on/off files (so a traded player counts only for the minutes he played with each team). Regular season, not playoffs, so every team, including this season's, is described the same way with nothing known only afterwards.
   - **Team features:** best and second-best player's value score, average value of the 6th to 8th best, and minutes-weighted three-point rate, blocks per 100 and defense pillar, plus the minutes share of rim bigs and frontcourt hubs. Each is z-scored within the season across all 30 teams.
   - **Archetypes:** K-Means (k = 3) on the conference finalists, named after looking at the centres.
   - **Test:** logistic regression of reaching the conference finals, left out one season at a time. The penalty strength is chosen inside each training set by another leave-one-season-out loop (nested cross-validation), so the test season never helps choose anything. This season's chances come from whichever model did better on unseen seasons.

Team net rating is never a player input: it's only the target for learning the weights, one season ahead, so team quality can't leak into a player's score. All settings live in [src/config.py](src/config.py).

## Data sources

- **[stats.nba.com](https://www.nba.com/stats)** via the [nba_api](https://github.com/swar/nba_api) package: all player statistics. Downloads are cached in `data/raw/` and not committed.
- **Salaries:** the public [gabriel1200/site_Data](https://github.com/gabriel1200/site_Data) repository, which collects team payrolls and current contracts from [Spotrac](https://www.spotrac.com/nba/). The files are downloaded to `data/external/salaries/` and not committed; the repo publishes only salary as % of the cap and its own results. Salary cap figures are from the NBA's yearly announcements ([2026-27](https://pr.nba.com/2026-27-salary-cap/)); minimum salaries from [SalarySwish](https://www.salaryswish.com/minimum-salary-faq).
- **Draft history:** `DraftHistory` from stats.nba.com, for rookie-scale tags.
- **[DARKO](https://www.darko.app)**, by Kostya Medvedovsky: the benchmark used to validate the score. DARKO's files were downloaded by hand, are used locally for checks only and are not redistributed here; only summary results (rank correlations) are published.

## Limits

- **Low-usage 3-and-D players are underrated.** The players DARKO rates far above this model are defensive wings who shoot open threes (Toumani Camara, Herbert Jones, Josh Okogie). No spot-up shooter or versatile forward makes the 2025-26 top 100. Box-score and tracking numbers miss the value of spacing and of guarding the other team's best player.
- **Young high-usage players on weak teams are overrated** compared with DARKO (Keyonte George, Isaiah Collier).
- **Playmaking specialists in bench roles** (T.J. McConnell) still rank high, because the primary-creator role average they're shrunk toward is high.
- **The learned weights only tie equal weights,** so the exact numbers aren't precise. The finding that rebounding matters little is consistent across folds.
- **Traded players** count fully for their last team in the team model.
- **Contract value is one season at a time.** A long deal that is bad today may have been fair when signed, and the model doesn't price future years, injury risk or what a player means to ticket sales.
- **The max salary hides star value.** Fair pay is learned from real salaries, which stop at the max, so the best players can look fairly paid or even overpaid when the open market would pay them far more.
- **Archetypes rest on 52 teams.** Three groups from 52 teams is a description with wide error bars, and the groups overlap. The defense feature includes on/off ratings, which partly measure the team itself.
- **Regular-season rotations miss playoff changes:** a deadline trade, an injury or a shortened playoff rotation isn't seen. The model also ranks all 30 teams together rather than two per conference.
- **Salary gaps:** 2013-14 Charlotte is missing from the salary source (it repeats New Orleans' payroll), so those players have no contract value. About 3% of graded player-seasons have no salary match.

## Roadmap

1. **Phase 2, better score (done):** role clusters, tracking and hustle defense, on/off data, shrinkage of small samples, weights learned from team results, and a DARKO benchmark.
2. **Phase 3, contract value (done):** salary as a share of the cap, rookie-scale and minimum tags, value added over replacement, a market curve and surplus per contract.
3. **Phase 4, championship archetypes (done):** three types of conference finalist, a test of whether roster build predicts deep runs, and this season's contenders.
4. **Phase 5, next season:** which players are likely to improve or decline, tested season by season.
5. **Phase 6, playoff simulator** (optional).

## License

Code is released under the [MIT License](LICENSE). NBA data belongs to the NBA; DARKO data belongs to its author; salary data belongs to its collectors.
