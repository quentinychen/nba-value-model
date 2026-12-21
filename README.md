# NBA player value model

A Python model that grades every NBA player from 2013-14 to the current 2026-27 season on one value score built from box-score, tracking and on/off stats, with weights learned from team results, then flags players who are better or worse than their scoring suggests, which contracts give teams the most for their money, how championship contenders are built, which players are likely to improve or decline next season, and who is likely to win this season's title. Data comes from stats.nba.com through [nba_api](https://github.com/swar/nba_api); the pipeline rebuilds from a local cache with one command. To grade your own players or other seasons, see [Use it yourself](#use-it-yourself).

![Value vs points per game, 2025-26](outputs/value_vs_ppg_2025-26.png)

Each dot is a player with enough minutes. The black line is the value you would expect from a player's scoring alone; green dots sit well above it (underrated by points), red dots well below it (overrated by points).

## Findings (2025-26 regular season)

**Top 10 by value:** Shai Gilgeous-Alexander, Nikola Jokić, Victor Wembanyama, Luka Dončić, Giannis Antetokounmpo, T.J. McConnell, Cade Cunningham, Tyrese Maxey, Kevin Porter Jr., Donovan Mitchell.

- **Gilgeous-Alexander edges Jokić** for first. Both are elite at efficient high-usage scoring and playmaking. The learned weights cut the value of rebounding (Jokić's extra edge) and add a defense pillar where Gilgeous-Alexander is above average and Jokić is about average.
- **Wembanyama rises from 9th to 3rd**, because the new defense pillar sees what box scores miss: opponents shoot far worse than usual against him.
- **T.J. McConnell still ranks 6th on 963 minutes.** His playmaking rate is the best in the league, and shrinkage pulls him toward the primary-creator average, which is itself high. DARKO rates him lower; treat this as a known weak spot.

**Backup centres fixed (mostly).** Phase 1 ranked several low-minute centres in the top 30. With shrinkage, Goga Bitadze drops from 25th to 45th and Jonas Valanciunas from 31st to 70th. Robert Williams III and Day'Ron Sharpe drop to 39th and 37th. Paul Reed stays 12th, now because of strong tracking defense rather than rebounding alone.

**Most underrated among regular rotation players (1,500+ minutes):**

- **Cam Spencer (MEM), 11.1 PPG:** efficient scoring and strong playmaking for a secondary guard.
- **Neemias Queta (BOS), 10.2 PPG:** efficient finishing, rebounding and above-average tracking defense.
- **Tre Jones (CHI), 14.1 PPG:** efficient scoring and strong playmaking with few turnovers.

**Most overrated by scoring (above-average scorers):** Toumani Camara, Aaron Nesmith, Jabari Smith Jr., Dillon Brooks and Ace Bailey all score more than their efficiency, playmaking and measured defense support. Camara and Nesmith are also where this model and DARKO disagree most (see Limits).

The 2026-27 leaderboard is in [outputs/](outputs/). About 30 games in, each player's numbers are blended with last season's until enough minutes build up.

## Contract value (phase 3)

![Value added vs salary, 2025-26](outputs/value_vs_pay_2025-26.png)

Each dot is a graded player, placed by salary (% of the cap) and **value added**: his value score above a minimum-salary player, times the share of the season he was on the court. The black line is **fair pay** for that much value. Dots left of the line are bargains; dots right of it cost more than they gave.

- **Veterans are paid for the past.** Across 13 completed seasons, veteran contracts cost about 5% of the cap more than their production that season was worth, and only 1 in 5 beat fair pay. Minimum deals beat it 84% of the time.
- **Rookie deals are a coin flip that pays off big.** Only 55% of rookie-scale players play above replacement level, but 68% of those are bargains. In 2025-26, Amen Thompson, Victor Wembanyama and Stephon Castle were each worth 13 to 16% of the cap more than they were paid.
- **Best veteran deals in 2025-26:** Ryan Rollins (MIL) gave the value of a 23%-of-cap player for 2.6%. Neemias Queta (BOS), Cam Spencer (MEM) and Kevin Porter Jr. (MIL) were close behind.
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
| **Deep two-way** | No standout star, but the deepest bench and strong defense | 2014 Spurs, 2019 Raptors, 2024 Celtics | 17 | 7 | 4 |
| **One star and shooters** | One star, threes around him, below-average defense and rim protection | LeBron's Cavaliers, 2023 Nuggets, 2026 Knicks | 22 | 11 | 3 |

- **Two stars win titles most often:** 6 of 13 two-star finalists won it all, against 7 of the other 39. With this few teams that gap is suggestive, not proven (Fisher's exact test, p = 0.06).
- **Stars, not depth, separate the Finals teams from the conference finals losers.** Teams that reached the Finals had a best player 1.25 standard deviations above an average team's, against 0.68 for teams that lost a round earlier. Their depth was about the same (0.45 vs 0.33).
- **The types blur into each other.** The silhouette score is 0.19 (under 0.25 means weak groups), so these are three corners of a continuum rather than clean boxes. They are stable, though: re-clustering random 80% samples puts the same teams together 91% of the time.

**Does roster build predict a deep run?** A logistic regression of "reached the conference finals" was trained on all seasons but one and tested on the season it never saw, for every season. It has to beat the team's plain regular-season net rating:

| Predicting conference finalists, unseen seasons | Log loss (lower is better) | AUC | Real finalists among each season's top 4 |
|---|---|---|---|
| Base rate, no model | 0.393 | 0.50 | 0.5 |
| Net rating only | 0.264 | 0.889 | 2.15 |
| Roster build only | 0.299 | 0.832 | 1.77 |
| Net rating + roster build | **0.254** | **0.895** | 1.92 |

Roster build alone does far better than chance, but net rating does better still, and adding roster build to net rating improves the probabilities only slightly. Of the roster features, only the best player's score (and, negatively, minutes to big men) adds much once net rating is known. **So the archetypes mostly describe contenders rather than predict them:** good regular-season teams make deep runs, and the best player is the one part of roster build that adds to that.

![Contender chances, 2026-27 so far](outputs/contenders_2026-27.png)

**This season so far:** San Antonio (72%), Boston (68%) and the Lakers (56%) have the best chance of reaching the conference finals, then Houston (40%). San Antonio and the Lakers are closest to the two-star core. These numbers move as the season goes on, and a star who has missed games (Anthony Edwards so far) drops out of his team's rotation. The full table is in [outputs/contenders_2026-27.csv](outputs/contenders_2026-27.csv) and every finalist's archetype is in [outputs/finalist_archetypes.csv](outputs/finalist_archetypes.csv).

## Improve or decline next season (phase 5)

![Projected risers and fallers for 2027-28](outputs/projections_2027-28.png)

For every player who was a regular two seasons in a row, the model asks how much his value score changed from one season to the next, using only what was known at the end of the first season: age, years since the draft, draft pick, value score, last season's trend, minutes, games played, the four pillars, a few raw rates and role. "Improved" means up by 0.5 or more (about 1 regular in 5), "declined" means down by 0.5 or more (another 1 in 5).

![Average change in value by age](outputs/age_curve.png)

- **Age is the clearest pattern.** Players aged 19 to 21 gain about 0.3 a season on average. Gains fade to near zero by 24 or 25, small declines start at 26, and players past 30 lose about 0.15 a season. At 37 and older the average drop is 0.4.
- **Good seasons drift back toward average.** A player's value score this season is the single most useful input, because the best seasons tend to be followed by slightly worse ones and the worst by slightly better ones (regression to the mean). The model's next most useful inputs are last season's trend and age.

**Does it beat simple rules?** Each model was trained on every season but one and tested on the season it never saw, for each of the 12 target seasons from 2014-15 to 2025-26:

| Predicting next season's change in value, unseen seasons | Error (RMSE) | Change explained (R²) | Spotting risers (AUC) | Spotting fallers (AUC) | Of its 25 top risers each season, share that rose 0.5+ | Of its 25 top fallers, share that fell 0.5+ |
|---|---|---|---|---|---|---|
| No change | 0.622 | 0 | 0.50 | 0.50 | 22% (chance) | 22% (chance) |
| Regression to the mean | 0.595 | 0.09 | 0.65 | 0.65 | 40% | 28% |
| Age curve + regression to the mean | 0.570 | 0.16 | 0.70 | 0.69 | 38% | 42% |
| **Full model** (gradient boosting) | **0.558** | **0.20** | **0.73** | **0.71** | **44%** | **44%** |

![Model comparison](outputs/trajectory_models.png)

The full model beats every simple rule on every measure, but most of what it knows is already in the age curve and regression to the mean: it explains 20% of the change, against 16% for those two rules alone. **About 80% of next season's change can't be predicted from this season's numbers**: injuries, trades, new roles and plain luck. Its predictions are well calibrated, though: the fifth of players it rates most likely to rise gained 0.39 on average (it predicted 0.42), and the fifth it rates most likely to fall lost 0.39 (it predicted 0.40).

**Live check on this season.** Projections for 2026-27 made only from 2025-26 data, compared with 2026-27 so far: the rank correlation is 0.21 over 283 players, and 19 of the 25 projected fallers are down so far (10 of the 25 risers are up). This season's scores are still half blended with last season's, which pulls every change toward zero, so this is an early read.

**Next season (2027-28), from 2026-27 so far.** Among players at or above average now, the most likely risers are this year's and last year's young lottery picks: Mikel Brown Jr., Derik Queen, Keaton Wagler, Darryn Peterson, Darius Acuff Jr., VJ Edgecombe and Cooper Flagg (Flagg already rates 2.2 and is still projected to rise). The most likely fallers are older players coming off strong seasons: Stephen Curry (38, an 80% chance of dropping 0.5 or more), Brook Lopez, Jrue Holiday, Paul George, Alex Caruso and Derrick White, plus Cam Spencer, whose 2025-26 breakout the model expects to partly fade. These projections use a third of a season and will firm up as 2026-27 goes on.

Below-average players are projected to rise most of all (Tyus Jones, Sion James, Herbert Jones). That's mostly regression to the mean: a weak season is partly bad luck, and a player who keeps a rotation spot usually bounces back. The model can't see who loses his spot, though (see Limits). Every regular's projection, with a chance of improving and of declining by 0.5+, is in [outputs/projections_2027-28.csv](outputs/projections_2027-28.csv); the 2026-27 projections from last season are in [outputs/projections_2026-27.csv](outputs/projections_2026-27.csv), and every back-tested prediction is in [outputs/trajectory_backtest.csv](outputs/trajectory_backtest.csv).

## Playoff simulator (phase 6)

![2026-27 title odds](outputs/title_odds_2026-27.png)

The simulator plays out the rest of the 2026-27 regular season, the play-in and the playoffs 10,000 times, game by game, and counts how often each team reaches each round. It has three parts, each tested on seasons it never saw.

**1. Team strength, in net rating points.** Two measurements of the same thing are blended: the team's own net rating (what has happened so far) and a **roster rating**, the minutes-weighted value score of its 8 most-used players converted to net rating points (who they have; it explains 62% of the spread in team net rating). The blend is the same shrinkage formula phase 2 used for players, with games in place of minutes: `strength = (games × net rating + k × roster rating) / (games + k)`. Here k isn't tuned; it comes from two measured spreads. One game's result lands about 14.8 points per 100 possessions away from what the two teams' ratings expect, and a team's true level sits about 2.6 points from its roster rating, so k = 14.8² / 2.6² ≈ **33 games**. After about 33 games a team's own results count as much as its roster. At 27 games into 2026-27, they count a little less.

**2. A game model.** A logistic curve fit on 1,089 playoff games since 2013-14 gives the chance that the home team wins one game. Each candidate was trained on every season but one and scored on the season it never saw:

| Predicting one playoff game, unseen seasons | Log loss (lower = better) | Right |
|---|---|---|
| Coin flip | 0.693 | 50% |
| Home court only | 0.677 | 59% |
| Roster rating + home court | 0.649 | 62% |
| Net rating + home court | 0.641 | 64% |
| **Blend + home court** | **0.638** | **65%** |
| Blend + home court + **star power** (phase 4's best two players) | **0.635** (chosen) | 64% |
| Blend + home court + all seven phase 4 roster-build features | 0.638 | 65% |

The blend beats either measurement alone. Of phase 4's roster-build features, only star power adds anything once strength is known: with two teams of equal strength, the one with the better top two players wins slightly more often in the playoffs. The gain is small, and the other five features (depth, three-point rate, rim protection, defense, big men) only add noise, which agrees with phase 4's finding that archetypes describe contenders more than they predict them. Home court is worth about 3 points per 100 possessions: equal teams win 59% at home. A team 6 points better wins 75% at home and 59% away.

**3. Series and brackets.** Series are best-of-7 with home court on games 1, 2, 5 and 7 for the team with the better record. Applied to all 195 real series since 2013-14, the model's favourite won 71% (the home-court team won 72%, but the model's probabilities were sharper: log loss 0.54 against 0.59 for "home court wins 72% of the time").

**Backtest: 13 past brackets.** For every season since 2013-14, the simulator played the real first-round bracket 10,000 times with a game model that never saw that season:

- The real champion was the pre-playoff favourite in **7 of 13** seasons and got an average title chance of **30%**, against 6% if all 16 teams were equal.
- The misses were the famous upsets: 2015-16 Cleveland (7%, behind the 73-win Warriors), 2018-19 Toronto (9%), 2019-20 Lakers (9%, bubble) and 2025-26 New York (1%).
- The chances are honest: when the simulator gave a team a 20% chance of reaching a round, it happened about 23% of the time, and the same holds in most ranges (left chart below). The weakest range is 50-70%: those teams made it 48% of the time, so the simulator is a little too sure of its mid-sized favourites.

![Backtest of the simulator](outputs/playoff_backtest.png)

**This season, after about 27 games.** San Antonio is the favourite at **35%** (23-6, the best net rating, Wembanyama), then Boston 19%, the Lakers 10%, Detroit 9% and Houston 7%. Detroit is ahead of better Western teams because the East is weaker: it reaches the conference finals in 47% of runs. Two teams show what the roster rating adds. Minnesota is 20-9 with a +7.3 net rating, but its rotation rates as an average team, so the simulator treats much of its start as luck (1% title). Denver is 14-12 with a negative net rating, but its roster rates +5.4 (Jokić), so it's expected to play better from here (2%). The simulator's conference-finals chances rank teams almost the same way as phase 4's model (rank correlation 0.88). Every team's chances of the top 6, the playoffs and each round are in [outputs/title_odds_2026-27.csv](outputs/title_odds_2026-27.csv), and every back-tested bracket is in [outputs/playoff_backtest.csv](outputs/playoff_backtest.csv).

## How well it works

**Against winning.** The pillar weights are learned by predicting each team's *next-season* net rating from its players' previous-season pillars, testing on one held-out season at a time:

| Predicting team net rating | Error (RMSE) | R² |
|---|---|---|
| Phase 2 learned weights | 3.59 | 0.47 |
| Equal weights | 3.61 | 0.47 |
| Phase 1 hand weights (40/30/30) | 3.73 | 0.43 |
| Last season's net rating | 4.49 | 0.18 |

The player-based scores beat last season's team result by a wide margin. The learned weights beat the phase 1 weights, but only tie equal weights. The bigger lesson is in the weights themselves (chart below): rebounding and box-score defense matter much less than phase 1 assumed, and tracking defense matters about as much as scoring.

![Hand-set vs learned pillar weights](outputs/pillar_weights.png)

**Against DARKO.** Spearman rank correlation with [DARKO](https://www.darko.app)'s DPM (1 = same order):

| Season | Points per game | Phase 1 | Phase 2 |
|---|---|---|---|
| 2021-22 | 0.42 | 0.51 | 0.50 |
| 2022-23 | 0.47 | 0.57 | 0.60 |
| 2023-24 | 0.48 | 0.56 | 0.57 |
| 2024-25 | 0.45 | 0.54 | 0.57 |
| 2025-26 | 0.44 | 0.45 | 0.49 |

Phase 2 agrees with DARKO more than phase 1 in four of the five seasons checked (in 2021-22 the two are within 0.01), and both beat points per game.

## How to run

Requires Python 3.10+.

```
py -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python run_all.py
```

The first run downloads about 545 tables from stats.nba.com plus three salary files from GitHub (about 25 minutes, sleeping between calls to respect the API; most are on/off splits, one per team per season). An interrupted run resumes where it stopped. Later runs read the cache and refresh the current season at most every 12 hours. The playoff simulator needs no new downloads; it takes about 20 seconds.

To run the DARKO benchmark, download season CSVs from [darko.app](https://www.darko.app) (season dropdown, then Download CSV) and save them as `data/external/darko_<season>.csv`, for example `darko_2025-26.csv`. Without them, the benchmark step is skipped. stats.nba.com blocks most cloud servers, so run it from a home connection.

## Use it yourself

The findings above are one run of the model. You can also grade your own players, real or made up, against any season from 2013-14 on, or rerun the whole pipeline when a new season starts.

### Start without downloading anything

The cleaned tables in `data/processed/` are in the repo, so the scoring steps run on a fresh clone without touching stats.nba.com:

```
python -m src.features
python -m src.roles
python -m src.shrink
python -m src.weights
python -m src.model
python -m src.sense_check 2024-25
```

These rebuild the pillars, roles, shrinkage, learned weights and every `outputs/leaderboard_<season>.csv` from the committed data (they reproduce the published scores exactly), and `sense_check` prints any season's top 15, most underrated and most overrated players. The data stops where this repo was last updated (about 27 games into 2026-27). Contract value, archetypes, projections and the simulator also read the raw downloads in `data/raw/`, which aren't committed, so they need one full `python run_all.py` first.

### Score your own players

`src/score_player.py` measures any player you describe against one season's regulars, with the same formulas, roles, shrinkage and weights the pipeline uses on real players. Use it for a player outside the data (a rookie mid-season, a player who missed the minutes floor), a made-up player, or a real player with one number changed to see what it's worth.

Put one row per player in a CSV, like [examples/my_players.csv](examples/my_players.csv), and run:

```
python -m src.score_player examples/my_players.csv --season 2025-26
```

```
  PLAYER_NAME  SEASON            ROLE  TOTAL_MIN  VALUE  RANK_AMONG_REGULARS  REGULARS  PERCENTILE  RESIDUAL      LABEL  pillar_a  pillar_b  pillar_c  pillar_d NOTE
Scoring guard 2025-26 Primary creator       2400   1.62                   24       379       93.93      0.21                 1.31      1.33     -0.53     -0.08
 3-and-D wing 2025-26 Spot-up shooter       2100   0.04                  166       379       56.46      0.10                -0.07     -0.43      0.00      0.59
Backup centre 2025-26         Rim big        650   0.65                  102       379       73.35      1.09 Underrated      0.97     -1.28      1.38      0.70
```

The table is also saved to `outputs/my_players_scored.csv` (ignored by Git). The same three players measured against 2016-17 (`--season 2016-17`) rank 17th, 67th and 64th, because each season is its own ruler: the same shooting stands out more against 2016-17's league, which shot worse (54.7% true shooting among regulars, against 57.9% in 2025-26).

**Inputs.** Rates are fractions (61.5% is `0.615`), except `TOV_PCT`, which is turnovers per 100 plays (`11.0`). The script stops with a message if a column is missing or a rate looks like a percentage. Every number is on [nba.com/stats](https://www.nba.com/stats/players) for real NBA players.

| Column | What it is | Where on nba.com/stats |
|---|---|---|
| `TOTAL_MIN` | minutes this season (sets how far the player is pulled toward his role's average) | Traditional: MIN × GP |
| `TS_PCT`, `USG_PCT`, `AST_PCT` | true shooting %, usage %, assist % | Advanced |
| `TOV_PCT` | turnovers per 100 plays | Advanced: TO Ratio |
| `OREB_PCT`, `DREB_PCT`, `REB_PCT` | offensive, defensive and total rebound % | Advanced |
| `STL_100`, `BLK_100` | steals and blocks per 100 possessions | Traditional, Per 100 Possessions |
| `FG3A_RATE` | 3PA ÷ FGA | Traditional |
| `PAINT_PTS_SHARE` | share of points scored in the paint | Scoring: %PTS Paint |
| *Optional:* `PLAYER_NAME`, `PPG` | a label, and points per game for the hype check (blank = no Underrated/Overrated label) | Traditional |
| *Optional:* `UAST_SHARE` | share of made shots that were unassisted (blank = average) | Scoring: %FGM UAST |
| *Optional:* `DFG_DIFF` | opponents' usual FG% minus their FG% against him, as a fraction (positive = good), ideally averaged over two seasons | Defense dashboard: DIFF%, sign flipped (-3.4 becomes `0.034`) |
| *Optional:* `CONTESTS_36`, `DEFLECTIONS_36` | contested shots and deflections per 36 minutes | Hustle |
| *Optional:* `ONOFF_DEF` | team defensive rating with him off minus on (positive = good) | a team's On/Off Court page |

Leave any defense column blank if you don't have it: the defense pillar averages whichever parts you give, and with none it starts at league average before shrinkage pulls it to his role's average.

**Reading the result.** `VALUE` is on the leaderboard's scale: 0 is an average regular, 1 is one standard deviation better, 2 or more is All-NBA tier. `RANK_AMONG_REGULARS` is where he would slot into that season's leaderboard of `REGULARS` players, and `ROLE` is the role cluster his style puts him in. `NOTE` warns when he is under the season's minutes floor (he would be mostly his role's average) or under 100 minutes (the model never scores that few).

**What-ifs from Python.** Start from a real player's row and change one number. Each real row already has every input column:

```python
import pandas as pd
from src.score_player import score_players

f = pd.read_parquet("data/processed/player_features.parquet")
me = f[(f["SEASON"] == "2025-26") & (f["PLAYER_NAME"] == "Toumani Camara")]
better = me.assign(PLAYER_NAME="Camara, +3 pts TS%", TS_PCT=me["TS_PCT"] + 0.03)
out = score_players(pd.concat([me, better]), season="2025-26")
print(out[["PLAYER_NAME", "VALUE", "RANK_AMONG_REGULARS", "pillar_a"]].round(2).to_string(index=False))
```

```
       PLAYER_NAME  VALUE  RANK_AMONG_REGULARS  pillar_a
    Toumani Camara  -1.24                  348     -0.48
Camara, +3 pts TS%  -0.90                  302     -0.03
```

Fed a real player's own row from a completed season, `score_players` returns exactly his leaderboard value and rank (checked on every regular in 2013-14, 2016-17 and 2025-26).

**What it doesn't do.** It grades one season; it doesn't project next season (that needs draft position and the previous season, see phase 5) or price a contract. In the in-progress season, real players are blended with their own last season, but a player you describe has no last season here, so he is blended with his role's average instead. It compares against NBA regulars only: G League, college or overseas numbers come from weaker competition and will look better than they are.

### Run it on other seasons

Every season from 2013-14 to the current one is already graded: open `outputs/leaderboard_<season>.csv`, or run `python -m src.sense_check <season>`. To change the seasons the pipeline covers, edit [src/config.py](src/config.py) and run `python run_all.py`, which downloads only what's missing.

- **Fewer seasons:** raise `FIRST_SEASON_START` (for example `2018` for 2018-19 on). It can't go below `2013`: tracking defense starts in 2013-14, and the download stops when a table comes back empty. Hustle stats start in 2015-16, and earlier seasons simply use the other defense parts.
- **The last season is always treated as in progress.** The season set by `CURRENT_SEASON_START` is refreshed every 12 hours, blended with each player's previous season and left out of everything learned from complete seasons (weights, shrinkage, contracts, projections). Setting it to a finished season works, but that season is then scored as if it were unfinished.
- **When a new season starts** (2027-28, say):
  1. Set `CURRENT_SEASON_START = 2027`.
  2. Add the new season to `SALARY_CAP` and `MIN_SALARY_2YR` (from the NBA's yearly cap announcement); the contract step fails without them.
  3. Change `"2025-26"` to `"2026-27"` in `CHART_SEASONS` and `CONTRACT_CHART_SEASONS` so the charts show the last full season.
  4. Delete the old current season's raw files so they're downloaded again complete: past seasons are never refreshed, so a mid-season copy would stay frozen. In PowerShell: `Remove-Item data\raw\*_2026-27.parquet, data\raw\onoff\onoff_2026-27_*.parquet`
  5. After each June draft, delete `data/raw/draft_history.parquet` so the new rookies get draft positions.
  6. Run `python run_all.py`. It downloads about 80 tables: the finished season again, complete, and the new one.

### Bring your own DARKO or salary data

Neither is in this repo: DARKO's files and the salary files belong to their authors.

- **DARKO (optional):** download each season from [darko.app](https://www.darko.app) (season dropdown, then Download CSV) and save it as `data/external/darko_<season>.csv`. The benchmark finds a player id column (`nba_id`, `player_id`) or a name column (`player_name`, `player`, `name`) and a rating column (`dpm`, `x_dpm`, `tot_dpm`). Any other public rating saved in that shape, with its rating column renamed `dpm`, is benchmarked the same way. Without these files the step is skipped.
- **Salaries:** `run_all.py` downloads three files from [gabriel1200/site_Data](https://github.com/gabriel1200/site_Data) into `data/external/salaries/` and refreshes them weekly. To use your own, save files with the same names and columns there (`nba_payroll_history.csv`: `season_end`, `spotrac_id`, `player`, `team`, `cap_hit`, `type`, `section`; `nba_salaries.csv`: `spotrac_id`, `nba_id`, `Player`, `Team` and one column per season such as `2026-27`; `sal_crosswalk.csv`: `spotrac_id`, `nba_id`), and set `SALARY_REFRESH_DAYS` to a large number so they aren't overwritten. Players are matched by id where the files have one and by name otherwise.

### Reading the outputs

| File | One row per | Key columns |
|---|---|---|
| `leaderboard_<season>.csv` | regular | `VALUE` (0 = average regular, 2+ = All-NBA tier), `RESIDUAL` (value above what his scoring predicts), `LABEL`, `RANK_P1` (rank under phase 1), the four pillars and their inputs |
| `contract_value.csv` | player-season with a salary | `CAP_PCT` (salary, % of cap), `CONTRACT` (rookie scale, minimum, two-way, veteran), `VALUE_ADDED`, `FAIR_PCT`, `SURPLUS_PCT` (fair pay minus salary), `SURPLUS_M_NOW` (surplus in millions at this season's cap) |
| `contenders_<season>.csv` | team | `P_CONF_FINALS` (phase 4 chance), `NEAREST_ARCHETYPE`, its two best players and the roster-build features as z-scores |
| `projections_<season>.csv` | regular | `PRED_CHANGE`, `PROJECTED_VALUE`, `CHANCE_IMPROVE` and `CHANCE_DECLINE` (by 0.5 or more) |
| `title_odds_<season>.csv` | team | `PROJ_W`, `STRENGTH` (net rating points), `P_PLAYOFFS` through `P_TITLE` |

Every score is relative to its own season, so compare ranks or percentiles across seasons, not raw values.

### Caveats when you reuse it

- **Minutes matter.** Leaderboards list players above 500 minutes (scaled down for short seasons and the season in progress: about 180 minutes 30 games in). Below that a player is mostly his role's average, and below 100 minutes he isn't scored. Early in a season, every score leans on last season.
- **The known blind spots travel with it:** low-usage 3-and-D players rate too low, and bench playmakers too high (see Limits). The made-up 3-and-D wing above lands near average for that reason.
- **The weights were learned from 360 team-seasons (2014-15 to 2025-26).** Rerunning with fewer seasons relearns them from less data, so expect them to move.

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
7. **Learned weights:** ridge regression of next-season team net rating on minutes-weighted roster averages of the four pillars, validated by leaving one season out. Result: A 32%, B 28%, C 9%, D 31%.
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

11. **Improve or decline (phase 5):**
   - **Pairs:** every player who was above the minutes floor in season t and in season t+1 (3,458 pairs). The target is the change in value score. Value scores for every season use the same ruler as the leaderboards.
   - **Inputs, all known at the end of season t:** age, years since the draft and draft pick (from `DraftHistory`; undrafted players count from their first season in the data), value score, last season's value and the trend between them, **raw gap** (the value score from unshrunk pillars minus the shrunk one: how hard shrinkage pulled), minutes per game, share of games played, the four pillars, usage %, true shooting %, assist %, rebound %, three-point rate and role.
   - **Models:** no change; regression to the mean (change = a + b × value); age curve (a spline in age, value and last season's trend, ridge regression); and the full model, `HistGradientBoostingRegressor` with settings fixed in [src/config.py](src/config.py) before testing.
   - **Test:** leave one target season out, as in phases 2 and 4. Inputs ranked by permutation importance (how much worse the full model gets on unseen seasons when one input is shuffled).
   - **Chances:** a player's chance of improving by 0.5+ = the share of the model's own out-of-sample misses that, added to his prediction, land at +0.5 or more. This uses the real spread of misses instead of assuming a bell curve.
   - **Projections:** the model with the lowest unseen-season error (the full model) is trained on every pair before the projected season. 2026-27 is projected from 2025-26 (a check), and 2027-28 from 2026-27 so far.

12. **Playoff simulator (phase 6):**
   - **Games:** every playoff game since 2013-14 from the phase 4 game logs, one row per game from the home team's side. Margins are converted to points per 100 possessions (possessions ≈ FGA + 0.44 × FTA − offensive rebounds + turnovers). The 2019-20 bubble games count as neutral-court games.
   - **Roster rating:** the minutes-weighted average value score of each team's top 8 (phase 4's rotation), turned into net rating points by a straight line fit on completed seasons.
   - **Strength:** `(games × net rating + k × roster rating) / (games + k)`, with k = σ²(one game) / σ²(true strength around the roster rating). σ(one game) is the spread of playoff game margins around what the two teams' net ratings expected. σ(true strength) is the spread of net rating around the roster rating, minus the part that is a season's own game-to-game luck. The same two numbers give how unsure each strength still is.
   - **Game model:** logistic regression without an intercept on home court (1, or 0 in the bubble) and the strength gap, plus phase 4 roster-build gaps when they help. Penalty strengths are chosen inside each training set (nested cross-validation), as in phase 4; the input set with the lowest unseen-season log loss is kept.
   - **Series:** a best-of-7 is simulated by playing all 7 games, which picks the same winner as stopping at 4 wins. The exact chance (used to score real series) adds up the binomial chances of winning h of 4 home games and a of 3 away games with h + a ≥ 4.
   - **This season:** each simulation draws every team's true strength around its blended strength, with only the uncertainty beyond a full season's (the game model was fit on full-season strengths, which already carry that much error). The remaining games are won with probability 0.5 + 0.029 × strength (fit on past seasons), seeds 1-6 go straight in, seeds 7-10 play the play-in, and the bracket runs 1-8, 4-5, 3-6, 2-7 in each conference. Home court always goes to the better record.
   - **Backtest:** each past season's real round-1 bracket (rebuilt from game ids by following the teams that advanced), simulated with a game model that left that season out.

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
- **Projections only cover players who stay regulars.** About 20% of regulars aren't regulars the next season (injury, a smaller role or out of the league), and the model never sees them. That can make weak players look more likely to bounce back than they are, because some who got worse dropped out. (Counting players with as few as 100 minutes the next season barely changed the results, so most of the bounce-back is real regression to the mean.)
- **Most of next season's change is unpredictable.** The full model explains 20% of it. It can't see injuries, trades, coaching changes or a new role.
- **This season's projections lean on a partial season,** and this season's value scores are blended with last season's, so trends are muted until more games are played.
- **The simulator doesn't know about injuries, trades or schedules.** Strength is fixed for the season, rest-of-season games ignore who the opponent is, and a star who missed the first 27 games barely counts in this season's roster rating.
- **Thirteen brackets is a small test.** The calibration chart uses every team and round, but the title results rest on 13 champions.
- **Salary gaps:** 2013-14 Charlotte is missing from the salary source (it repeats New Orleans' payroll), so those players have no contract value. About 3% of graded player-seasons have no salary match.

## Roadmap

1. **Phase 2, better score (done):** role clusters, tracking and hustle defense, on/off data, shrinkage of small samples, weights learned from team results, and a DARKO benchmark.
2. **Phase 3, contract value (done):** salary as a share of the cap, rookie-scale and minimum tags, value added over replacement, a market curve and surplus per contract.
3. **Phase 4, championship archetypes (done):** three types of conference finalist, a test of whether roster build predicts deep runs, and this season's contenders.
4. **Phase 5, improve or decline (done):** an age curve, four models tested on unseen seasons, a live check on this season and projections for next season.
5. **Phase 6, playoff simulator (done):** team strength from net rating and roster, a playoff game model tested on unseen seasons, 13 back-tested brackets and this season's title odds.

## License

Code is released under the [MIT License](LICENSE). NBA data belongs to the NBA; DARKO data belongs to its author; salary data belongs to its collectors.
