# NBA Player Value Model

A personal project I built because I wanted to know what NBA players are really worth, beyond how many points they score. I grade every regular from 2013–14 to 2026–27 with one value score, then use it to ask who is underpaid, how contenders are built, who might improve next season and who could win the title.

> **What I found**
> * **2025–26 top players:** Nikola Jokić is #1 and Victor Wembanyama #2. Luka Dončić and Shai Gilgeous-Alexander are just behind.
> * **Contracts:** Minimum deals are the best bargains: 87% of them beat what I estimate as fair pay. Veteran deals usually cost more than that season's play was worth, but how much more depends on how you define fair pay.
> * **Contenders:** Teams built around two stars won the title most often (5 of 13 that reached the conference finals), but that's too few teams to be sure.
> * **2026–27 title odds (~27 games in):** Boston (29%) and San Antonio (28%) are nearly level, followed by the Lakers (17%).

---

## Contents

* [Quickstart](#quickstart)
* [How the Score Works](#how-the-score-works)
* [Player Value (2025–26)](#player-value-202526)
* [Contract Value](#contract-value)
* [Championship Archetypes](#championship-archetypes)
* [Next-Season Projections](#next-season-projections)
* [Playoff Simulator (2026–27)](#playoff-simulator-202627)
* [Validation & Limits](#validation--limits)
* **Deep Dives:** [Full Usage & Custom Scoring (`docs/USAGE.md`)](docs/USAGE.md) · [Methodology (`docs/METHODOLOGY.md`)](docs/METHODOLOGY.md)

---

## How the Score Works

Each player gets a grade in five areas, which I call **pillars**:

| Pillar | What it asks | Weight (rounded) |
|---|---|---|
| A. Scoring efficiency | Does he score efficiently for how much of the offense he carries? | 26% |
| B. Playmaking | Does he set up teammates without turning the ball over? | 21% |
| C. Rebounding | Does he win rebounds, and get steals and blocks? | 19% |
| D. Defense | Do opponents shoot worse against him, and does he contest and deflect shots and passes? | 21% |
| E. Spacing | Does he make enough threes that defenders have to stay close? | 14% |

The weighted total is the **value score**. Zero is an average regular that season, +1 is clearly above average, and +2 or more is star level.

- **Where the weights come from:** I let the data pick them, by checking which pillars best predict a team's results the next season. It turned out that weighting all five equally predicts almost exactly as well (R² 0.548 against 0.549), so don't read much into the exact percentages.
- **Shrinkage:** a player with few minutes can look great or terrible by luck, so I pull his numbers toward the average for players in a similar role. The fewer the minutes, the stronger the pull.
- **DARKO:** a respected public NBA player rating that I compare my rankings with.

The full version is in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

![Hand-set vs learned pillar weights](outputs/pillar_weights.png)

---

## Quickstart

Requires **Python 3.10+**.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 1. Reproduce the leaderboards (no downloads, ~10 seconds)
The cleaned tables in `data/processed/` are committed to the repo, so you can rebuild the pillars, roles, shrinkage, learned weights, and every `outputs/leaderboard_<season>.csv` immediately:

```bash
python -m src.features
python -m src.roles
python -m src.shrink
python -m src.weights
python -m src.model
python -m src.sense_check 2024-25
```

### 2. Score a custom or hypothetical player
Drop one row per player into a CSV (see `examples/my_players.csv`) and grade them against any season's regulars:

```bash
python -m src.score_player examples/my_players.csv --season 2025-26
```

### 3. Rebuild everything from scratch (including contracts & simulator)
To refresh the raw `stats.nba.com` cache and rerun contracts, archetypes, projections, and the playoff simulator:

```bash
python run_all.py
```
*(First run downloads ~545 tables and takes ~25 minutes to respect API rate limits; later runs use the local cache and take about a minute and a half. Note: `stats.nba.com` blocks most cloud IPs, so run locally.)*

`python run_all.py --help` lists the season tools: `--new-season 2027-28` rolls the project over to a new season in one step, `--refresh-season 2026-27` re-downloads one season, `--refresh-draft` picks up a new draft class, and `--offline` rebuilds from the cache without touching the network. Run the tests with `pytest` (offline, a few seconds). Details are in [docs/USAGE.md](docs/USAGE.md).

---

## Player Value (2025–26)

![Value vs points per game, 2025-26](outputs/value_vs_ppg_2025-26.png)

Each dot is a player with enough minutes. The black line is the value you would expect from a player's scoring alone; green dots sit well above it (underrated by points), red dots well below it (overrated by points). Blue dots have a value score of 2 or more. The chart calls them "All-NBA tier", but that's only a score cutoff: Paul Reed makes it on 904 minutes.

**Top 10 by value:** Nikola Jokić, Victor Wembanyama, Luka Dončić, Shai Gilgeous-Alexander, Kawhi Leonard, Jamal Murray, Cade Cunningham, Tyrese Maxey, Stephen Curry, LaMelo Ball.

- **Jokić edges the guards.** He and Gilgeous-Alexander are level on scoring efficiency for their load and on playmaking; Jokić's rebounding puts him ahead. The new spacing pillar lifts high-volume three-point shooters such as Dončić, Curry and Murray, and gives Gilgeous-Alexander (few threes) nothing, so he slips from 1st to 4th.
- **Wembanyama is 2nd** because the tracking-defense pillar sees what box scores miss (opponents shoot far worse than usual against him), and he adds spacing for a 7-footer.
- **T.J. McConnell fell from 6th to 55th.** He used to share a role with 35-minute star creators, so shrinkage pulled his 963 minutes toward *their* average. Playing time is now part of how roles are formed, so he is compared with other bench playmakers.
- **Backup centres are mostly fixed.** Goga Bitadze ranks 42nd and Day'Ron Sharpe 57th. Paul Reed (11th, 904 minutes) is the exception: his tracking defense and rebounding are both elite per minute.

**Most underrated among regular rotation players (1,500+ minutes):** Donovan Clingan (POR, 12.1 PPG), Cam Spencer (MEM, 11.1), Jalen Suggs (ORL, 13.8) and Neemias Queta (BOS, 10.2), whose rebounding, defense, playmaking or finishing are worth far more than their scoring suggests.

**Most overrated by scoring (above-average scorers):** Bennedict Mathurin, Dillon Brooks, Shaedon Sharpe, Jaylen Brown and P.J. Washington score more than their efficiency, playmaking, spacing and measured defense support. Toumani Camara and Aaron Nesmith are off this list now that spacing counts.

The 2026-27 leaderboard is in [outputs/](outputs/). About 27 games in, each player's numbers are blended with last season's until enough minutes build up.

## Contract Value

![Value added vs salary, 2025-26](outputs/value_vs_pay_2025-26.png)

Each dot is a graded player, placed by salary (% of the cap) and **value added**: his value score above a minimum-salary player, times the share of the season he was on the court. The black line is **fair pay** for that much value. Dots left of the line are bargains; dots right of it cost more than they gave.

- **Veterans usually cost more than they gave that season, but the size depends on my definition of fair pay.** I assume a replacement-level player is worth only a minimum salary, because any team can sign one for that. Across 13 completed seasons, veteran contracts then cost about 4% of the cap more than they were worth, and 28% beat fair pay. Teams actually pay replacement-level players about 4.6% of the cap. Measured against that, the gap shrinks to about 1.4%, and 47% beat fair pay.
- **Minimum deals are the best bargains.** 87% of them beat fair pay.
- **Rookie deals are a coin flip that pays off big.** 61% of rookie-scale players play above replacement level, and 79% of those are bargains. In 2025-26, Victor Wembanyama, Donovan Clingan and Jalen Duren were each worth 13 to 17% of the cap more than they were paid.
- **Best veteran deals in 2025-26:** Ryan Rollins (MIL) gave the value of a 22%-of-cap player for 2.6%. Cam Spencer (MEM), Neemias Queta (BOS) and Sandro Mamukelashvili (TOR) were close behind.
- **Worst deals are mostly injuries.** Anthony Davis, Jayson Tatum and Joel Embiid played well when healthy, but max salaries for 500 to 1,200 minutes can't pay off. Zach LaVine and Khris Middleton are the exceptions: they played most of the season at or below replacement level.
- **Stars hit a ceiling.** The max caps what anyone can earn, so the model can't show how much more than the max a Jokić is worth.

![Average surplus by contract type](outputs/surplus_by_contract_type.png)

Every player-season, with salary, tag, fair pay and surplus, is in [outputs/contract_value.csv](outputs/contract_value.csv). Surplus in millions is shown at the 2026-27 cap so seasons compare.

## Championship Archetypes

![Three ways conference finalists were built](outputs/archetype_profiles.png)

Each team-season is described by its **rotation**, the 8 players with the most regular-season minutes for that team: its best and second-best player's value score, its depth (the 6th to 8th best), its three-point rate, rim protection, defense, and the share of minutes played by big men. Every number is compared with the other teams that season. K-Means then groups the 52 conference finalists from 2013-14 to 2025-26 into three types:

| Archetype | What it looks like | Examples | Finalists | Made the Finals | Titles |
|---|---|---|---|---|---|
| **Two-star core** | Two stars (both about 2 standard deviations above an average team's), elite defense, few minutes for big men | Warriors 2015-18, 2014 Heat, 2025 Thunder | 13 | 8 | 5 |
| **Deep two-way** | No standout star, but the deepest bench and strong defense | 2014 Spurs, 2019 Raptors, 2021 Bucks, 2024 Celtics | 16 | 7 | 5 |
| **One star and shooters** | One star, threes around him, below-average defense and rim protection | LeBron's Cavaliers, 2023 Nuggets, 2026 Knicks | 23 | 11 | 3 |

- **Two stars win titles at the best rate:** 5 of 13 two-star finalists won it all, against 8 of the other 39. With this few teams the gap is suggestive, not proven (Fisher's exact test, p = 0.18).
- **Stars, not depth, separate the Finals teams from the conference finals losers.** Teams that reached the Finals had a best player 1.26 standard deviations above an average team's, against 0.78 for teams that lost a round earlier. Their depth was about the same (0.49 vs 0.37).
- **The types blur into each other.** The silhouette score is 0.18 (under 0.25 means weak groups), so these are three corners of a continuum rather than clean boxes. Re-clustering random 80% samples puts the same teams together 80% of the time.

**Does roster build predict a deep run?** Trained on all seasons but one and tested on the season it never saw:

| Predicting conference finalists, unseen seasons | Log loss (lower is better) | AUC | Real finalists among each season's top 4 |
|---|---|---|---|
| Base rate, no model | 0.393 | 0.50 | 0.5 |
| Net rating only | 0.264 | 0.889 | 2.15 |
| Roster build only | 0.299 | 0.829 | 1.85 |
| Net rating + roster build | **0.258** | **0.895** | 2.00 |

Adding roster build to net rating improves the probabilities only slightly; the best player's score (and, negatively, minutes to big men) is the one part that adds much. **The archetypes mostly describe contenders rather than predict them.**

![Contender chances, 2026-27 so far](outputs/contenders_2026-27.png)

**This season so far:** San Antonio (77%), Boston (72%) and the Lakers (58%) have the best chance of reaching the conference finals, then Houston (40%). The full table is in [outputs/contenders_2026-27.csv](outputs/contenders_2026-27.csv) and every finalist's archetype is in [outputs/finalist_archetypes.csv](outputs/finalist_archetypes.csv).

## Next-Season Projections

![Projected risers and fallers for 2027-28](outputs/projections_2027-28.png)

For every player who was a regular two seasons in a row, the model learns how much his value score changed from one season to the next, using only what was known at the end of the first season (age, career stage, draft pick, value, trend, minutes, the pillars, role). "Improved" means up 0.5 or more (about 1 regular in 5); "declined" means down 0.5 or more.

![Average change in value by age](outputs/age_curve.png)

- **Age is the clearest pattern.** Players aged 19 to 21 gain about 0.35 to 0.4 a season. Gains fade to near zero by 23, small declines start at 26, players in their 30s lose about 0.2 a season, and at 37+ the drop is about 0.4.
- **Good seasons drift back toward average** (regression to the mean). This season's value is the single most useful input, then last season's trend and age.

| Predicting next season's change, unseen seasons | RMSE | R² | Risers (AUC) | Fallers (AUC) | Top-25 risers that rose 0.5+ | Top-25 fallers that fell 0.5+ |
|---|---|---|---|---|---|---|
| No change | 0.651 | 0 | 0.50 | 0.50 | 23% (chance) | 20% (chance) |
| Regression to the mean | 0.619 | 0.10 | 0.67 | 0.65 | 48% | 32% |
| Age curve + regression to the mean | 0.590 | 0.18 | 0.71 | 0.71 | 44% | 51% |
| **Full model** (gradient boosting) | **0.583** | **0.20** | **0.73** | **0.72** | **53%** | **51%** |

![Model comparison](outputs/trajectory_models.png)

**About 80% of next season's change can't be predicted from this season's numbers** (injuries, trades, new roles, luck), but the predictions are well calibrated: the fifth of players rated most likely to rise gained 0.41 on average (predicted 0.44), and the fifth most likely to fall lost 0.40 (predicted 0.45).

**2027-28, from 2026-27 so far:** among players at or above average, the likeliest risers are young lottery picks (Derik Queen, Darryn Peterson, VJ Edgecombe, Darius Acuff Jr., Dylan Harper). The likeliest fallers are older players or breakouts the model expects to fade: Stephen Curry (38, a 79% chance of dropping 0.5+), Isaiah Joe, Brook Lopez, Jusuf Nurkić, Alex Caruso, Cam Spencer and Paul George. Every projection is in [outputs/projections_2027-28.csv](outputs/projections_2027-28.csv). A live check of last season's projections against 2026-27 so far: rank correlation 0.19 over 283 players, and 18 of the 25 projected fallers are down.

## Playoff Simulator (2026–27)

![2026-27 title odds](outputs/title_odds_2026-27.png)

The simulator plays out the rest of the regular season, the play-in and the playoffs 10,000 times, game by game.

1. **Team strength** blends a team's net rating so far with a **roster rating** (the projected-minutes-weighted value of its top 8, in net rating points): `strength = (games × net rating + k × roster rating) / (games + k)`, with k = 42 games, derived from two measured spreads (one game's noise, and how far true strength sits from the roster rating).
2. **Rotations account for injuries.** In the season in progress, each player's minutes per team game are blended with last season's (worth 33 games, the blend that best predicts a player's next-season minutes), so a star who missed the first weeks still counts. Known injuries or returns can be entered in `data/external/rotation_overrides.csv` (see [docs/USAGE.md](docs/USAGE.md#rotation-overrides)). Traded-away players no longer count for their old team.
3. **A game model** (logistic, fit on 1,089 playoff games) turns the strength gap, home court and star power into a win chance:

| Predicting one playoff game, unseen seasons | Log loss (lower = better) | Right |
|---|---|---|
| Coin flip | 0.693 | 50% |
| Home court only | 0.677 | 59% |
| Roster rating + home court | 0.644 | 63% |
| Net rating + home court | 0.641 | 64% |
| Blend + home court | 0.636 | 66% |
| **Blend + home court + star power** | **0.634** (chosen) | 65% |

**Backtest, 13 past brackets** (game model never saw the season): the champion was the pre-playoff favourite 6 times and got an average title chance of 32% (equal odds: 6%). Title log loss 1.59 against 2.77 for equal odds. The chances are honest: teams given 10-30% to reach a round made it 22% of the time, and teams given 70-90% made it 82% of the time; the weakest range is 50-70% (made it 53%).

![Backtest of the simulator](outputs/playoff_backtest.png)

**This season, after about 27 games:** Boston (29%) and San Antonio (28%) lead, then the Lakers (17%), Houston (6%) and Minnesota (5%). Minnesota was a 1% longshot before the rotation fix, because Anthony Edwards (4 games so far) had dropped out of its top 8; with his minutes blended back in, its roster rates +1.3 instead of −0.6. If you expect Edwards back at 35 minutes a game, entering that in `rotation_overrides.csv` lifts Minnesota to 8%. Every team's chances are in [outputs/title_odds_2026-27.csv](outputs/title_odds_2026-27.csv) and the projected rotations in [outputs/rotations_2026-27.csv](outputs/rotations_2026-27.csv).

## Validation & Limits

Every model is trained on all seasons but one and scored on the season it never saw. In December 2026 I tested a round of upgrades one at a time, and they improved how well the score predicts next season's team results (R² 0.472 to 0.549). The step-by-step tables are in [docs/METHODOLOGY.md](docs/METHODOLOGY.md#the-december-2026-upgrade).

My rankings agree with DARKO better than points per game does in all five seasons I checked (average rank correlation 0.61, against 0.45). DARKO isn't a fully independent test, though: I also used it to decide which upgrades to keep, so that number is probably a little flattering.

**Top limits** (full list in [docs/METHODOLOGY.md](docs/METHODOLOGY.md#limits)):

1. **Low-usage defensive wings are still underrated, though less.** Spacing moved Toumani Camara from 348th to 251st and Aaron Nesmith from 340th to 261st, and spot-up shooters and versatile forwards now have 4 players in the 2025-26 top 100 (0 before), but DARKO still ranks them around 85th to 100th. Stoppers with modest shooting (Herbert Jones 334th) are furthest off, because tracking data can't see who a player guards.
2. **The simulator can't see schedules or future trades.** Rest-of-season games ignore opponent strength, and an injury is only reflected through the minutes blend or a manual override.
3. **Contract value is one season at a time,** and the max salary hides how much more than the max a superstar is worth.
4. **Archetypes rest on 52 teams** and overlap heavily (silhouette 0.18).
5. **About 80% of next season's change is unpredictable** from this season's numbers.

## Future Ideas

* Pull the remaining schedule (`ScheduleLeagueV2`) so rest-of-season games use opponent strength.
* Add a matchup-difficulty defense measure (who a player guards) to close the gap on defensive wings.
* Price multi-year contracts by combining contract value with next-season projections.

## Credits and License

Player data from [stats.nba.com](https://www.nba.com/stats) via [nba_api](https://github.com/swar/nba_api). Benchmark: [DARKO](https://www.darko.app) by Kostya Medvedovsky; I used DARKO's files locally to compare rankings and to choose between model versions. They are not redistributed here. Salaries from [gabriel1200/site_Data](https://github.com/gabriel1200/site_Data), collected from Spotrac. Full sources are in [docs/METHODOLOGY.md](docs/METHODOLOGY.md#data-sources).

Code is released under the [MIT License](LICENSE). NBA data belongs to the NBA; DARKO data belongs to its author; salary data belongs to its collectors.
