# Methodology

How each part of the model works, where the data comes from, and what it can't do. For how to run it, see [USAGE.md](USAGE.md). Every setting lives in [src/config.py](../src/config.py).

* [Method](#method)
* [The December 2026 upgrade](#the-december-2026-upgrade)
* [Data sources](#data-sources)
* [Limits](#limits)

## Method

1. **Data:** for each season, four versions of `LeagueDashPlayerStats` (per game, per 100 possessions, Advanced and Scoring), plus tracking defense (`LeagueDashPtDefend`), hustle stats (`LeagueHustleStatsPlayer`, from 2015-16), on/off splits (`TeamPlayerOnOffSummary`, one call per team) and team net rating (`LeagueDashTeamStats`). The on/off files also give each player's minutes for each team he played for, saved as `data/processed/player_team_minutes.parquet`.
2. **Who gets scored:** everyone with 100+ minutes is scored, so the team model sees bench players. Leaderboards show players above 500 minutes, scaled down by games played for 2019-20, 2020-21 and the current season.
3. **Outliers and eras:** each stat is clipped at its 1st and 99th percentile and z-scored within a season, using that season's regulars as the reference.
4. **Five pillars:**
   - **A, efficiency for the load:** how far true shooting % sits above a minutes-weighted curve of TS% on usage %, plus half-weight credit for usage.
   - **B, playmaking:** assist % minus half-weight turnover %.
   - **C, rebounding and box-score defense:** offensive and defensive rebound %, steals and blocks per 100 possessions.
   - **D, tracking and hustle defense:** opponents' FG% against him vs their usual FG%, and contests and deflections per 36 minutes. Each part is averaged over two seasons because one season is mostly noise.
   - **E, spacing:** three-pointers made per 100 possessions, with the player's 3P% first pulled toward the season average by 300 phantom attempts (3P% takes hundreds of attempts to settle). A gravity proxy: a shooter defenders must stay attached to helps the offense even when he never touches the ball.
5. **Role clusters:** K-Means (k = 7) on usage %, assist %, three-point rate, rebound %, paint scoring share and minutes per game groups players into seven roles: primary creator, frontcourt hub, starting wing, bench playmaker, spot-up shooter, versatile forward and rim big. Names are given by matching each cluster centre to a prototype in `src/config.py`, one name per cluster.
6. **Shrinkage:** each pillar is blended with its role's average as `(minutes × own + k × role average) / (minutes + k)`. The strength k is chosen per pillar as the value that best predicts the same players' scores the next season: 1,000 minutes for scoring efficiency, 500 for playmaking and defense, 250 for rebounding and spacing. The in-progress season is blended with each player's previous season instead.
7. **Learned weights:** ridge regression of next-season team net rating on minutes-weighted roster averages of the five pillars (each player's previous-season pillars, weighted by the minutes he played *for that team*, so traded players are split between teams), validated by leaving one season out. Result: A 26%, B 21%, C 19%, D 21%, E 14%.
8. **Value and hype check:** the weighted sum is re-scaled to a z-score within season. A line of value on points per game gives each player's expected value from scoring; the residual drives the labels (*Underrated* at +1 or more, *Overrated* at -1 or less for above-average scorers, *All-NBA tier* at value 2 or more).

9. **Contract value:**
   - **Salary** is each player's cap hit as a share of that season's salary cap, so a 2014 salary and a 2026 salary compare.
   - **Contract tags:** *rookie scale* is a first-round pick's first four seasons (from the NBA's draft history; it agrees with Spotrac's own labels on 98% of player-seasons). *Minimum* is a cap hit at or below the two-year minimum salary, which is what every one-year veteran minimum deal counts against the cap. *Two-way* comes from the source's labels. Everything else is *veteran*.
   - **Matching salaries to players:** by the source's own id crosswalk, then by normalized name within a season (accents, punctuation and Jr./III suffixes removed, plus a short alias list), then by team + surname + first initial, then by reusing a match from another season. 97.6% of graded player-seasons get a salary; the rest are gaps in the source (see [Limits](#limits)).
   - **Value added** = (value score − replacement level) × minutes ÷ (games × 48). Replacement level is the median value of minimum-salary players that season: what any team can sign at any time for the least money.
   - **Market curve:** isotonic regression (the best-fitting curve that only goes up) of salary on value added, fit on veteran and minimum contracts from completed seasons. Rookie-scale pay is set by draft slot, so it's left out. Held out one season at a time, it explains 43% of pay differences; the value score alone, ignoring minutes, explains 39%.
   - **Fair pay** is that curve with its bottom moved to the minimum salary, because the market pays even replacement-level veterans about 4.6% of the cap for past seasons. The top stays where the market pays its best players. **Surplus** = fair pay − actual salary. This choice matters: with the bottom left at 4.6%, the average veteran surplus goes from −3.8% to about −1.4% of the cap, and the share of veterans who beat fair pay goes from 28% to 47%.

10. **Championship archetypes:**
    - **Playoff results:** `LeagueGameLog` with season type Playoffs, one call per completed season. A playoff game id holds the round (`0042400315` is round 3, the conference finals), so each team's furthest round and the champion come straight from the game list.
    - **Rotation:** each team's 8 players with the most regular-season minutes for that team, from the on/off files (so a traded player counts only for the minutes he played with each team). Regular season, not playoffs, so every team, including this season's, is described the same way with nothing known only afterwards.
    - **Team features:** best and second-best player's value score, average value of the 6th to 8th best, and minutes-weighted three-point rate, blocks per 100 and defense pillar, plus the minutes share of rim bigs and frontcourt hubs. Each is z-scored within the season across all 30 teams.
    - **Archetypes:** K-Means (k = 3) on the conference finalists, named after looking at the centres.
    - **Test:** logistic regression of reaching the conference finals, left out one season at a time. The penalty strength is chosen inside each training set by another leave-one-season-out loop (nested cross-validation), so the test season never helps choose anything. This season's chances come from whichever model did better on unseen seasons.

11. **Improve or decline:**
    - **Pairs:** every player who was above the minutes floor in season t and in season t+1 (3,458 pairs). The target is the change in value score.
    - **Inputs, all known at the end of season t:** age, years since the draft and draft pick (from `DraftHistory`; undrafted players count from their first season in the data), value score, last season's value and the trend between them, **raw gap** (the value score from unshrunk pillars minus the shrunk one: how hard shrinkage pulled), minutes per game, share of games played, the five pillars, usage %, true shooting %, assist %, rebound %, three-point rate and role.
    - **Models:** no change; regression to the mean (change = a + b × value); age curve (a spline in age, value and last season's trend, ridge regression); and the full model, `HistGradientBoostingRegressor` with settings fixed in `src/config.py` before testing.
    - **Test:** leave one target season out. Inputs ranked by permutation importance (how much worse the full model gets on unseen seasons when one input is shuffled).
    - **Chances:** a player's chance of improving by 0.5+ = the share of the model's own out-of-sample misses that, added to his prediction, land at +0.5 or more. This uses the real spread of misses instead of assuming a bell curve.
    - **Projections:** the full model is trained on every pair before the projected season. 2026-27 is projected from 2025-26 (a check), and 2027-28 from 2026-27 so far.

12. **Playoff simulator:**
    - **Games:** every playoff game since 2013-14 from the game logs, one row per game from the home team's side. Margins are converted to points per 100 possessions (possessions ≈ FGA + 0.44 × FTA − offensive rebounds + turnovers). The 2019-20 bubble games count as neutral-court games.
    - **Projected rotation:** each team's top 8 by projected minutes per team game. In the season in progress, a player's rate is `(team games × this season's rate + 33 × last season's rate) / (team games + 33)`; 33 games is the blend that best predicts a player's minutes rate the next season. Finished seasons use the minutes actually played (blending them made the playoff game model worse: a star who missed the end of the season usually missed the playoffs too). A player traded during the season counts only for the team he finished with (this improved the game model's log loss from 0.6344 to 0.6336). Overrides from `data/external/rotation_overrides.csv` replace the projection for named players in the current season.
    - **Roster rating:** the projected-minutes-weighted average value score of that top 8, turned into net rating points by a straight line fit on completed seasons. Star power is the two best players' value scores in the same rotation.
    - **Strength:** `(games × net rating + k × roster rating) / (games + k)`, with k = σ²(one game) / σ²(true strength around the roster rating) ≈ 42 games. σ(one game) is the spread of playoff game margins around what the two teams' net ratings expected. σ(true strength) is the spread of net rating around the roster rating, minus the part that is a season's own game-to-game luck. The same two numbers give how unsure each strength still is.
    - **Game model:** logistic regression without an intercept on home court (1, or 0 in the bubble) and the strength gap, plus roster-build gaps when they help. Penalty strengths are chosen inside each training set (nested cross-validation); the input set with the lowest unseen-season log loss is kept (strength + star power).
    - **Series:** a best-of-7 is simulated by playing all 7 games, which picks the same winner as stopping at 4 wins. The exact chance (used to score real series) adds up the binomial chances of winning h of 4 home games and a of 3 away games with h + a ≥ 4.
    - **This season:** each simulation draws every team's true strength around its blended strength, with only the uncertainty beyond a full season's (the game model was fit on full-season strengths, which already carry that much error). The remaining games are won with probability 0.5 + 0.029 × strength (fit on past seasons), seeds 1-6 go straight in, seeds 7-10 play the play-in, and the bracket runs 1-8, 4-5, 3-6, 2-7 in each conference. Home court always goes to the better record.
    - **Backtest:** each past season's real round-1 bracket (rebuilt from game ids by following the teams that advanced), simulated with a game model that left that season out.

Team net rating is never a player input: it's only the target for learning the weights, one season ahead, so team quality can't leak into a player's score.

## The December 2026 upgrade

Each change was benchmarked on its own before the next one was made, on three out-of-sample measures: next-season team net rating (leave one season out), Spearman rank correlation with DARKO on 2021-22 to 2025-26, and the playoff game model's leave-one-season-out log loss. A change was kept only if none of them got worse.

| Step | What changed | Team RMSE / R² | DARKO mean | Game log loss | Kept |
|---|---|---|---|---|---|
| Before | | 3.59 / 0.472 | 0.545 | 0.6351 | |
| 1 | Traded players split by minutes per team in the weights model | 3.54 / 0.488 | 0.547 | 0.6349 | yes |
| 2a | Shrink toward a minutes-adjusted prior (role + minutes per game regression) instead of the plain role average | 3.53 / 0.491 | 0.546 | | no: DARKO flat, T.J. McConnell still 6th |
| 2b | Minutes per game as a sixth clustering input, 7 roles | 3.45 / 0.514 | 0.565 | | yes: McConnell 6th → 15th |
| | (same, MPG weighted 0.5 or 0.7) | 3.50-3.54 | 0.553-0.559 | | no: McConnell stayed 5th to 15th with smaller gains |
| | (same, full weight but 6 roles) | 3.45 / 0.514 | 0.559 | | no: lower DARKO, and the six clusters no longer matched their names |
| 3a | Spacing pillar E (shrunk threes made per 100) | 3.35 / 0.541 | 0.594 | | yes |
| | (spacing added inside pillar A instead, or 3P% above 30% instead of made threes) | 3.34-3.37 | 0.594-0.600 | | similar; kept as its own pillar so its weight is learned |
| | (usage credit in pillar A cut to 0.25 or 0) | 3.36-3.39 | 0.602-0.603 | | no: team R² fell |
| 3b | No self-creation credit in pillar A | 3.34 / 0.543 | 0.609 | | yes |
| 3c | No on/off part in pillar D | 3.32 / 0.549 | 0.611 | 0.6344 | yes: McConnell → 55th |
| 4 | Simulator: traded-away players dropped from rotations; in-season minutes blend; overrides file | 3.32 / 0.549 | 0.611 | 0.6336 | yes |

Rank correlation with DARKO, season by season:

| DARKO Spearman by season | Points per game | Before upgrade | Now |
|---|---|---|---|
| 2021-22 | 0.42 | 0.50 | **0.56** |
| 2022-23 | 0.47 | 0.60 | **0.66** |
| 2023-24 | 0.48 | 0.57 | **0.63** |
| 2024-25 | 0.45 | 0.57 | **0.63** |
| 2025-26 | 0.44 | 0.49 | **0.57** |

Simulator backtest over the upgrade: title log loss 1.689 → 1.587 and every-round Brier 0.1055 → 0.1022.

Because DARKO agreement and the other two measures decided which changes were kept, the final numbers on them are probably slightly flattering. They are not a fully independent test.

Why the spacing pillar helped so much: the old pillars rewarded high usage (A), assists (B) and defense measured mostly by contests (D), so a low-usage shooter's main contribution was invisible. Once spacing counts, the team model gives it 14% of the weight on its own, and both measures improve together. Self-creation and on/off defense were removed because, with spacing in, each one made both measures worse: self-creation double-counted usage and docked catch-and-shoot players for being assisted, and on/off defense mostly measures the lineups a player shares.

Why minutes in the roles and not a minutes-adjusted prior: shrinkage's prior is chosen by how well it predicts the same players next season. A bench playmaker's per-minute numbers are genuinely stable from year to year (McConnell's playmaking rate is elite every season), so a prior that knows his minutes barely helps that test. Putting minutes into the roles changes *who he is compared with*, which also changes what the team model and DARKO see.

## Data sources

- **[stats.nba.com](https://www.nba.com/stats)** via the [nba_api](https://github.com/swar/nba_api) package: all player and team statistics. Downloads are cached in `data/raw/` and not committed.
- **Salaries:** the public [gabriel1200/site_Data](https://github.com/gabriel1200/site_Data) repository, which collects team payrolls and current contracts from [Spotrac](https://www.spotrac.com/nba/). The files are downloaded to `data/external/salaries/` and not committed; the repo publishes only salary as % of the cap and its own results. Salary cap figures are from the NBA's yearly announcements ([2026-27](https://pr.nba.com/2026-27-salary-cap/)); minimum salaries from [SalarySwish](https://www.salaryswish.com/minimum-salary-faq).
- **Draft history:** `DraftHistory` from stats.nba.com, for rookie-scale tags.
- **[DARKO](https://www.darko.app)**, by Kostya Medvedovsky: the benchmark the score is compared with, also used to choose between model versions. DARKO's files were downloaded by hand, are used locally only and are not redistributed here; only summary results (rank correlations) are published.

## Limits

- **Low-usage defensive wings are still underrated, though less.** Spacing moved Toumani Camara from 348th to 251st and Aaron Nesmith from 340th to 261st, but DARKO ranks them around 85th to 100th. Stoppers who don't shoot much (Herbert Jones 334th, Luguentz Dort 351st, Josh Okogie) are furthest off: tracking data says how opponents shoot near a player, not who he was assigned to guard.
- **Young high-usage players on weak teams are overrated** compared with DARKO (Keyonte George, Isaiah Collier).
- **Bench playmakers are mostly fixed, low-minute bigs less so.** T.J. McConnell now ranks 55th, but Paul Reed is 11th on 904 minutes.
- **The learned weights tie equal weights** (R² 0.549 vs 0.548), so the exact numbers aren't precise. Rebounding gaining weight since spacing was added (9% → 19%) shows how much the weights depend on which pillars exist.
- **Role clusters are sensitive.** K-Means can move about 1% of players to a neighbouring role when the data changes slightly, which moves their shrinkage prior.
- **Contract value is one season at a time.** A long deal that is bad today may have been fair when signed, and the model doesn't price future years, injury risk or what a player means to ticket sales.
- **The max salary hides star value.** Fair pay is learned from real salaries, which stop at the max, so the best players can look fairly paid or even overpaid when the open market would pay them far more.
- **Archetypes rest on 52 teams.** Three groups from 52 teams is a description with wide error bars, and the groups overlap (silhouette 0.18, stability 0.80).
- **The archetype model's rotations don't use the simulator's injury fix.** Its 2026-27 conference-finals chances still rank teams by minutes already played.
- **Projections only cover players who stay regulars.** About 20% of regulars aren't regulars the next season (injury, a smaller role or out of the league), and the model never sees them. That can make weak players look more likely to bounce back than they are.
- **Most of next season's change is unpredictable.** The full model explains 20% of it. It can't see injuries, trades, coaching changes or a new role.
- **This season's projections lean on a partial season,** and this season's value scores are blended with last season's, so trends are muted until more games are played.
- **The simulator doesn't know schedules or future trades.** Rest-of-season games ignore who the opponent is (the schedule isn't pulled yet), and an injury is reflected only through the minutes blend (which assumes a player returns to last season's role) or a manual override. The blend can also pull a player who missed time *last* season below his current role.
- **Thirteen brackets is a small test.** The calibration chart uses every team and round, but the title results rest on 13 champions.
- **Salary gaps:** 2.4% of graded player-seasons (121) have no salary. An audit in December 2026 found no name mismatches among them (no unmatched player had a close name in the unused salary rows of his season). They are gaps in the source: 12 are the 2013-14 Charlotte payroll (the source repeats New Orleans'), 55 appear only as another team's dead money (waived, then signed elsewhere, usually for the minimum), and 54 aren't listed at all (mostly two-way and 10-day deals).
