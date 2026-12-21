# Using the model

How to score your own players, run other seasons, roll over to a new season, plug in your own data, and read every output. For how the model works, see [METHODOLOGY.md](METHODOLOGY.md).

* [Score your own players](#score-your-own-players)
* [Run it on other seasons](#run-it-on-other-seasons)
* [Rotation overrides](#rotation-overrides)
* [Bring your own DARKO or salary data](#bring-your-own-darko-or-salary-data)
* [Reading the outputs](#reading-the-outputs)
* [Caveats when you reuse it](#caveats-when-you-reuse-it)
* [Tests](#tests)

## Score your own players

`src/score_player.py` measures any player you describe against one season's regulars, with the same formulas, roles, shrinkage and weights the pipeline uses on real players. Use it for a player outside the data (a rookie mid-season, a player who missed the minutes floor), a made-up player, or a real player with one number changed to see what it's worth. It needs only the committed files in `data/processed/`.

Put one row per player in a CSV, like [examples/my_players.csv](../examples/my_players.csv), and run:

```
python -m src.score_player examples/my_players.csv --season 2025-26
```

```
  PLAYER_NAME  SEASON            ROLE  TOTAL_MIN  VALUE  RANK_AMONG_REGULARS  REGULARS  PERCENTILE  RESIDUAL      LABEL  pillar_a  pillar_b  pillar_c  pillar_d  pillar_e NOTE
Scoring guard 2025-26 Primary creator       2400   1.71                   17       379       95.78      0.15                 0.96      1.31     -0.53     -0.06      1.22
 3-and-D wing 2025-26   Starting wing       2100   0.80                   83       379       78.36      0.87                 0.32     -0.38      0.02      0.63      1.03
Backup centre 2025-26         Rim big        650   0.52                  114       379       70.18      1.02 Underrated      1.07     -1.32      1.39      0.87     -1.85
```

The table is also saved to `outputs/my_players_scored.csv` (ignored by Git). The same three players measured against 2016-17 (`--season 2016-17`) rank 15th, 34th and 62nd, because each season is its own ruler: the same shooting stands out more against 2016-17's league, which shot worse (54.7% true shooting among regulars, against 57.9% in 2025-26) and took far fewer threes.

**Inputs.** Rates are fractions (61.5% is `0.615`), except `TOV_PCT`, which is turnovers per 100 plays (`11.0`). The script stops with a message naming the problem if a column is missing, a required value is blank, or a rate looks like a percentage. Every number is on [nba.com/stats](https://www.nba.com/stats/players) for real NBA players.

| Column | What it is | Where on nba.com/stats |
|---|---|---|
| `TOTAL_MIN` | minutes this season (sets how far the player is pulled toward his role's average) | Traditional: MIN × GP |
| `MPG` | minutes per game (part of the role: bench creators and star creators are different roles) | Traditional: MIN |
| `TS_PCT`, `USG_PCT`, `AST_PCT` | true shooting %, usage %, assist % | Advanced |
| `TOV_PCT` | turnovers per 100 plays | Advanced: TO Ratio |
| `OREB_PCT`, `DREB_PCT`, `REB_PCT` | offensive, defensive and total rebound % | Advanced |
| `STL_100`, `BLK_100` | steals and blocks per 100 possessions | Traditional, Per 100 Possessions |
| `FG3A_RATE` | 3PA ÷ FGA | Traditional |
| `PAINT_PTS_SHARE` | share of points scored in the paint | Scoring: %PTS Paint |
| `FG3A_100` | three-point attempts per 100 possessions (the spacing pillar) | Traditional, Per 100 Possessions: 3PA |
| `FG3_PCT` | three-point % | Traditional: 3P% |
| *Optional:* `PLAYER_NAME`, `PPG` | a label, and points per game for the hype check (blank = no Underrated/Overrated label) | Traditional |
| *Optional:* `UAST_SHARE` | share of made shots that were unassisted (shown, no longer scored) | Scoring: %FGM UAST |
| *Optional:* `DFG_DIFF` | opponents' usual FG% minus their FG% against him, as a fraction (positive = good), ideally averaged over two seasons | Defense dashboard: DIFF%, sign flipped (-3.4 becomes `0.034`) |
| *Optional:* `CONTESTS_36`, `DEFLECTIONS_36` | contested shots and deflections per 36 minutes | Hustle |

Leave any defense column blank if you don't have it: the defense pillar averages whichever parts you give, and with none it starts at league average before shrinkage pulls it to his role's average. Three-point attempts for the season are estimated from `FG3A_100` and `TOTAL_MIN` (about 100 possessions per 48 minutes) to shrink `FG3_PCT`.

**Reading the result.** `VALUE` is on the leaderboard's scale: 0 is an average regular, 1 is one standard deviation better, 2 or more is All-NBA tier. `RANK_AMONG_REGULARS` is where he would slot into that season's leaderboard of `REGULARS` players, and `ROLE` is the role cluster his style and playing time put him in. `NOTE` warns when he is under the season's minutes floor (he would be mostly his role's average) or under 100 minutes (the model never scores that few).

**What-ifs from Python.** Start from a real player's row and change one number. Each real row already has every input column except `FG3_PCT`:

```python
import pandas as pd
from src.score_player import score_players

f = pd.read_parquet("data/processed/player_features.parquet")
me = f[(f["SEASON"] == "2025-26") & (f["PLAYER_NAME"] == "Toumani Camara")]
me = me.assign(FG3_PCT=me["FG3M_100"] / me["FG3A_100"])
better = me.assign(PLAYER_NAME="Camara, +3 pts 3P%", FG3_PCT=me["FG3_PCT"] + 0.03,
                   FG3M_100=(me["FG3_PCT"] + 0.03) * me["FG3A_100"])
out = score_players(pd.concat([me, better]), season="2025-26")
print(out[["PLAYER_NAME", "VALUE", "RANK_AMONG_REGULARS", "pillar_e"]].round(2).to_string(index=False))
```

```
       PLAYER_NAME  VALUE  RANK_AMONG_REGULARS  pillar_e
    Toumani Camara  -0.51                  251      0.89
Camara, +3 pts 3P%  -0.45                  245      1.03
```

Fed a real player's own row, `score_players` returns exactly his leaderboard value and rank; `pytest` checks this on every regular in 2013-14, 2016-17 and 2025-26.

**What it doesn't do.** It grades one season; it doesn't project next season (that needs draft position and the previous season) or price a contract. In the in-progress season, real players are blended with their own last season, but a player you describe has no last season here, so he is blended with his role's average instead. It compares against NBA regulars only: G League, college or overseas numbers come from weaker competition and will look better than they are.

## Run it on other seasons

Every season from 2013-14 to the current one is already graded: open `outputs/leaderboard_<season>.csv`, or run `python -m src.sense_check <season>`.

`run_all.py` handles the season bookkeeping from the command line, so you never delete cached files by hand:

| Command | What it does |
|---|---|
| `python run_all.py` | download whatever is missing (the current season refreshes every 12 hours), then rebuild everything |
| `python run_all.py --offline` | rebuild from `data/raw/` as it is, with no downloads |
| `python run_all.py --refresh-season 2026-27` | delete that season's cached downloads (player tables, tracking, hustle, team, playoffs, on/off) and pull them again; several seasons can follow the flag |
| `python run_all.py --refresh-draft` | delete the cached draft history so this year's draft class gets draft positions |
| `python run_all.py --new-season 2027-28` | roll over: re-pull the season that just ended (its cache was mid-season), clear the draft history, and make 2027-28 the current season in `src/config.py` |

**When a new season starts**, `python run_all.py --new-season 2027-28` is the whole job. It rewrites the one `CURRENT_SEASON_START` line in [src/config.py](../src/config.py), and everything else follows from it: the chart seasons are always the last completed season and the current one. If the new season's salary cap isn't in `SALARY_CAP` and `MIN_SALARY_2YR` yet, the contract step uses an estimate (last cap + 10% a year, the most the CBA allows) and prints a reminder; add the real figures from the NBA's cap announcement when they're out. The rollover downloads about 80 tables. Only files named for the affected season are ever deleted.

To cover fewer seasons, raise `FIRST_SEASON_START` in `src/config.py` (it can't go below `2013`: tracking defense starts in 2013-14; hustle stats start in 2015-16 and earlier seasons use the other defense parts). The season set by `CURRENT_SEASON_START` is always treated as in progress: refreshed every 12 hours, blended with each player's previous season and left out of everything learned from complete seasons. For a one-off run on a different current season, set the environment variable `NBA_CURRENT_SEASON_START` (for example `2025`) instead of editing the file.

## Rotation overrides

The playoff simulator projects each team's top 8 by minutes per team game, blending this season's with last season's so a star who missed early games still counts. When you know better (a long-term injury, a star about to return, a trade not yet in the data), copy [examples/rotation_overrides.csv](../examples/rotation_overrides.csv) to `data/external/rotation_overrides.csv` and list the players:

```
PLAYER_NAME,TEAM,MPG
Anthony Edwards,MIN,35
```

`MPG` is the minutes per game you expect from now on; `0` means out for the season. A player is moved to the team you name, so this also handles trades. Overrides apply only to the current season, the simulator prints each one it uses, and it stops with a message if a name or team isn't recognised. The file is ignored by Git, like the rest of `data/external/`. The projected rotations are saved to `outputs/rotations_<season>.csv`.

## Bring your own DARKO or salary data

Neither is in this repo: DARKO's files and the salary files belong to their authors.

- **DARKO (optional):** download each season from [darko.app](https://www.darko.app) (season dropdown, then Download CSV) and save it as `data/external/darko_<season>.csv`. The benchmark finds a player id column (`nba_id`, `player_id`) or a name column (`player_name`, `player`, `name`) and a rating column (`dpm`, `x_dpm`, `tot_dpm`). Any other public rating saved in that shape, with its rating column renamed `dpm`, is benchmarked the same way. Without these files the step is skipped.
- **Salaries:** `run_all.py` downloads three files from [gabriel1200/site_Data](https://github.com/gabriel1200/site_Data) into `data/external/salaries/` and refreshes them weekly. To use your own, save files with the same names and columns there (`nba_payroll_history.csv`: `season_end`, `spotrac_id`, `player`, `team`, `cap_hit`, `type`, `section`; `nba_salaries.csv`: `spotrac_id`, `nba_id`, `Player`, `Team` and one column per season such as `2026-27`; `sal_crosswalk.csv`: `spotrac_id`, `nba_id`), and set `SALARY_REFRESH_DAYS` to a large number so they aren't overwritten. Players are matched by id where the files have one and by name otherwise (accents, punctuation and Jr./III suffixes are ignored).

## Reading the outputs

| File | One row per | Key columns |
|---|---|---|
| `leaderboard_<season>.csv` | regular | `VALUE` (0 = average regular, 2+ = All-NBA tier), `RESIDUAL` (value above what his scoring predicts), `LABEL`, `ROLE`, `RANK_P1` (rank with phase 1's hand weights), the five pillars `pillar_a`-`pillar_e` and their inputs (`SPACING` = shrunk threes made per 100; `ONOFF_DEF` is shown but no longer scored) |
| `contract_value.csv` | player-season with a salary | `CAP_PCT` (salary, % of cap), `CONTRACT` (rookie scale, minimum, two-way, veteran), `VALUE_ADDED`, `FAIR_PCT`, `SURPLUS_PCT` (fair pay minus salary), `SURPLUS_M_NOW` (surplus in millions at this season's cap) |
| `finalist_archetypes.csv` | conference finalist | `ARCHETYPE`, its two best players and the roster-build features |
| `contenders_<season>.csv` | team | `P_CONF_FINALS` (archetype model's chance), `NEAREST_ARCHETYPE`, its two best players and the roster-build features as z-scores |
| `projections_<season>.csv` | regular | `PRED_CHANGE`, `PROJECTED_VALUE`, `CHANCE_IMPROVE` and `CHANCE_DECLINE` (by 0.5 or more) |
| `trajectory_backtest.csv` | player-season pair | every model's out-of-sample prediction of the change, and the real `CHANGE` |
| `title_odds_<season>.csv` | team | `PROJ_W`, `ROSTER_NR`, `STRENGTH` (net rating points), `P_PLAYOFFS` through `P_TITLE` |
| `rotations_<season>.csv` | rotation player | `PROJ` (projected minutes per team game) and `VALUE`, the top 8 the simulator uses |
| `playoff_backtest.csv` | past playoff team | the simulator's chance of each round, and how far the team really went |
| `benchmark_darko.csv` | season | Spearman rank correlation with DARKO for points per game, the phase 1 style score and the current value |

Every score is relative to its own season, so compare ranks or percentiles across seasons, not raw values.

## Caveats when you reuse it

- **Minutes matter.** Leaderboards list players above 500 minutes (scaled down for short seasons and the season in progress: about 180 minutes 29 games into 2026-27). Below that a player is mostly his role's average, and below 100 minutes he isn't scored. Early in a season, every score leans on last season.
- **The known blind spots travel with it:** defensive wings who don't shoot much still rate low (see [METHODOLOGY.md](METHODOLOGY.md#limits)).
- **The weights were learned from 360 team-seasons (2014-15 to 2025-26).** Rerunning with fewer seasons relearns them from less data, so expect them to move. Role clusters are fit with K-Means, which is sensitive: a small data change can move about 1% of players to a neighbouring role.

## Tests

```
pytest
```

The suite runs offline against the committed `data/processed/` and `outputs/` files in a few seconds. It checks that `score_players` reproduces the leaderboards exactly, that no table has gaps or duplicate player-seasons, that every probability is between 0 and 1 and the title odds add up (16 playoff teams, 1 champion), that `score_player` rejects missing columns and percentages, that the season rollover only deletes the right files, and that chart labels don't overlap. Every chart the pipeline draws also checks its own labels and prints a warning if two collide.
