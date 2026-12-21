"""src/score_player.py must put a real player exactly where the pipeline did,
and must refuse inputs it would misread."""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.score_player import REQUIRED, score_players
from tests.conftest import leaderboard

INPUTS = list(REQUIRED) + ["PLAYER_NAME", "PPG", "UAST_SHARE", "FG3A", "GP", "FG3M_100"] \
    + config.DEFENSE_PARTS


def own_rows(features, season):
    """Each regular's own unshrunk inputs, as a user would type them in."""
    s = features[(features["SEASON"] == season) & features["ABOVE_FLOOR"]].copy()
    s["FG3_PCT"] = (s["FG3M_100"] / s["FG3A_100"]).fillna(0)
    return s[INPUTS + ["PLAYER_ID"]].reset_index(drop=True)


@pytest.mark.parametrize("season", ["2013-14", "2016-17", "2025-26"])
def test_reproduces_leaderboard(features, season):
    rows = own_rows(features, season)
    out = score_players(rows.drop(columns="PLAYER_ID"), season=season)
    board = leaderboard(season).set_index("PLAYER_NAME")
    got = out.set_index("PLAYER_NAME")
    assert len(got) == len(board)
    np.testing.assert_allclose(got.loc[board.index, "VALUE"], board["VALUE"], atol=6e-4)
    assert (got.loc[board.index, "RANK_AMONG_REGULARS"] == board["RANK"]).all()


def example_player():
    return pd.read_csv(config.ROOT / "examples" / "my_players.csv").head(1)


@pytest.mark.parametrize("column", ["TS_PCT", "MPG", "FG3_PCT"])
def test_missing_column_is_named(column):
    with pytest.raises(ValueError, match=f"Missing columns: .*{column}"):
        score_players(example_player().drop(columns=column))


@pytest.mark.parametrize("column", ["TS_PCT", "USG_PCT", "FG3_PCT"])
def test_percentage_instead_of_fraction(column):
    p = example_player()
    p[column] = p[column] * 100
    with pytest.raises(ValueError, match=f"{column} looks like a percentage"):
        score_players(p)


def test_blank_required_value():
    p = example_player()
    p.loc[0, "AST_PCT"] = np.nan
    with pytest.raises(ValueError, match="needs a number"):
        score_players(p)


def test_unknown_season():
    with pytest.raises(ValueError, match="No data for 1999-00"):
        score_players(example_player(), season="1999-00")
