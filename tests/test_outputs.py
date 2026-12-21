"""Sanity checks on the committed results: no gaps, no duplicates, and
probabilities that behave like probabilities."""
import json

import numpy as np
import pandas as pd
import pytest

from src import config
from tests.conftest import leaderboard

OUT = config.OUTPUT_DIR


def test_one_row_per_player_season(features, values):
    assert not features.duplicated(["SEASON", "PLAYER_ID"]).any()
    assert not values.duplicated(["SEASON", "PLAYER_ID"]).any()


def test_pillars_and_values_complete(features, values):
    assert features[config.PILLARS].notna().all().all()
    assert values[["VALUE", "RANK", "ROLE"] + config.PILLARS].notna().all().all()


def test_every_role_is_named(features):
    assert set(features["ROLE"].unique()) == set(config.ROLE_PROTOTYPES)


@pytest.mark.parametrize("season", config.SEASONS)
def test_leaderboard(season):
    b = leaderboard(season)
    assert not b["PLAYER_NAME"].duplicated().any()
    assert list(b["RANK"]) == list(range(1, len(b) + 1))
    assert b[["VALUE", "RESIDUAL", "ROLE", "TOTAL_MIN"] + config.PILLARS].notna().all().all()
    assert (np.diff(b["VALUE"]) <= 1e-9).all()  # sorted best first
    # VALUE is a z-score among the season's regulars
    assert abs(b["VALUE"].mean()) < 0.01 and abs(b["VALUE"].std(ddof=0) - 1) < 0.01


def test_learned_weights():
    w = json.load(open(config.WEIGHTS_FILE))["weights"]
    assert set(w) == set(config.PILLARS)
    assert all(v >= 0 for v in w.values())
    assert sum(w.values()) == pytest.approx(1, abs=0.005)


def test_title_odds():
    t = pd.read_csv(OUT / f"title_odds_{config.CURRENT_SEASON}.csv")
    assert len(t) == 30 and not t["TEAM_ABBREVIATION"].duplicated().any()
    probs = ["P_PLAYOFFS", "P_ROUND2", "P_CONF_FINALS", "P_FINALS", "P_TITLE"]
    assert t[probs].notna().all().all()
    assert ((t[probs] >= 0) & (t[probs] <= 1)).all().all()
    # each round can only be reached by teams that reached the one before
    for a, b in zip(probs, probs[1:]):
        assert (t[b] <= t[a] + 1e-9).all(), f"{b} above {a}"
    # 16 playoff teams, 8 in round 2, 4 in the conference finals, 2 finalists, 1 champion
    for col, n in zip(probs, [16, 8, 4, 2, 1]):
        assert t[col].sum() == pytest.approx(n, abs=0.01), col


def test_playoff_backtest():
    bt = pd.read_csv(OUT / "playoff_backtest.csv")
    for season, g in bt.groupby("SEASON"):
        assert len(g) == 16, season
        assert g["P_TITLE"].sum() == pytest.approx(1, abs=0.01), season
        assert g["CHAMPION"].sum() == 1, season


def test_contract_value():
    c = pd.read_csv(OUT / "contract_value.csv")
    assert not c.duplicated(["SEASON", "PLAYER_NAME", "TEAM_ABBREVIATION"]).any()
    assert c[["VALUE", "CAP_PCT", "SURPLUS_PCT", "CONTRACT"]].notna().all().all()
    assert (c["CAP_PCT"] > 0).all()


@pytest.mark.parametrize("name", [f"projections_{config.CURRENT_SEASON}",
                                  f"projections_{config.season_label(config.CURRENT_SEASON_START + 1)}"])
def test_projections(name):
    p = pd.read_csv(OUT / f"{name}.csv")
    assert not p["PLAYER_NAME"].duplicated().any()
    assert p[["VALUE", "PRED_CHANGE", "PROJECTED_VALUE"]].notna().all().all()
    for c in ["CHANCE_IMPROVE", "CHANCE_DECLINE"]:
        assert p[c].between(0, 1).all()
    assert (p["CHANCE_IMPROVE"] + p["CHANCE_DECLINE"] <= 1 + 1e-9).all()


def test_darko_benchmark_beats_points():
    b = pd.read_csv(OUT / "benchmark_darko.csv")
    assert (b["phase_2_value"] > b["points_per_game"]).all()
