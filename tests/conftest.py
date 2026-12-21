"""Shared fixtures. Every test runs offline against the committed files in
data/processed/ and outputs/, so a fresh clone can run `pytest` straight away."""
import pandas as pd
import pytest

from src import config


@pytest.fixture(scope="session")
def features():
    return pd.read_parquet(config.PROCESSED_DIR / "player_features.parquet")


@pytest.fixture(scope="session")
def values():
    return pd.read_parquet(config.PROCESSED_DIR / "player_values.parquet")


def leaderboard(season: str) -> pd.DataFrame:
    return pd.read_csv(config.OUTPUT_DIR / f"leaderboard_{season}.csv")
