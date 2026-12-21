"""The season rollover only deletes what it should and rewrites one line."""
import shutil

import pytest

from src import config, rollover


def fake_raw(tmp_path, seasons):
    raw = tmp_path / "raw"
    (raw / "onoff").mkdir(parents=True)
    for s in seasons:
        for tag in rollover.SEASON_FILES:
            (raw / f"{tag}_{s}.parquet").write_text("x")
        (raw / "onoff" / f"onoff_{s}_1610612737.parquet").write_text("x")
    (raw / "draft_history.parquet").write_text("x")
    return raw


@pytest.mark.parametrize("bad", ["2026-28", "26-27", "2026", "2026/27"])
def test_bad_season_labels(bad):
    with pytest.raises(ValueError):
        rollover.parse_season(bad)


def test_clear_season_touches_only_that_season(tmp_path):
    raw = fake_raw(tmp_path, ["2025-26", "2026-27"])
    gone = rollover.clear_season("2026-27", raw)
    assert len(gone) == len(rollover.SEASON_FILES) + 1
    assert not list(raw.rglob("*2026-27*"))
    assert len(list(raw.rglob("*2025-26*"))) == len(rollover.SEASON_FILES) + 1
    assert (raw / "draft_history.parquet").exists()


def test_new_season(tmp_path):
    raw = fake_raw(tmp_path, ["2025-26", "2026-27"])
    cfg = tmp_path / "config.py"
    shutil.copy(config.ROOT / "src" / "config.py", cfg)
    start = rollover.current_season_start(cfg)
    nxt = f"{start + 1}-{str(start + 2)[-2:]}"
    rollover.new_season(nxt, raw, cfg)
    assert rollover.current_season_start(cfg) == start + 1
    assert not (raw / "draft_history.parquet").exists()
    assert not list(raw.rglob(f"*{start}-{str(start + 1)[-2:]}*"))
    with pytest.raises(ValueError):
        rollover.new_season(nxt, raw, cfg)  # not after the (new) current season


def test_estimated_cap_for_future_seasons():
    for s in config.ESTIMATED_CAP_SEASONS:
        assert config.SALARY_CAP[s] > 0 and config.MIN_SALARY_2YR[s] > 0
    assert set(config.SEASONS) <= set(config.SALARY_CAP)
