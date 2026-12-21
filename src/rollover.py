"""Season rollover and cache refreshes, used by run_all.py's command line.

These only touch files: they never import src.config, because config fixes
the current season when it is imported and a rollover is about to change it.

  clear_season("2026-27")   delete that season's cached downloads in data/raw/
  clear_draft()             delete data/raw/draft_history.parquet (new rookies)
  set_current_season(2027)  rewrite CURRENT_SEASON_START in src/config.py
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CONFIG_FILE = ROOT / "src" / "config.py"
SEASON_RE = re.compile(r"^(\d{4})-(\d{2})$")
# Every per-season download in data/raw/ (see src/ingest.py)
SEASON_FILES = ["base_pergame", "base_per100", "advanced", "scoring", "ptdefend", "hustle",
                "team", "playoffs"]


def parse_season(season: str) -> int:
    """'2027-28' -> 2027, refusing anything that isn't a real season label."""
    m = SEASON_RE.match(season.strip())
    if not m or (int(m.group(1)) + 1) % 100 != int(m.group(2)):
        raise ValueError(f"{season!r} isn't a season like 2027-28.")
    return int(m.group(1))


def season_files(season: str, raw_dir: Path = RAW_DIR) -> list:
    parse_season(season)
    files = [raw_dir / f"{tag}_{season}.parquet" for tag in SEASON_FILES]
    files += sorted((raw_dir / "onoff").glob(f"onoff_{season}_*.parquet"))
    return [f for f in files if f.exists()]


def clear_season(season: str, raw_dir: Path = RAW_DIR) -> list:
    """Delete one season's cached downloads so the next run pulls them fresh.
    Only files named for that season are touched."""
    files = season_files(season, raw_dir)
    for f in files:
        f.unlink()
    print(f"Cleared {len(files)} cached files for {season}.")
    return files


def clear_draft(raw_dir: Path = RAW_DIR) -> bool:
    path = raw_dir / "draft_history.parquet"
    if path.exists():
        path.unlink()
        print("Cleared the draft history; it is downloaded again with this year's picks.")
        return True
    return False


def current_season_start(config_file: Path = CONFIG_FILE) -> int:
    m = re.search(r"^CURRENT_SEASON_START = (\d{4})\b", config_file.read_text(), re.M)
    if not m:
        raise RuntimeError(f"Couldn't find CURRENT_SEASON_START in {config_file}.")
    return int(m.group(1))


def set_current_season(start_year: int, config_file: Path = CONFIG_FILE) -> None:
    """Rewrite the one line in src/config.py that names the season in progress."""
    text = config_file.read_text()
    label = f"{start_year}-{str(start_year + 1)[-2:]}"
    new, n = re.subn(r"^CURRENT_SEASON_START = \d{4}\b.*$",
                     f"CURRENT_SEASON_START = {start_year}  # {label} is in progress",
                     text, count=1, flags=re.M)
    if n != 1:
        raise RuntimeError(f"Couldn't find CURRENT_SEASON_START in {config_file}.")
    config_file.write_text(new)
    print(f"src/config.py: the current season is now {label}.")


def new_season(season: str, raw_dir: Path = RAW_DIR, config_file: Path = CONFIG_FILE) -> None:
    """Everything a new season needs, in one step:
      1. the season that just ended gets its final numbers (its cached
         files were partial, so they are cleared and pulled again),
      2. the draft history is cleared (to pick up the June draft),
      3. src/config.py names the new season as the one in progress.
    Chart seasons follow automatically, and a missing salary cap is
    estimated until you add the real figure to src/config.py.
    """
    start = parse_season(season)
    old = current_season_start(config_file)
    if start <= old:
        raise ValueError(f"{season} isn't after the current season "
                         f"({old}-{str(old + 1)[-2:]}); use --refresh-season to re-pull one.")
    clear_season(f"{old}-{str(old + 1)[-2:]}", raw_dir)
    clear_draft(raw_dir)
    set_current_season(start, config_file)
