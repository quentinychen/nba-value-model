"""Rebuild everything: download (only what's missing), features, roles,
shrinkage, learned weights, model, DARKO benchmark, contract value,
championship archetypes, improve-or-decline projections, the playoff
simulator and charts.

Run from the project folder:
  python run_all.py                          download what's missing, rebuild all
  python run_all.py --offline                rebuild from the cached downloads only
  python run_all.py --refresh-season 2026-27 re-download one season (or several)
  python run_all.py --refresh-draft          re-download the draft history (after June)
  python run_all.py --new-season 2027-28     roll over to a new season, then rebuild
"""
import argparse
import os

from src import rollover


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Rebuild the NBA player value model.")
    ap.add_argument("--new-season", metavar="SEASON",
                    help="start a new season, e.g. 2027-28: re-pull the season that just "
                         "ended, clear the draft history and make SEASON the current one")
    ap.add_argument("--refresh-season", metavar="SEASON", nargs="+", default=[],
                    help="delete these seasons' cached downloads so they are pulled again")
    ap.add_argument("--refresh-draft", action="store_true",
                    help="delete the cached draft history so it is pulled again")
    ap.add_argument("--offline", action="store_true",
                    help="don't download anything; rebuild from data/raw/ as it is")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.offline and (args.new_season or args.refresh_season or args.refresh_draft):
        raise SystemExit("--offline can't be combined with options that need new downloads.")
    for season in args.refresh_season:
        rollover.parse_season(season)  # check every label before deleting anything
    if args.new_season:
        rollover.new_season(args.new_season)
        os.environ["NBA_CURRENT_SEASON_START"] = str(rollover.parse_season(args.new_season))
    for season in args.refresh_season:
        rollover.clear_season(season)
    if args.refresh_draft:
        rollover.clear_draft()

    # Imported only now, so a rollover above is what config sees.
    from src import (archetypes, benchmark, contracts, features, ingest, model, roles, shrink,
                     simulator, trajectory, visuals, weights)
    ingest.main(download=not args.offline)
    for step in (features, roles, shrink, weights, model, benchmark, contracts,
                 archetypes, trajectory, simulator, visuals):
        step.main()


if __name__ == "__main__":
    main()
