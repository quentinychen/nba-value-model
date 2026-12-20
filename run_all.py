"""Rebuild everything: download (only what's missing), features, roles,
shrinkage, learned weights, model, DARKO benchmark, contract value,
championship archetypes, improve-or-decline
projections, the playoff simulator and charts.

Run from the project folder:  python run_all.py
"""
from src import (archetypes, benchmark, contracts, features, ingest, model, roles, shrink,
                 simulator, trajectory, visuals, weights)

if __name__ == "__main__":
    ingest.main()
    features.main()
    roles.main()
    shrink.main()
    weights.main()
    model.main()
    benchmark.main()
    contracts.main()
    archetypes.main()
    trajectory.main()
    simulator.main()
    visuals.main()
