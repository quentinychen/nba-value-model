"""Rebuild everything: download (only what's missing), features, roles,
shrinkage, learned weights, model, DARKO benchmark and charts.

Run from the project folder:  python run_all.py
"""
from src import benchmark, features, ingest, model, roles, shrink, visuals, weights

if __name__ == "__main__":
    ingest.main()
    features.main()
    roles.main()
    shrink.main()
    weights.main()
    model.main()
    benchmark.main()
    visuals.main()
