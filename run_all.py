"""Rebuild everything: download (only what's missing), features, model, charts.

Run from the project folder:  python run_all.py
"""
from src import features, ingest, model, visuals

if __name__ == "__main__":
    ingest.main()
    features.main()
    model.main()
    visuals.main()
