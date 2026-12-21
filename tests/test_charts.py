"""Chart labels must not collide."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.visuals import label_overlaps, label_points


def test_crowded_labels_are_untangled():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=200), rng.normal(size=200)
    pick = np.argsort(-y)[:15]  # label the 15 highest dots, many close together
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x, y, s=10)
    fig.tight_layout()
    texts = label_points(ax, x[pick], y[pick], [f"Player number {i}" for i in range(15)], x, y)
    assert label_overlaps(fig, texts) == []
    plt.close(fig)
