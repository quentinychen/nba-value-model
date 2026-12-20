"""Step 5: value vs points per game charts.

Run:  python -m src.visuals
"""
import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config

COLORS = {"All-NBA tier": "#1f77b4", "Underrated": "#2ca02c", "Overrated": "#d62728", "": "#bbbbbb"}


def plot_season(df: pd.DataFrame, season: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 7.5))
    for label, color in COLORS.items():
        part = df[df["LABEL"] == label]
        ax.scatter(part["PPG"], part["VALUE"], s=22, c=color, alpha=0.8,
                   label=label or "Everyone else", edgecolors="none")

    # Expected value from scoring alone, drawn against raw PPG
    order = df.sort_values("PPG")
    ax.plot(order["PPG"], order["EXPECTED_VALUE"], color="black", lw=1.2,
            label="Expected from scoring")

    to_label = pd.concat([
        df.nsmallest(10, "RANK"),
        df.nlargest(5, "RESIDUAL"),
        df[df["PPG_Z"] > 0].nsmallest(5, "RESIDUAL"),
    ]).drop_duplicates("PLAYER_ID")
    for _, r in to_label.iterrows():
        ax.annotate(r["PLAYER_NAME"], (r["PPG"], r["VALUE"]), fontsize=7.5,
                    xytext=(4, 3), textcoords="offset points")

    ax.axhline(0, color="#999999", lw=0.6, ls=":")
    ax.set_xlabel("Points per game")
    ax.set_ylabel("Value score (z, within season)")
    note = " (season in progress)" if season == config.CURRENT_SEASON else ""
    ax.set_title(f"NBA player value vs scoring, {season}{note}")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout()
    out = config.OUTPUT_DIR / f"value_vs_ppg_{season}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    values = pd.read_parquet(config.PROCESSED_DIR / "player_values.parquet")
    for season in config.CHART_SEASONS:
        sdf = values[values["SEASON"] == season]
        if sdf.empty:
            print(f"No data for {season}; skipping chart.")
            continue
        plot_season(sdf, season)


if __name__ == "__main__":
    main()
