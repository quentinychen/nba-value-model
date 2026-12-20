"""Step 5: value vs points per game charts.

Run:  python -m src.visuals
"""
import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.contracts import fair_pay, fit_market  # the same curve the surplus used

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


def plot_weights() -> None:
    """Phase 1 hand weights next to the weights learned from team results."""
    if not config.WEIGHTS_FILE.exists():
        return
    with open(config.WEIGHTS_FILE) as f:
        learned = json.load(f)
    labels = {"pillar_a": "A: scoring efficiency\nfor the load", "pillar_b": "B: playmaking",
              "pillar_c": "C: rebounds and\nbox-score defense", "pillar_d": "D: tracking and\non/off defense"}
    x = np.arange(len(config.PILLARS))
    hand = [config.WEIGHTS.get(p, 0) for p in config.PILLARS]
    lw = [learned["weights"][p] for p in config.PILLARS]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - 0.2, hand, 0.4, label="Phase 1: set by hand", color="#bbbbbb")
    ax.bar(x + 0.2, lw, 0.4, label="Phase 2: learned from team results", color="#1f77b4")
    ax.set_xticks(x, [labels[p] for p in config.PILLARS], fontsize=8)
    ax.set_ylabel("Share of the value score")
    v = learned["validation"]
    ax.set_title("Pillar weights (learned model: leave-one-season-out R\u00b2 "
                 f"{v['learned weights']['r2']:.2f} on next-season team net rating)", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out = config.OUTPUT_DIR / "pillar_weights.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


CONTRACT_COLORS = {"Veteran": "#b5b5b5", "Rookie scale": "#257de0",
                   "Minimum": "#f47230", "Two-way": "#00b894"}


def plot_contracts(df: pd.DataFrame, season: str, market) -> None:
    """Value added (y) vs pay as % of cap (x). The black line is fair pay:
    dots to its LEFT were paid less than their production was worth
    (bargains), dots to its RIGHT were paid more."""
    fig, ax = plt.subplots(figsize=(11, 7.5))
    for label, color in CONTRACT_COLORS.items():
        part = df[df["CONTRACT"] == label]
        if len(part):
            ax.scatter(part["CAP_PCT"], part["VALUE_ADDED"], s=26, c=color, alpha=0.85,
                       label=f"{label} ({len(part)})", edgecolors="white", linewidths=0.6)

    curve = pd.DataFrame({"SEASON": season,
                          "VALUE_ADDED": np.linspace(df["VALUE_ADDED"].min(),
                                                     df["VALUE_ADDED"].max(), 300)})
    ax.plot(fair_pay(curve, market), curve["VALUE_ADDED"], color="black", lw=2,
            label="Fair pay for the value added")

    to_label = pd.concat([df.nlargest(8, "SURPLUS_PCT"), df.nsmallest(6, "SURPLUS_PCT"),
                          df.nlargest(3, "VALUE_ADDED")]).drop_duplicates("PLAYER_ID")
    for _, r in to_label.iterrows():
        ax.annotate(r["PLAYER_NAME"], (r["CAP_PCT"], r["VALUE_ADDED"]), fontsize=7.5,
                    xytext=(4, 3), textcoords="offset points")

    ax.axhline(0, color="#999999", lw=0.6, ls=":")
    ax.set_xlabel("Salary as % of the salary cap")
    ax.set_ylabel("Value added (value above a minimum-salary player x share of minutes)")
    note = " (season in progress)" if season == config.CURRENT_SEASON else ""
    ax.set_title(f"What players gave vs what they were paid, {season}{note}")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    out = config.OUTPUT_DIR / f"value_vs_pay_{season}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def plot_contract_types(df: pd.DataFrame) -> None:
    """Average surplus per player by contract type, each completed season."""
    done = df[df["SEASON"] != config.CURRENT_SEASON]
    avg = done.groupby(["SEASON", "CONTRACT"])["SURPLUS_PCT"].mean().unstack()
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for label in ["Rookie scale", "Minimum", "Veteran"]:
        if label in avg:
            ax.plot(avg.index, avg[label], marker="o", ms=5, lw=2,
                    color=CONTRACT_COLORS[label] if label != "Veteran" else "#555555",
                    label=label)
    ax.axhline(0, color="#999999", lw=0.6, ls=":")
    ax.set_ylabel("Average surplus per player (% of cap)")
    ax.set_title("Which contracts give teams the most for the money?")
    ax.tick_params(axis="x", labelrotation=45, labelsize=8)
    ax.legend(frameon=False, fontsize=8)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    out = config.OUTPUT_DIR / "surplus_by_contract_type.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def contract_charts() -> None:
    path = config.PROCESSED_DIR / "player_contracts.parquet"
    if not path.exists():
        return
    df = pd.read_parquet(path)
    market = fit_market(df)
    for season in config.CONTRACT_CHART_SEASONS:
        sdf = df[df["SEASON"] == season]
        if len(sdf):
            plot_contracts(sdf, season, market)
    plot_contract_types(df)


def main() -> None:
    values = pd.read_parquet(config.PROCESSED_DIR / "player_values.parquet")
    for season in config.CHART_SEASONS:
        sdf = values[values["SEASON"] == season]
        if sdf.empty:
            print(f"No data for {season}; skipping chart.")
            continue
        plot_season(sdf, season)
    plot_weights()
    contract_charts()


if __name__ == "__main__":
    main()
