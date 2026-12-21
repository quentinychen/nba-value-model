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

try:
    from adjustText import adjust_text
except ImportError:  # charts still draw, labels just aren't untangled
    adjust_text = None

COLORS = {"All-NBA tier": "#1f77b4", "Underrated": "#2ca02c", "Overrated": "#d62728", "": "#bbbbbb"}


def label_points(ax, xs, ys, names, all_x=None, all_y=None, fontsize=7.5) -> list:
    """Name some dots without the names colliding.

    adjustText nudges each label away from the other labels and from every
    dot (all_x, all_y), and draws a thin grey line back to its dot when a
    label had to move. Call it after fig.tight_layout(), so the layout
    doesn't shift once labels are placed. Returns the text objects so
    label_overlaps can check the result.
    """
    texts = [ax.text(x, y, n, fontsize=fontsize) for x, y, n in zip(xs, ys, names)]
    if adjust_text is not None and texts:
        avoid_x = list(xs) if all_x is None else list(all_x)
        avoid_y = list(ys) if all_y is None else list(all_y)
        adjust_text(texts, x=avoid_x, y=avoid_y, target_x=list(xs), target_y=list(ys), ax=ax,
                    expand=(1.3, 1.8), force_text=(0.5, 0.9), force_static=(0.3, 0.6),
                    max_move=(30, 30),
                    arrowprops=dict(arrowstyle="-", color="#888888", lw=0.5))
    return texts


def label_overlaps(fig, texts, ax=None, xs=None, ys=None) -> list:
    """Pairs of labels whose drawn boxes overlap, plus labels drawn on top
    of a labelled dot (xs, ys), when given. Should be none."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [(t.get_text(), t.get_window_extent(renderer=r)) for t in texts]
    bad = [(a, b) for i, (a, ba) in enumerate(boxes) for b, bb in boxes[i + 1:] if ba.overlaps(bb)]
    if ax is not None and xs is not None:
        pts = ax.transData.transform(np.column_stack([list(xs), list(ys)]))
        for name, box in boxes:
            for (px, py), t in zip(pts, texts):
                if box.contains(px, py):
                    bad.append((name, f"dot of {t.get_text()}"))
    return bad


def _check_labels(fig, texts, name: str, ax=None, xs=None, ys=None) -> list:
    bad = label_overlaps(fig, texts, ax, xs, ys)
    if bad:
        print(f"  warning: {len(bad)} overlapping labels in {name}: {bad[:3]}")
    return bad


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
    ax.axhline(0, color="#999999", lw=0.6, ls=":")
    ax.set_xlabel("Points per game")
    ax.set_ylabel("Value score (z, within season)")
    note = " (season in progress)" if season == config.CURRENT_SEASON else ""
    ax.set_title(f"NBA player value vs scoring, {season}{note}")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout()
    texts = label_points(ax, to_label["PPG"], to_label["VALUE"], to_label["PLAYER_NAME"],
                         df["PPG"], df["VALUE"])
    _check_labels(fig, texts, f"value_vs_ppg_{season}", ax, to_label["PPG"], to_label["VALUE"])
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
              "pillar_c": "C: rebounds and\nbox-score defense", "pillar_d": "D: tracking and\nhustle defense",
              "pillar_e": "E: spacing\n(3s made, shrunk)"}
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

    ax.axhline(0, color="#999999", lw=0.6, ls=":")
    ax.set_xlabel("Salary as % of the salary cap")
    ax.set_ylabel("Value added (value above a minimum-salary player x share of minutes)")
    note = " (season in progress)" if season == config.CURRENT_SEASON else ""
    ax.set_title(f"What players gave vs what they were paid, {season}{note}")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    # Keep labels off the fair-pay line too: treat points along it as dots.
    line_x = np.asarray(fair_pay(curve, market))
    line_y = curve["VALUE_ADDED"].to_numpy()
    texts = label_points(ax, to_label["CAP_PCT"], to_label["VALUE_ADDED"], to_label["PLAYER_NAME"],
                         np.r_[df["CAP_PCT"], line_x], np.r_[df["VALUE_ADDED"], line_y])
    _check_labels(fig, texts, f"value_vs_pay_{season}", ax, to_label["CAP_PCT"],
                  to_label["VALUE_ADDED"])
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


ARCHETYPE_COLORS = ["#257de0", "#f47230", "#00b894"]  # fixed order: blue, orange, aqua
FEATURE_LABELS = {
    "STAR1": "Best player", "STAR2": "Second-best player", "DEPTH": "Depth (6th-8th best)",
    "THREE_RATE": "Three-point rate", "RIM_PROTECT": "Rim protection (blocks)",
    "DEFENSE": "Defense (pillar D)", "BIG_SHARE": "Minutes to big men",
}


def archetype_charts() -> None:
    path = config.PROCESSED_DIR / "archetypes.json"
    if not path.exists():
        return
    with open(path) as f:
        arch = json.load(f)
    names = list(arch["centroids"])
    colors = dict(zip(names, ARCHETYPE_COLORS))

    # 1. What each archetype looks like: centre of each feature, in z within season.
    feats = config.ARCHETYPE_FEATURES[::-1]  # best player at the top
    y = np.arange(len(feats))
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.axvline(0, color="#999999", lw=0.8, ls=":")
    for i, n in enumerate(names):
        c = arch["counts"][n]
        x = [arch["centroids"][n][k] for k in feats]
        ax.scatter(x, y + (i - 1) * 0.22, s=70, color=colors[n], edgecolors="white", linewidths=1.5,
                   zorder=3, label=f"{n}: {c['finalists']} finalists, {c['champions']} titles")
    ax.set_yticks(y, [FEATURE_LABELS[k] for k in feats], fontsize=9)
    ax.set_xlabel("Compared with the average team that season (standard deviations)")
    ax.text(0.02, len(feats) - 0.55, "average team", fontsize=7.5, color="#666666")
    ax.set_title(f"Three ways conference finalists were built, {arch['seasons']} seasons "
                 f"({arch['finalists']} teams)", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1, fontsize=8, frameon=False)
    ax.grid(axis="y", color="#eeeeee", lw=0.8)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    out = config.OUTPUT_DIR / "archetype_profiles.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")

    # 2. This season: chance of reaching the conference finals, coloured by nearest archetype.
    cur_path = config.OUTPUT_DIR / f"contenders_{config.CURRENT_SEASON}.csv"
    if not cur_path.exists():
        return
    cur = pd.read_csv(cur_path).head(12)[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(cur["TEAM_ABBREVIATION"], cur["P_CONF_FINALS"] * 100, height=0.65,
            color=[colors.get(a, "#bbbbbb") for a in cur["NEAREST_ARCHETYPE"]])
    for yy, (_, r) in enumerate(cur.iterrows()):
        ax.text(r["P_CONF_FINALS"] * 100 + 1, yy, f"{r['P_CONF_FINALS'] * 100:.0f}%  "
                f"({r['STAR1_NAME']}, {r['STAR2_NAME']})", va="center", fontsize=7.5, color="#191919")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[n]) for n in names]
    ax.legend(handles, [f"Closest to: {n}" for n in names], loc="lower right", fontsize=8, frameon=False)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Chance of reaching the conference finals (%)")
    ax.set_title(f"Who looks like a contender, {config.CURRENT_SEASON} so far "
                 f"(model: {arch['current_model']})", fontsize=10)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    out = config.OUTPUT_DIR / f"contenders_{config.CURRENT_SEASON}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


MODEL_COLORS = {"No change": "#cccccc", "Regression to the mean": "#9ec5f4",
                "Age curve": "#5b9fe8", "Full model": "#257de0"}
UP, DOWN = "#257de0", "#f47230"  # improve = blue, decline = orange


def _clean(ax, sides=("top", "right")):
    for side in sides:
        ax.spines[side].set_visible(False)


def trajectory_charts() -> None:
    path = config.PROCESSED_DIR / "trajectory.json"
    if not path.exists():
        return
    with open(path) as f:
        tr = json.load(f)

    # 1. The age curve: average change in value from one season to the next.
    ages = sorted(tr["by_age"], key=int)
    mean = [tr["by_age"][a]["mean"] for a in ages]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar([int(a) for a in ages], mean, width=0.75, color=[UP if m >= 0 else DOWN for m in mean])
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xticks([int(a) for a in ages], [f"{a}+" if a == ages[-1] else f"{a} or under" if a == ages[0]
                                           else a for a in ages], fontsize=8)
    ax.set_xlabel("Age during the season")
    ax.set_ylabel("Average change in value score next season")
    ax.set_title(f"Players improve until about 25, then slowly decline "
                 f"({tr['pairs']:,} player pairs, {tr['target_seasons']} seasons)", fontsize=10)
    _clean(ax)
    fig.tight_layout()
    out = config.OUTPUT_DIR / "age_curve.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")

    # 2. How well each model picks out risers and fallers in unseen seasons.
    names = list(tr["test"])
    metrics = [("auc_improve", "Spotting risers (AUC)"), ("auc_decline", "Spotting fallers (AUC)")]
    x = np.arange(len(metrics))
    width = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, n in enumerate(names):
        vals = [tr["test"][n][m] for m, _ in metrics]
        bars = ax.bar(x + (i - (len(names) - 1) / 2) * width, vals, width * 0.92,
                      color=MODEL_COLORS.get(n, "#888888"), label=n)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x, [label for _, label in metrics])
    ax.set_ylim(0.45, 0.8)
    ax.axhline(0.5, color="#999999", lw=0.8, ls=":")
    ax.text(x[0] - 0.42, 0.493, "coin flip", fontsize=7.5, color="#666666", va="top")
    ax.set_title(f"Who will change by {tr['threshold']}+ next season? Unseen seasons, "
                 "one left out at a time", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    _clean(ax)
    fig.tight_layout()
    out = config.OUTPUT_DIR / "trajectory_models.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")

    # 3. Next season: biggest projected rises and falls among established
    #    players (value at or above average now). Lower down the list, most
    #    "rises" are just a weak season bouncing back toward average.
    nxt = config.season_label(config.CURRENT_SEASON_START + 1)
    proj_path = config.OUTPUT_DIR / f"projections_{nxt}.csv"
    if not proj_path.exists():
        return
    proj = pd.read_csv(proj_path)
    est = proj[proj["VALUE"] >= 0]
    show = pd.concat([est.nlargest(10, "PRED_CHANGE"), est.nsmallest(10, "PRED_CHANGE")[::-1]])
    show = show[::-1]
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = [UP if c > 0 else DOWN for c in show["PRED_CHANGE"]]
    ax.barh(range(len(show)), show["PRED_CHANGE"], color=colors, height=0.7)
    ax.set_yticks(range(len(show)), [f"{r.PLAYER_NAME} ({r.TEAM_ABBREVIATION}, {r.AGE:.0f})"
                                     for r in show.itertuples()], fontsize=8)
    for i, r in enumerate(show.itertuples()):
        chance = r.CHANCE_IMPROVE if r.PRED_CHANGE > 0 else r.CHANCE_DECLINE
        word = "up" if r.PRED_CHANGE > 0 else "down"
        ax.text(r.PRED_CHANGE + (0.01 if r.PRED_CHANGE > 0 else -0.01), i,
                f"{chance:.0%} chance of {tr['threshold']}+ {word}", va="center",
                ha="left" if r.PRED_CHANGE > 0 else "right", fontsize=7, color="#555555")
    lim = show["PRED_CHANGE"].abs().max() * 1.9
    ax.set_xlim(-lim, lim)
    ax.axvline(0, color="#999999", lw=0.8)
    ax.set_xlabel("Projected change in value score")
    ax.set_title(f"Projected risers and fallers for {nxt}, from {config.CURRENT_SEASON} so far\n"
                 "(established players: value score at or above average)", fontsize=10)
    _clean(ax, ("top", "right", "left"))
    fig.tight_layout()
    out = config.OUTPUT_DIR / f"projections_{nxt}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


SIM_SHADES = {"P_CONF_FINALS": "#c6dcf7", "P_FINALS": "#7fb1ee", "P_TITLE": "#257de0"}


def simulator_charts() -> None:
    path = config.PROCESSED_DIR / "simulator.json"
    if not path.exists():
        return
    with open(path) as f:
        sim = json.load(f)

    # 1. This season's odds: conference finals, Finals and title, nested bars
    #    (every title run is also a Finals run, and so on).
    odds_path = config.OUTPUT_DIR / f"title_odds_{config.CURRENT_SEASON}.csv"
    if odds_path.exists():
        cur = pd.read_csv(odds_path).head(12)[::-1]
        fig, ax = plt.subplots(figsize=(9, 5.8))
        labels = {"P_CONF_FINALS": "Reach conference finals", "P_FINALS": "Reach the Finals",
                  "P_TITLE": "Win the title"}
        for col, color in SIM_SHADES.items():
            ax.barh(cur["TEAM_ABBREVIATION"], cur[col] * 100, height=0.7, color=color, label=labels[col])
        for yy, r in enumerate(cur.itertuples()):
            ax.text(r.P_CONF_FINALS * 100 + 1, yy,
                    f"title {r.P_TITLE:.0%}  ({r.W}-{r.L}, strength {r.STRENGTH:+.1f})",
                    va="center", fontsize=7.5, color="#191919")
        ax.set_xlim(0, 100)
        ax.set_xlabel("Chance (%)")
        ax.set_title(f"{config.CURRENT_SEASON} title odds after about {sim['current_games_played']} games "
                     f"({sim['sims']:,} simulated seasons)", fontsize=10)
        ax.legend(loc="lower right", fontsize=8, frameon=False)
        _clean(ax)
        fig.tight_layout()
        out = config.OUTPUT_DIR / f"title_odds_{config.CURRENT_SEASON}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"Saved {out}")

    # 2. The backtest. Left: when the simulator said X%, did it happen about
    #    X% of the time? Right: the title chance it gave each real champion.
    bt_path = config.OUTPUT_DIR / "playoff_backtest.csv"
    if not bt_path.exists():
        return
    bt = pd.read_csv(bt_path)
    long = []
    for r, col in [(2, "P_ROUND2"), (3, "P_ROUND3"), (4, "P_ROUND4"), (5, "P_TITLE")]:
        hit = bt["CHAMPION"] if r == 5 else bt["ROUND"] >= r
        long.append(pd.DataFrame({"p": bt[col], "hit": hit.astype(int)}))
    long = pd.concat(long)
    long["bin"] = pd.cut(long["p"], [0, .05, .15, .3, .5, .7, .85, 1.0001], include_lowest=True)
    cal = long.groupby("bin", observed=True).agg(n=("p", "size"), pred=("p", "mean"), hit=("hit", "mean"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios": [1, 1.3]})
    ax1.plot([0, 100], [0, 100], color="#999999", lw=0.8, ls=":")
    ax1.scatter(cal["pred"] * 100, cal["hit"] * 100, s=cal["n"] * 0.6 + 15, color="#257de0",
                edgecolors="white", linewidths=1.2, zorder=3)
    for r in cal.itertuples():
        ax1.text(r.pred * 100 + 2.5, r.hit * 100 + (2.5 if r.pred < 0.05 else -2.5), f"n={r.n}",
                 fontsize=7, color="#666666")
    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 100)
    ax1.set_xlabel("Simulator's chance (%)")
    ax1.set_ylabel("How often it happened (%)")
    ax1.set_title("Reach round 2, 3, Finals, title:\nsaid vs happened (on the line = honest)", fontsize=9.5)
    _clean(ax1)

    champ = bt[bt["CHAMPION"]].sort_values("SEASON")
    fav = bt.loc[bt.groupby("SEASON")["P_TITLE"].idxmax()].set_index("SEASON")
    x = np.arange(len(champ))
    won_fav = [fav.loc[s, "TEAM_ABBREVIATION"] == a for s, a in zip(champ["SEASON"], champ["TEAM_ABBREVIATION"])]
    ax2.bar(x, champ["P_TITLE"] * 100, color=["#257de0" if w else "#f47230" for w in won_fav], width=0.7)
    for xx, r, w in zip(x, champ.itertuples(), won_fav):
        ax2.text(xx, r.P_TITLE * 100 + 1.5, r.TEAM_ABBREVIATION, ha="center", fontsize=7)
        if not w:
            ax2.text(xx, -9, f"fav {fav.loc[r.SEASON, 'TEAM_ABBREVIATION']}", ha="center",
                     fontsize=6.5, color="#f47230")
    ax2.axhline(100 / 16, color="#999999", lw=0.8, ls=":")
    ax2.text(-0.4, 95, "dotted line: all 16 teams equal (6%)", fontsize=7, color="#666666")
    ax2.set_xticks(x, [s[2:] for s in champ["SEASON"]], fontsize=7.5)
    ax2.set_ylim(-12, 100)
    ax2.set_ylabel("Title chance before the playoffs (%)")
    b = sim["backtest"]
    ax2.set_title(f"Chance given to the real champion (blue = it was the favourite, "
                  f"{b['favourite_won']} of {b['seasons']})", fontsize=9.5)
    _clean(ax2)
    fig.tight_layout()
    out = config.OUTPUT_DIR / "playoff_backtest.png"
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
    plot_weights()
    contract_charts()
    archetype_charts()
    trajectory_charts()
    simulator_charts()


if __name__ == "__main__":
    main()
