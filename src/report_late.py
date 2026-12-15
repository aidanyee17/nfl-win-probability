"""Report: the late-game model on 2025, a season it never saw.

  - log loss + accuracy on 2025 late-game plays (3:00 or less in Q4, or OT):
    main model alone, main + late-game model, nflverse wp and vegas_wp
  - the hand-off zone (3:30-3:00) and how big the switch-over jump is
  - calibration plot               -> reports/late_calibration.png
  - the 5 games the late-game model changed the most, with their last 5
    minutes plotted               -> reports/late_games.png

The main model's scores here are out-of-fold (from an XGBoost that never saw
the game), since the saved main model trained on 2025 games.

Run (after src/train_late.py):  python src/report_late.py
"""

import json

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss

from config import (BLEND_START_SECONDS, LATE_FILE, LATE_GAME_SECONDS, LATE_PLOT_SECONDS,
                    LATE_TEST_SEASON, REPORTS_DIR)
from features import LABEL
from late_model import LateModel, blend_weight, blended_probability, sigmoid

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GRAY, INK, MUTED = "#257de0", "#f47230", "#999999", "#191919", "#666666"


def load_2025():
    df = pd.read_parquet(LATE_FILE)
    df = df[df["is_test"] == 1].reset_index(drop=True)
    late = LateModel()
    df["late_raw"] = late.raw_score(df, df["main_raw"])
    df["weight"] = blend_weight(df["qtr"], df["game_seconds_remaining"])
    df["main_wp"] = sigmoid(df["main_raw"])
    df["late_wp"] = sigmoid(df["late_raw"])
    df["final_wp"] = blended_probability(df["main_raw"], df["late_raw"], df["weight"])
    return df


def results_table(part, title):
    ok = part["wp"].notna() & part["vegas_wp"].notna()
    part = part[ok]
    y = part[LABEL]
    rows = {"Main model alone": part["main_wp"], "Main + late-game model": part["final_wp"],
            "nflverse wp": part["wp"], "nflverse vegas_wp": part["vegas_wp"]}
    print(f"\n{title}: {len(part):,} plays from {part['game_id'].nunique()} games")
    print(f"  {'Model':<26}{'Log loss':>9}{'Accuracy':>10}")
    out = {}
    for name, p in rows.items():
        out[name] = {"log_loss": round(log_loss(y, p, labels=[0, 1]), 4),
                     "accuracy": round(accuracy_score(y, p > 0.5), 3)}
        print(f"  {name:<26}{out[name]['log_loss']:9.4f}{out[name]['accuracy']:10.1%}")
    return out


def handoff_check(df):
    """How big is the switch from the main to the late-game model?
    Without blending, the whole difference would appear on the first play
    under 3:00. With blending it's spread over the plays from 3:30 to 3:00."""
    q4 = df[df["qtr"] == 4].sort_values(["game_id", "game_seconds_remaining"], ascending=[True, False])
    hard, smooth, has_zone_play = [], [], []
    for _, g in q4.groupby("game_id"):
        gap = (g["late_wp"] - g["main_wp"]).to_numpy()
        w = g["weight"].to_numpy()
        first_late = np.flatnonzero(g["game_seconds_remaining"].to_numpy() <= LATE_GAME_SECONDS)
        if not len(first_late):
            continue
        hard.append(abs(gap[first_late[0]]))
        # The hand-off's share of each play-to-play change: (change in w) x gap
        step = np.abs(np.diff(np.concatenate([[0.0], w])) * gap)
        smooth.append(step[: first_late[0] + 1].max())
        in_zone = (g["game_seconds_remaining"] > LATE_GAME_SECONDS) & \
                  (g["game_seconds_remaining"] < BLEND_START_SECONDS)
        has_zone_play.append(in_zone.any())
    hard, smooth = np.array(hard), np.array(smooth)
    print(f"\nHand-off at 3:00 (biggest single-play jump caused by switching models, {len(hard)} games):")
    print(f"  switching at once at 3:00:     average {hard.mean():.1%}, biggest {hard.max():.1%}")
    print(f"  blending from 3:30 to 3:00:    average {smooth.mean():.1%}, biggest {smooth.max():.1%}")
    print(f"  ({np.mean(has_zone_play):.0%} of games have a snap between 3:30 and 3:00. In the rest the\n"
          f"   clock ran straight through, so the switch still happens between two snaps.)")
    return {"hard_switch_avg": round(hard.mean(), 4), "hard_switch_max": round(hard.max(), 4),
            "blended_avg": round(smooth.mean(), 4), "blended_max": round(smooth.max(), 4),
            "games_with_snap_in_zone": round(float(np.mean(has_zone_play)), 3)}


def calibration_plot(part, path):
    bins = np.linspace(0, 1, 11)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":", label="perfect")
    series = [("Main model alone", "main_wp", BLUE, "o", "-"),
              ("Main + late-game model", "final_wp", ORANGE, "s", "-"),
              ("nflverse vegas_wp", "vegas_wp", GRAY, "^", "--")]
    for label, col, color, marker, ls in series:
        p = part[col].to_numpy()
        ok = ~np.isnan(p)
        idx = np.clip(np.digitize(p[ok], bins) - 1, 0, 9)
        y = part[LABEL].to_numpy()[ok]
        pred = [p[ok][idx == b].mean() for b in range(10) if (idx == b).sum() >= 20]
        real = [y[idx == b].mean() for b in range(10) if (idx == b).sum() >= 20]
        ax.plot(pred, real, color=color, marker=marker, ms=8, lw=2, ls=ls, label=label)
    ax.set_xlabel("Predicted win probability", color=MUTED)
    ax.set_ylabel("How often the team with the ball actually won", color=MUTED)
    ax.set_title(f"Late-game calibration, {LATE_TEST_SEASON}\n"
                 "(last 3:00 + overtime; on the dotted line = honest)", loc="left", color=INK, fontsize=11)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def biggest_changes(df, n=5):
    """The n games where the final answer differs most from the main model's."""
    df = df.assign(change=(df["final_wp"] - df["main_wp"]))
    top = df.loc[df["change"].abs().groupby(df["game_id"]).idxmax()]
    top = top.reindex(top["change"].abs().sort_values(ascending=False).index).head(n)
    print(f"\nThe {n} games where the late-game model changed the answer the most:")
    for _, r in top.iterrows():
        t = int(r["game_seconds_remaining"])
        when = f"{'OT' if r['qtr'] >= 5 else 'Q4'} {t // 60}:{t % 60:02d}"
        print(f"\n  {r['game_id']}  {when}  {r['posteam']} ball, score diff {int(r['score_differential']):+d}, "
              f"{int(r['down'])} & {int(r['ydstogo'])} at {int(r['yardline_100'])} yds from the end zone")
        print(f"  main model {r['main_wp']:.1%} -> with late-game model {r['final_wp']:.1%}. "
              f"{r['posteam']} {'won' if r[LABEL] else 'lost'}.")
        print(f"  play: {str(r['desc'])[:110]}")
    return list(top["game_id"])


def x_position(qtr, seconds_left):
    """Seconds since 5:00 left in Q4, continuing into overtime (10:00 period)."""
    return np.where(qtr >= 5, LATE_PLOT_SECONDS + 600 - seconds_left, LATE_PLOT_SECONDS - seconds_left)


def plot_games(df, games, path):
    fig, axes = plt.subplots(len(games), 1, figsize=(9, 2.3 * len(games)), squeeze=False)
    for ax, game_id in zip(axes[:, 0], games):
        g = df[df["game_id"] == game_id].sort_values(["qtr", "game_seconds_remaining"],
                                                     ascending=[True, False])
        home = g["home_team"].iloc[0]
        flip = g["posteam"] != home
        home_main = np.where(flip, 1 - g["main_wp"], g["main_wp"])
        home_final = np.where(flip, 1 - g["final_wp"], g["final_wp"])
        home_won = bool(g[LABEL].iloc[-1]) != bool(flip.iloc[-1])
        x = x_position(g["qtr"].to_numpy(), g["game_seconds_remaining"].to_numpy())
        has_ot = (g["qtr"] >= 5).any()
        ax.axvspan(LATE_PLOT_SECONDS - BLEND_START_SECONDS, LATE_PLOT_SECONDS - LATE_GAME_SECONDS,
                   color=GRAY, alpha=0.15, lw=0)
        ax.axvline(LATE_PLOT_SECONDS - LATE_GAME_SECONDS, color=MUTED, lw=0.8, ls=":")
        ax.axhline(0.5, color=GRAY, lw=0.6)
        ax.plot(x, home_main, color=BLUE, lw=2, ls="--", marker="o", ms=4,
                drawstyle="steps-post", label="Main model alone")
        ax.plot(x, home_final, color=ORANGE, lw=2, marker="s", ms=4,
                drawstyle="steps-post", label="Main + late-game model")
        if has_ot:
            ax.axvline(LATE_PLOT_SECONDS, color=MUTED, lw=0.8)
        if has_ot:   # less room per minute: fewer labels
            ticks, labels = [0, 120, 300, 600, 900], ["5:00", "3:00", "0:00", "OT 5:00", "OT 0:00"]
        else:
            ticks, labels = [0, 90, 120, 240, 300], ["5:00", "3:30", "3:00", "1:00", "0:00"]
        ax.set_xticks(ticks, labels)
        ax.set_xlim(0, (LATE_PLOT_SECONDS + 600) if has_ot else LATE_PLOT_SECONDS)
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        away = g["away_team"].iloc[0]
        ax.set_title(f"{game_id}: {home} (home) win probability. {home if home_won else away} won.",
                     loc="left", fontsize=10, color=INK)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8)
    axes[0, 0].legend(frameon=False, loc="upper left", fontsize=8, ncol=2)
    fig.suptitle(f"Last 5 minutes, {LATE_TEST_SEASON} (gray band: hand-off from 3:30 to 3:00)",
                 x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    df = load_2025()
    late = df[df["in_late_window"] == 1]
    results = {"late_window": results_table(
        late, f"{LATE_TEST_SEASON}, last 3:00 of Q4 + overtime (lower log loss is better)")}
    in_sample = log_loss(late[LABEL], sigmoid(late["main_raw_in_sample"]))
    print(f"  (The saved main model trained on these 2025 games, so its own score here would be "
          f"{in_sample:.4f}: too good to be fair.)")
    zone = df[(df["qtr"] == 4) & (df["game_seconds_remaining"] > LATE_GAME_SECONDS)
              & (df["game_seconds_remaining"] <= BLEND_START_SECONDS)]
    results["handoff_zone"] = results_table(zone, f"{LATE_TEST_SEASON}, hand-off zone 3:30-3:00")
    results["handoff_jump"] = handoff_check(df)

    REPORTS_DIR.mkdir(exist_ok=True)
    calibration_plot(late, REPORTS_DIR / "late_calibration.png")
    games = biggest_changes(df)
    plot_games(df, games, REPORTS_DIR / "late_games.png")
    results["biggest_change_games"] = games
    (REPORTS_DIR / "late_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\nSaved reports/late_calibration.png, reports/late_games.png, reports/late_results.json")


if __name__ == "__main__":
    main()
