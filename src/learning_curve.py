"""Learning curve: would even more data still help the LSTM?

Trains the LSTM correction on 25%, 50%, 75% and 100% of the training games and
measures XGBoost + LSTM log loss on the test games. If the line is still going
down at 100%, more data would probably help; if it has flattened, it won't much.

Each size is trained with 3 different random seeds (different games picked and a
different starting point), because one run can be lucky or unlucky. XGBoost
stays the full model the whole time.

Run (after src/train_lstm.py):  python src/learning_curve.py
Output: reports/learning_curve_lstm.png, reports/learning_curve_lstm.json
"""

import json

import matplotlib
import numpy as np
from sklearn.metrics import log_loss

from config import REPORTS_DIR
from lstm_model import pick_device, predict_corrections, sigmoid
from train_lstm import load_splits, train

matplotlib.use("Agg")   # draw to a file, no window needed
import matplotlib.pyplot as plt  # noqa: E402

FRACTIONS = [0.25, 0.5, 0.75, 1.0]
SEEDS = [0, 1, 2]
BLUE, AQUA, INK, MUTED = "#257de0", "#00b894", "#191919", "#666666"


def subset(split, games):
    """Only the plays from these games."""
    keep = split["df"]["game_id"].isin(games).to_numpy()
    return {key: (value[keep] if key != "df" else value[keep]) for key, value in split.items()}


def main():
    splits, _ = load_splits()
    device = pick_device()
    test = splits["test"]
    xgb_alone = log_loss(test["y"], sigmoid(test["xgb"]))
    all_games = np.array(sorted(splits["fit"]["df"]["game_id"].unique()))
    print(f"XGBoost alone on the test games: {xgb_alone:.4f}\n")

    results = {f: [] for f in FRACTIONS}
    for seed in SEEDS:
        # Shuffle the games once per seed; bigger subsets contain the smaller ones
        order = np.random.default_rng(seed).permutation(all_games)
        for fraction in FRACTIONS:
            games = order[: round(fraction * len(order))]
            part = dict(splits, fit=subset(splits["fit"], games))
            model = train(part, device, seed=seed, verbose=False)
            combined = sigmoid(test["xgb"] + predict_corrections(model, test["X"]))
            score = log_loss(test["y"], combined)
            results[fraction].append(score)
            print(f"seed {seed}  {fraction:4.0%} of games ({len(games):5,})  "
                  f"test log loss {score:.4f}", flush=True)

    n_games = [round(f * len(all_games)) for f in FRACTIONS]
    means = [np.mean(results[f]) for f in FRACTIONS]
    print("\nAverage over seeds:")
    for f, n, m in zip(FRACTIONS, n_games, means):
        spread = max(results[f]) - min(results[f])
        print(f"  {f:4.0%} ({n:5,} games)  XGBoost + LSTM {m:.4f}  "
              f"(range {spread:.4f})  vs XGBoost alone {xgb_alone:.4f}")

    # --- Plot
    REPORTS_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    lows = [min(results[f]) for f in FRACTIONS]
    highs = [max(results[f]) for f in FRACTIONS]
    ax.fill_between(n_games, lows, highs, color=AQUA, alpha=0.15, lw=0)
    ax.plot(n_games, means, color=AQUA, lw=1.5, marker="o", ms=6, label="XGBoost + LSTM (average of 3 runs)")
    ax.axhline(xgb_alone, color=BLUE, lw=1.5, ls="--", label="XGBoost alone")
    for n, m in zip(n_games, means):
        ax.annotate(f"{m:.4f}", (n, m), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=9, color=INK)
    ax.set_xlabel("Training games given to the LSTM", color=MUTED)
    ax.set_ylabel("Test log loss (lower is better)", color=MUTED)
    ax.set_title("Does the LSTM keep improving with more games?", loc="left", color=INK)
    ax.set_xticks(n_games, [f"{n:,}\n({f:.0%})" for n, f in zip(n_games, FRACTIONS)])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    path = REPORTS_DIR / "learning_curve_lstm.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)

    (REPORTS_DIR / "learning_curve_lstm.json").write_text(json.dumps({
        "xgboost_alone": round(xgb_alone, 4),
        "points": [{"fraction": f, "games": n, "test_log_loss_by_seed": [round(x, 4) for x in results[f]],
                    "average": round(float(m), 4)} for f, n, m in zip(FRACTIONS, n_games, means)],
    }, indent=2) + "\n")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
