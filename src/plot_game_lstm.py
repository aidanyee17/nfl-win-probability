"""Plot XGBoost alone vs XGBoost + LSTM for one game, to see where they differ.

Run (after src/train_lstm.py):
    python src/plot_game_lstm.py                          # default: 2022_13_DEN_BAL
    python src/plot_game_lstm.py --game 2022_10_MIN_BUF
Output: reports/game_<game_id>_lstm.png
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from lstm_model import load_baseline_scores, load_lstm, predict_corrections, sigmoid
from sequences import Scaler

matplotlib.use("Agg")   # draw to a file, no window needed
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
BLUE, AQUA, INK, MUTED = "#257de0", "#00b894", "#191919", "#666666"


def game_probabilities(game_id):
    """Home team's win probability, play by play, from both models."""
    df = pd.read_parquet(DATA_DIR / "features.parquet")
    seq = np.load(DATA_DIR / "sequences.npz", allow_pickle=True)
    rows = np.flatnonzero(df["game_id"].to_numpy() == game_id)
    if len(rows) == 0:
        raise SystemExit(f"No plays found for {game_id}")
    game = df.iloc[rows].reset_index(drop=True)

    X = Scaler.load(MODEL_DIR / "lstm_scaler.json").transform(seq["X"][rows])
    xgb_raw = load_baseline_scores(game)["xgb_raw"].to_numpy(dtype=np.float32)
    corrections = predict_corrections(load_lstm(), X)

    # Both models predict for the team with the ball; flip to the home team's view
    home_has_ball = (game["posteam"] == game["home_team"]).to_numpy()
    def home_view(p):
        return np.where(home_has_ball, p, 1 - p)
    game["XGBoost alone"] = home_view(sigmoid(xgb_raw))
    game["XGBoost + LSTM"] = home_view(sigmoid(xgb_raw + corrections))
    return game


def plot(game, path):
    home, away = game["home_team"].iloc[0], game["away_team"].iloc[0]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(game.index, game["XGBoost alone"], "--", color=BLUE, lw=1.5, label="XGBoost alone")
    ax.plot(game.index, game["XGBoost + LSTM"], color=AQUA, lw=1.5, label="XGBoost + LSTM")
    # Shade where they disagree
    ax.fill_between(game.index, game["XGBoost alone"], game["XGBoost + LSTM"],
                    color=AQUA, alpha=0.15, lw=0)

    ax.axhline(0.5, color="#cccccc", lw=0.8, zorder=0)
    starts = game.groupby("qtr").head(1)
    for i, q in zip(starts.index[1:], starts["qtr"].iloc[1:]):
        ax.axvline(i, color="#e5e5e5", lw=0.8, zorder=0)
        ax.text(i + 1, 0.98, "OT" if q == 5 else f"Q{int(q)}", color=MUTED, fontsize=9, va="top")

    ax.set_ylim(0, 1)
    ax.set_xlim(0, len(game) - 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.set_xlabel("Play number", color=MUTED)
    ax.set_ylabel(f"{home} win probability", color=MUTED)
    ax.set_title(f"{away} at {home} ({game['game_id'].iloc[0]}): XGBoost alone vs XGBoost + LSTM",
                 loc="left", color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", default="2022_13_DEN_BAL", help="nflverse game_id")
    args = parser.parse_args()

    game = game_probabilities(args.game)
    REPORTS_DIR.mkdir(exist_ok=True)
    path = REPORTS_DIR / f"game_{args.game}_lstm.png"
    plot(game, path)

    gap = (game["XGBoost + LSTM"] - game["XGBoost alone"]).abs()
    i = gap.idxmax()
    print(f"Saved {path}")
    print(f"Average difference: {gap.mean():.1%}. Biggest: {gap.max():.1%} on play {i}: "
          f"{game.loc[i, 'desc'][:80]}")


if __name__ == "__main__":
    main()
