"""Train an LSTM that learns a small CORRECTION to the XGBoost model.

XGBoost looks at one play. The LSTM reads the last 10 plays (src/sequences.py)
and adds a correction to XGBoost's raw score (the log-odds):

    win probability = sigmoid(XGBoost raw score + LSTM correction)

XGBoost stays frozen; only the LSTM learns. Like boosting, the LSTM only has to
learn what XGBoost gets wrong. On training games it sees XGBoost's OUT-OF-FOLD
scores (score_baselines.py), so it learns XGBoost's real mistakes, not the
too-good scores XGBoost gives plays it trained on. Recent seasons count more
(SEASON_WEIGHT_DECAY in config.py).

Run (after src/train.py, src/sequences.py and src/score_baselines.py):
    python src/train_lstm.py                  train, then print the report
    python src/train_lstm.py --evaluate-only  just the report, using the saved LSTM

The report compares the models on the test games, saves a calibration plot to
reports/, and shows the plays where the LSTM changed XGBoost's answer the most.
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import torch
from sklearn.metrics import accuracy_score, log_loss
from torch import nn

from config import PBP_FILE, SEASONS
from features import LABEL
from lstm_model import (CorrectionLSTM, load_baseline_scores, load_lstm, pick_device,
                        predict_corrections, save_lstm, sigmoid)
from sequences import Scaler
from training_data import season_weights, split_games

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
SCALER_FILE = MODEL_DIR / "lstm_scaler.json"
REPORTS_DIR = ROOT / "reports"
OLD_RESULTS_FILE = REPORTS_DIR / "results_2021_2024.json"   # the original model, for comparison
RESULTS_FILE = REPORTS_DIR / "results.json"                 # this run

matplotlib.use("Agg")   # draw plots to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402

BLUE, AQUA, INK, MUTED = "#257de0", "#00b894", "#191919", "#666666"

SEED = 42
BATCH_SIZE = 512
LEARNING_RATE = 1e-3
MAX_EPOCHS = 20
# The LSTM can start memorizing the training games within an epoch, so we check
# the validation games every EVAL_EVERY batches instead of once an epoch.
EVAL_EVERY = 200
PATIENCE = 6          # stop after this many checks without a better validation score


def load_splits():
    """Same games as the XGBoost model: identical test games, and the same
    validation games XGBoost used for early stopping."""
    df = pd.read_parquet(DATA_DIR / "features.parquet")
    seq = np.load(DATA_DIR / "sequences.npz", allow_pickle=True)
    X = seq["X"]
    # sequences.npz is built row for row from features.parquet; make sure it still is
    if len(X) != len(df) or not (seq["play_id"] == df["play_id"].to_numpy()).all():
        raise SystemExit("data/sequences.npz is out of date: run python src/sequences.py")

    df["row"] = np.arange(len(df))
    fit, val, test = split_games(df)          # same games as train.py (splits/)

    # Scale using training games only, so nothing about val/test leaks in
    scaler = Scaler().fit(X[fit["row"].to_numpy()])
    splits = {}
    for name, part in [("fit", fit), ("val", val), ("test", test)]:
        rows = part["row"].to_numpy()
        scores = load_baseline_scores(part)
        splits[name] = {"df": part, "X": scaler.transform(X[rows]),
                        "y": part[LABEL].to_numpy(dtype=np.float32),
                        # frozen XGBoost log-odds: out-of-fold for training games,
                        # the full model for validation/test games
                        "xgb": scores["xgb_lstm"].to_numpy(dtype=np.float32),
                        "weight": season_weights(part["season"]),
                        "logreg": scores["logreg_wp"].to_numpy()}
    del X
    return splits, scaler


def val_log_loss(model, split):
    corrections = predict_corrections(model, split["X"])
    return log_loss(split["y"], sigmoid(split["xgb"] + corrections))


def train(splits, device, seed=SEED, verbose=True):
    """Train the LSTM correction with early stopping on the validation games."""
    say = print if verbose else (lambda *args, **kwargs: None)
    torch.manual_seed(seed)
    fit = splits["fit"]
    model = CorrectionLSTM(n_features=fit["X"].shape[2]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")   # log loss per play, from log-odds

    X = torch.from_numpy(fit["X"])
    xgb_score = torch.tensor(fit["xgb"])
    y = torch.tensor(fit["y"])
    weight = torch.tensor(fit["weight"])                # recent seasons count more
    generator = torch.Generator().manual_seed(seed)

    # Before training the combined model must equal XGBoost exactly
    start = val_log_loss(model, splits["val"])
    xgb_only = log_loss(splits["val"]["y"], sigmoid(splits["val"]["xgb"]))
    assert abs(start - xgb_only) < 1e-9, "zero-initialized model should equal XGBoost"
    say(f"Validation log loss before training (= XGBoost alone): {start:.4f}")

    best_loss, best_state, bad_checks, step = start, copy.deepcopy(model.state_dict()), 0, 0
    began = time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        order = torch.randperm(len(y), generator=generator)
        for i in range(0, len(order), BATCH_SIZE):
            model.train()
            batch = order[i:i + BATCH_SIZE]
            correction = model(X[batch].to(device))
            # XGBoost's score is a fixed number here: only the LSTM learns
            per_play = loss_fn(xgb_score[batch].to(device) + correction, y[batch].to(device))
            w = weight[batch].to(device)
            loss = (per_play * w).sum() / w.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step += 1
            if step % EVAL_EVERY:
                continue

            # --- Early stopping check on the validation games
            loss = val_log_loss(model, splits["val"])
            better = loss < best_loss - 1e-5
            say(f"epoch {epoch} step {step:4}  validation log loss {loss:.4f}"
                  f"{'  <- best so far' if better else ''}")
            if better:
                best_loss, best_state, bad_checks = loss, copy.deepcopy(model.state_dict()), 0
            else:
                bad_checks += 1
                if bad_checks >= PATIENCE:
                    say(f"No improvement in {PATIENCE} checks: stopping "
                          f"({time.time() - began:.0f}s). Keeping the best version.")
                    model.load_state_dict(best_state)
                    return model

    model.load_state_dict(best_state)
    return model


# ---------- Report ----------

def comparison_table(test, xgb_wp, combined_wp):
    """Test results for every model, next to the original 2021-2024 model's."""
    y = test["y"]
    rows = [
        ("Logistic regression", test["logreg"]),
        ("XGBoost alone", xgb_wp),
        ("XGBoost + LSTM", combined_wp),
        ("nflverse wp", test["df"]["wp"].to_numpy()),
        ("nflverse vegas_wp", test["df"]["vegas_wp"].to_numpy()),
    ]
    # Score everyone on the same plays (a few plays could lack nflverse values)
    ok = ~np.isnan(rows[3][1]) & ~np.isnan(rows[4][1])
    results = {name: {"log_loss": round(float(log_loss(y[ok], prob[ok])), 4),
                      "accuracy": round(float(accuracy_score(y[ok], prob[ok] > 0.5)), 3)}
               for name, prob in rows}
    old = json.loads(OLD_RESULTS_FILE.read_text())["results"]

    seasons = f"{SEASONS[0]}-{SEASONS[-1]}"
    print(f"\nResults on {ok.sum():,} plays from {test['df']['game_id'].nunique()} test games "
          f"(lower log loss is better):")
    print(f"  {'':<22} {'Old: 2021-2024 data':^21}   {f'New: {seasons} data':^21}")
    print(f"  {'Model':<22} {'Log loss':>10} {'Accuracy':>10}   {'Log loss':>10} {'Accuracy':>10}   Change")
    for name, new in results.items():
        before = old[name]
        change = new["log_loss"] - before["log_loss"]
        print(f"  {name:<22} {before['log_loss']:10.4f} {before['accuracy']:10.1%}   "
              f"{new['log_loss']:10.4f} {new['accuracy']:10.1%}   "
              f"{'same' if name.startswith('nflverse') else f'{change:+.4f}'}")
    print("  (nflverse's models don't change: they're the same test plays. "
          "wp has no betting line; vegas_wp does, like ours.)")

    RESULTS_FILE.write_text(json.dumps({
        "description": f"Trained on {seasons} ({test['df']['game_id'].nunique()} test games "
                       "from splits/test_games.txt)",
        "test_plays": int(ok.sum()), "results": results}, indent=2) + "\n")


def calibration_plot(y, xgb_wp, combined_wp, path):
    """If a model says 70%, does that team win about 70% of the time?"""
    bins = np.linspace(0, 1, 11)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], color="#cccccc", lw=1, zorder=0)
    ax.text(0.97, 0.91, "perfect", color=MUTED, fontsize=9, ha="right", rotation=45)
    for name, prob, color, style in [("XGBoost alone", xgb_wp, BLUE, "--"),
                                     ("XGBoost + LSTM", combined_wp, AQUA, "-")]:
        which = np.clip(np.digitize(prob, bins) - 1, 0, 9)
        predicted = [prob[which == b].mean() for b in range(10) if (which == b).any()]
        actual = [y[which == b].mean() for b in range(10) if (which == b).any()]
        ax.plot(predicted, actual, style, color=color, lw=1.5, marker="o", ms=5, label=name)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_xlabel("Predicted win probability", color=MUTED)
    ax.set_ylabel("How often that team actually won", color=MUTED)
    ax.set_title("Calibration on test games", loc="left", color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\nSaved calibration plot to {path}")


def biggest_changes(test, xgb_wp, combined_wp, corrections, n=5):
    """The plays where the LSTM moved XGBoost's answer the most, with the plays before."""
    pbp = pd.read_parquet(PBP_FILE,
                          columns=["game_id", "play_id", "order_sequence", "posteam", "desc"])
    pbp = pbp[pbp["posteam"].notna()].sort_values(["game_id", "order_sequence"])

    change = combined_wp - xgb_wp
    print(f"\nThe {n} plays where the LSTM changed XGBoost's answer the most:")
    for i in np.argsort(-np.abs(change))[:n]:
        play = test["df"].iloc[i]
        game = pbp[pbp["game_id"] == play["game_id"]].reset_index(drop=True)
        k = game.index[game["play_id"] == play["play_id"]][0]
        clock = int(play["game_seconds_remaining"])
        print(f"\n  {play['game_id']}  Q{int(play['qtr'])}  {play['posteam']} ball, "
              f"score diff {int(play['score_differential']):+d}, "
              f"{clock // 60}:{clock % 60:02d} left in game")
        print(f"  XGBoost {xgb_wp[i]:.1%} -> with LSTM {combined_wp[i]:.1%} "
              f"(correction {corrections[i]:+.2f} log-odds). "
              f"{play['posteam']} {'won' if play[LABEL] else 'lost'}.")
        print("  Plays leading up to it:")
        for _, prev in game.iloc[max(0, k - 3):k + 1].iterrows():
            marker = "now ->" if prev["play_id"] == play["play_id"] else "      "
            print(f"    {marker} [{prev['posteam']}] {prev['desc'][:95]}")


def evaluate(model, splits):
    test = splits["test"]
    corrections = predict_corrections(model, test["X"])
    xgb_wp = sigmoid(test["xgb"])
    combined_wp = sigmoid(test["xgb"] + corrections)

    comparison_table(test, xgb_wp, combined_wp)

    change = np.abs(combined_wp - xgb_wp)
    print(f"\nHow big are the LSTM's corrections (test plays)?")
    print(f"  average size: {np.abs(corrections).mean():.3f} log-odds, "
          f"{change.mean():.2%} win probability")
    print(f"  90% of plays changed by less than {np.quantile(change, 0.9):.2%}; "
          f"biggest change {change.max():.1%}")

    REPORTS_DIR.mkdir(exist_ok=True)
    calibration_plot(test["y"], xgb_wp, combined_wp, REPORTS_DIR / "calibration_lstm.png")
    biggest_changes(test, xgb_wp, combined_wp, corrections)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate-only", action="store_true",
                        help="skip training; report on the saved models/wp_lstm.pt")
    args = parser.parse_args()

    splits, scaler = load_splits()
    for name, s in splits.items():
        print(f"{name:<5} {s['df']['game_id'].nunique():4} games  {len(s['y']):7,} plays")

    if args.evaluate_only:
        model = load_lstm()
    else:
        device = pick_device()
        print(f"Training on: {device}")
        model = train(splits, device)
        MODEL_DIR.mkdir(exist_ok=True)
        scaler.save(SCALER_FILE)
        save_lstm(model.cpu())
        print(f"Saved the LSTM to {MODEL_DIR / 'wp_lstm.pt'} "
              f"and scaling values to {SCALER_FILE}")

    evaluate(model.cpu(), splits)


if __name__ == "__main__":
    main()
