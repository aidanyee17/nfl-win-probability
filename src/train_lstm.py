"""Train an LSTM that learns a small CORRECTION to the XGBoost model.

XGBoost looks at one play. The LSTM reads the last 10 plays (src/sequences.py)
and adds a correction to XGBoost's raw score (the log-odds):

    win probability = sigmoid(XGBoost raw score + LSTM correction)

XGBoost stays frozen; only the LSTM learns. Like boosting, the LSTM only has to
learn what XGBoost gets wrong.

Run (after src/train.py, src/sequences.py and src/score_baselines.py):
    python src/train_lstm.py
"""

import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss
from torch import nn

from features import LABEL
from lstm_model import (CorrectionLSTM, load_baseline_scores, pick_device,
                        predict_corrections, save_lstm, sigmoid)
from sequences import Scaler
from train import split_by_game

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
SCALER_FILE = MODEL_DIR / "lstm_scaler.json"

SEED = 42
BATCH_SIZE = 512
LEARNING_RATE = 1e-3
MAX_EPOCHS = 20
# The LSTM starts memorizing the training games within about one epoch, so we
# check the validation games every EVAL_EVERY batches instead of once an epoch.
EVAL_EVERY = 50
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
    train, test = split_by_game(df)          # same seed as train.py -> same games
    fit, val = split_by_game(train)

    saved_test_games = set((MODEL_DIR / "test_games.txt").read_text().split())
    if set(test["game_id"]) != saved_test_games:
        raise SystemExit("Test games differ from models/test_games.txt: re-run src/train.py")

    # Scale using training games only, so nothing about val/test leaks in
    scaler = Scaler().fit(X[fit["row"].to_numpy()])
    splits = {}
    for name, part in [("fit", fit), ("val", val), ("test", test)]:
        rows = part["row"].to_numpy()
        scores = load_baseline_scores(part)
        splits[name] = {"df": part, "X": scaler.transform(X[rows]),
                        "y": part[LABEL].to_numpy(dtype=np.float32),
                        "xgb": scores["xgb_raw"].to_numpy(dtype=np.float32),  # frozen XGBoost log-odds
                        "logreg": scores["logreg_wp"].to_numpy()}
    return splits, scaler


def val_log_loss(model, split):
    corrections = predict_corrections(model, split["X"])
    return log_loss(split["y"], sigmoid(split["xgb"] + corrections))


def train(splits, device):
    """Train the LSTM correction with early stopping on the validation games."""
    torch.manual_seed(SEED)
    fit = splits["fit"]
    model = CorrectionLSTM(n_features=fit["X"].shape[2]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.BCEWithLogitsLoss()   # log loss, computed from log-odds

    X = torch.tensor(fit["X"])
    xgb_score = torch.tensor(fit["xgb"])
    y = torch.tensor(fit["y"])
    generator = torch.Generator().manual_seed(SEED)

    # Before training the combined model must equal XGBoost exactly
    start = val_log_loss(model, splits["val"])
    xgb_only = log_loss(splits["val"]["y"], sigmoid(splits["val"]["xgb"]))
    assert abs(start - xgb_only) < 1e-9, "zero-initialized model should equal XGBoost"
    print(f"Validation log loss before training (= XGBoost alone): {start:.4f}")

    best_loss, best_state, bad_checks, step = start, copy.deepcopy(model.state_dict()), 0, 0
    began = time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        order = torch.randperm(len(y), generator=generator)
        for i in range(0, len(order), BATCH_SIZE):
            model.train()
            batch = order[i:i + BATCH_SIZE]
            correction = model(X[batch].to(device))
            # XGBoost's score is a fixed number here: only the LSTM learns
            loss = loss_fn(xgb_score[batch].to(device) + correction, y[batch].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step += 1
            if step % EVAL_EVERY:
                continue

            # --- Early stopping check on the validation games
            loss = val_log_loss(model, splits["val"])
            better = loss < best_loss - 1e-5
            print(f"epoch {epoch} step {step:4}  validation log loss {loss:.4f}"
                  f"{'  <- best so far' if better else ''}")
            if better:
                best_loss, best_state, bad_checks = loss, copy.deepcopy(model.state_dict()), 0
            else:
                bad_checks += 1
                if bad_checks >= PATIENCE:
                    print(f"No improvement in {PATIENCE} checks: stopping "
                          f"({time.time() - began:.0f}s). Keeping the best version.")
                    model.load_state_dict(best_state)
                    return model

    model.load_state_dict(best_state)
    return model


def main():
    splits, scaler = load_splits()
    for name, s in splits.items():
        print(f"{name:<5} {s['df']['game_id'].nunique():4} games  {len(s['y']):7,} plays")

    device = pick_device()
    print(f"Training on: {device}")
    model = train(splits, device)

    MODEL_DIR.mkdir(exist_ok=True)
    scaler.save(SCALER_FILE)
    save_lstm(model.cpu())
    print(f"Saved the LSTM to {MODEL_DIR / 'wp_lstm.pt'} and scaling values to {SCALER_FILE}")


if __name__ == "__main__":
    main()
