"""Train an LSTM that learns a small CORRECTION to the XGBoost model.

XGBoost looks at one play. The LSTM reads the last 10 plays (src/sequences.py)
and adds a correction to XGBoost's raw score (the log-odds):

    win probability = sigmoid(XGBoost raw score + LSTM correction)

XGBoost stays frozen; only the LSTM learns. Like boosting, the LSTM only has to
learn what XGBoost gets wrong.

Run (after src/train.py and src/sequences.py):  python src/train_lstm.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from features import LABEL
from sequences import Scaler
from train import split_by_game

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
SCALER_FILE = MODEL_DIR / "lstm_scaler.json"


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
        splits[name] = {"df": part, "X": scaler.transform(X[rows]),
                        "y": part[LABEL].to_numpy(dtype=np.float32)}
    return splits, scaler


def main():
    splits, scaler = load_splits()
    for name, s in splits.items():
        print(f"{name:<5} {s['df']['game_id'].nunique():4} games  {len(s['y']):7,} plays")
    MODEL_DIR.mkdir(exist_ok=True)
    scaler.save(SCALER_FILE)
    print(f"Saved scaling values to {SCALER_FILE}")


if __name__ == "__main__":
    main()
