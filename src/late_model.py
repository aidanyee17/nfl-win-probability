"""Load the late-game model and turn its output into a win probability.

Two ways to build it (train_late.py keeps whichever does better):
  correction: sits ON TOP of the main model, like the LSTM. It reads the main
              model's raw score (log-odds) and learns a small correction:
                  late win prob = sigmoid(main raw score + correction)
  separate:   its own model from scratch: late win prob = sigmoid(its raw score)

Hand-off: so the win probability doesn't jump at 3:00, the two models are
blended between 3:30 and 3:00 left in the 4th quarter:
    final = (1 - w) * main win prob + w * late win prob
with w sliding from 0 (3:30) to 1 (3:00). From 3:00 on, and in overtime, w = 1.

No PyTorch here, only XGBoost (the two can't share a program on macOS).
"""

import json

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from config import BLEND_START_SECONDS, LATE_GAME_SECONDS, LATE_MODEL_FILE

INFO_FILE = LATE_MODEL_FILE.with_name("wp_late_info.json")   # which approach + inputs


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def blend_weight(qtr, seconds_left):
    """How much the late-game model counts (0 to 1). Works on numbers or arrays.
    seconds_left: game_seconds_remaining (in the 4th quarter = the quarter clock)."""
    qtr, seconds_left = np.asarray(qtr), np.asarray(seconds_left, dtype=float)
    ramp = (BLEND_START_SECONDS - seconds_left) / (BLEND_START_SECONDS - LATE_GAME_SECONDS)
    return np.where(qtr >= 5, 1.0, np.where(qtr == 4, np.clip(ramp, 0.0, 1.0), 0.0))


def blended_probability(main_raw, late_raw, weight):
    """Final win probability: main model, late-game model, or a mix of both."""
    weight = np.asarray(weight, dtype=float)
    return (1 - weight) * sigmoid(np.asarray(main_raw, dtype=float)) + \
        weight * sigmoid(np.asarray(late_raw, dtype=float))


def model_inputs(approach, features):
    """The correction model also gets the main model's raw score as an input."""
    return features + ["main_raw"] if approach == "correction" else list(features)


def late_raw_score(model, approach, X, main_raw):
    """Late-game raw score (log-odds) for the rows of X (a DataFrame with the inputs).
    For the correction model this is main_raw + correction."""
    main_raw = np.asarray(main_raw, dtype=float)
    if approach == "correction":
        return model.predict(X, base_margin=main_raw, output_margin=True)
    return model.predict(X, output_margin=True)


def save_late_model(model, approach, features):
    model.get_booster().save_model(LATE_MODEL_FILE)
    INFO_FILE.write_text(json.dumps({"approach": approach, "inputs": model_inputs(approach, features)},
                                    indent=2) + "\n")


class LateModel:
    """The saved late-game model, ready to predict."""

    def __init__(self):
        if not LATE_MODEL_FILE.exists():
            raise FileNotFoundError(f"{LATE_MODEL_FILE} not found: run python src/train_late.py")
        info = json.loads(INFO_FILE.read_text())
        self.approach, self.inputs = info["approach"], info["inputs"]
        self.model = XGBClassifier()
        self.model.load_model(LATE_MODEL_FILE)

    def raw_score(self, rows: pd.DataFrame, main_raw):
        """rows: one row per play with the late inputs (main_raw is added here)."""
        X = rows.assign(main_raw=np.asarray(main_raw, dtype=float))[self.inputs]
        return late_raw_score(self.model, self.approach, X, main_raw)
