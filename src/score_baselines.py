"""Save the frozen models' predictions for every play, for the LSTM step.

  xgb_raw    XGBoost's raw score (log-odds, before the sigmoid) from models/wp_model.json
  logreg_wp  logistic regression win probability (for the comparison table)

Why a separate step? On macOS, XGBoost and PyTorch each bring their own copy of
OpenMP (a library for running work on many CPU cores). Loading both in the same
Python program crashes or freezes. So XGBoost runs here, and train_lstm.py only
reads the saved numbers.

Run (after src/train.py):  python src/score_baselines.py
Output: data/baseline_scores.parquet (one row per row of data/features.parquet)
"""

from pathlib import Path

import joblib
import pandas as pd
import xgboost as xgb

from features import FEATURES

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
OUTPUT_FILE = DATA_DIR / "baseline_scores.parquet"


def main():
    df = pd.read_parquet(DATA_DIR / "features.parquet")

    booster = xgb.Booster()
    booster.load_model(MODEL_DIR / "wp_model.json")
    logreg = joblib.load(MODEL_DIR / "logreg.joblib")

    scores = pd.DataFrame({
        "game_id": df["game_id"],
        "play_id": df["play_id"],
        "xgb_raw": booster.predict(xgb.DMatrix(df[FEATURES]), output_margin=True),
        "logreg_wp": logreg.predict_proba(df[FEATURES])[:, 1],
    })
    scores.to_parquet(OUTPUT_FILE, index=False)
    print(f"Saved XGBoost and logistic regression scores for {len(scores):,} plays "
          f"to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
