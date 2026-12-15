"""Save XGBoost's (and logistic regression's) predictions for every play, for the LSTM.

The LSTM learns XGBoost's MISTAKES, so it must only see XGBoost scores from a
model that never trained on that play. On its own training plays XGBoost looks
better than it really is, and the LSTM would learn the wrong corrections.

  xgb_raw    score from the full model (models/wp_model.json): used for
             validation/test games, and for live use
  xgb_oof    "out-of-fold" score for training games: the training games are
             split into 5 folds by game; XGBoost is trained on 4 folds and
             scores the 5th, so every training play is scored by a model that
             never saw its game
  xgb_lstm   what the LSTM uses: xgb_oof for training games, xgb_raw otherwise
  logreg_wp  logistic regression win probability (for the comparison table)

All scores are raw log-odds (before the sigmoid), except logreg_wp.

Why a separate step? On macOS, XGBoost and PyTorch each bring their own copy of
OpenMP (a library for running work on many CPU cores). Loading both in the same
Python program crashes or freezes. So XGBoost runs here, and train_lstm.py only
reads the saved numbers.

Run (after src/train.py):  python src/score_baselines.py
Output: data/baseline_scores.parquet (one row per row of data/features.parquet)
"""

import time

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

from config import DATA_DIR, FEATURES_FILE, MODEL_DIR
from features import FEATURES, LABEL
from train import XGB_PARAMS
from training_data import season_weights, split_games

OUTPUT_FILE = DATA_DIR / "baseline_scores.parquet"
N_FOLDS = 5


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def out_of_fold_scores(fit, n_trees):
    """Score every training play with an XGBoost model that never saw its game."""
    oof = np.zeros(len(fit), dtype=np.float32)
    folds = GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=0)
    for k, (train_idx, score_idx) in enumerate(folds.split(fit, groups=fit["game_id"]), start=1):
        began = time.time()
        part = fit.iloc[train_idx]
        # Same settings and number of trees as the full model, so the scores are alike
        model = xgb.XGBClassifier(n_estimators=n_trees, **XGB_PARAMS)
        model.fit(part[FEATURES], part[LABEL], sample_weight=season_weights(part["season"]))
        oof[score_idx] = model.predict(fit.iloc[score_idx][FEATURES], output_margin=True)
        print(f"  fold {k}/{N_FOLDS}: trained on {part['game_id'].nunique():,} games, "
              f"scored {fit.iloc[score_idx]['game_id'].nunique():,} ({time.time() - began:.0f}s)")
    return oof


def main():
    df = pd.read_parquet(FEATURES_FILE)
    fit, val, test = split_games(df)

    booster = xgb.Booster()
    booster.load_model(MODEL_DIR / "wp_model.json")
    n_trees = booster.num_boosted_rounds()
    logreg = joblib.load(MODEL_DIR / "logreg.joblib")

    scores = pd.DataFrame({
        "game_id": df["game_id"],
        "play_id": df["play_id"],
        "xgb_raw": booster.predict(xgb.DMatrix(df[FEATURES]), output_margin=True),
        "logreg_wp": logreg.predict_proba(df[FEATURES])[:, 1],
    })

    print(f"Out-of-fold XGBoost scores for {fit['game_id'].nunique():,} training games "
          f"({N_FOLDS} folds, {n_trees} trees each):")
    scores["xgb_oof"] = np.nan
    scores.loc[fit.index, "xgb_oof"] = out_of_fold_scores(fit, n_trees)
    scores["xgb_lstm"] = scores["xgb_oof"].fillna(scores["xgb_raw"])

    # How much "too good" do in-sample scores look?
    y = fit[LABEL]
    in_sample = log_loss(y, sigmoid(scores.loc[fit.index, "xgb_raw"]))
    out_of_fold = log_loss(y, sigmoid(scores.loc[fit.index, "xgb_oof"]))
    on_val = log_loss(val[LABEL], sigmoid(scores.loc[val.index, "xgb_raw"]))
    print(f"\nXGBoost log loss on training plays: in-sample {in_sample:.4f}, "
          f"out-of-fold {out_of_fold:.4f} (validation games: {on_val:.4f})")

    scores.to_parquet(OUTPUT_FILE, index=False)
    print(f"Saved scores for {len(scores):,} plays to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
