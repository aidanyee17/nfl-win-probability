"""Late-game plays: the last minutes of the 4th quarter, plus overtime.

Builds data/late_plays.parquet: every play with 5:00 or less left in the 4th
quarter or in overtime (2006-2025), with
  - the main model's features and label (from data/features.parquet),
  - the main model's raw score (log-odds). For training games this is the
    OUT-OF-FOLD score (score_baselines.py), from an XGBoost that never saw that
    game. That includes all of 2025, so the main model is tested fairly too.
  - in_late_window: 1 for plays with 3:00 or less left (or overtime). Only those
    train and test the late-game model; 3:30-3:00 is the hand-off zone and
    5:00-3:30 is only for charts.
  - is_test: 1 for 2025 plays. The late-game model never sees 2025.

Run (after src/score_baselines.py):  python src/late_features.py
"""

import numpy as np
import pandas as pd

from config import (FEATURES_FILE, LATE_FILE, LATE_GAME_SECONDS, LATE_PLOT_SECONDS,
                    LATE_TEST_SEASON, DATA_DIR)
from features import FEATURES, LABEL

BASELINE_SCORES_FILE = DATA_DIR / "baseline_scores.parquet"


def late_window(df):
    """Plays in the last LATE_PLOT_SECONDS of the 4th quarter, or in overtime."""
    return ((df["qtr"] == 4) & (df["game_seconds_remaining"] <= LATE_PLOT_SECONDS)) | (df["qtr"] >= 5)


def in_late_window(qtr, seconds_left):
    """The late-game model's own window: last 3:00 of Q4, or overtime."""
    return (qtr >= 5) | ((qtr == 4) & (seconds_left <= LATE_GAME_SECONDS))


def main():
    df = pd.read_parquet(FEATURES_FILE)
    df = df[late_window(df)].copy()

    scores = pd.read_parquet(BASELINE_SCORES_FILE, columns=["game_id", "play_id", "xgb_lstm", "xgb_raw"])
    df = df.merge(scores, on=["game_id", "play_id"], how="left", validate="one_to_one")
    if df["xgb_lstm"].isna().any():
        raise SystemExit("Missing main-model scores: run python src/score_baselines.py")
    df = df.rename(columns={"xgb_lstm": "main_raw",          # honest (out-of-fold) score
                            "xgb_raw": "main_raw_in_sample"})  # the saved model's score

    df["in_late_window"] = in_late_window(df["qtr"], df["game_seconds_remaining"]).astype(int)
    df["is_test"] = (df["season"] == LATE_TEST_SEASON).astype(int)

    df.to_parquet(LATE_FILE, index=False)
    late = df[df["in_late_window"] == 1]
    for name, part in [("train (2006-2024)", late[late["is_test"] == 0]),
                       (f"test ({LATE_TEST_SEASON})", late[late["is_test"] == 1])]:
        print(f"{name:<18} {part['game_id'].nunique():5,} games  {len(part):6,} late-game plays "
              f"({(part['qtr'] >= 5).mean():.0%} in overtime)")
    print(f"Saved {len(df):,} plays (incl. 5:00-3:00 for the hand-off and charts) to {LATE_FILE}")


if __name__ == "__main__":
    main()
