"""Step 3: Train win probability models and see how good they are.

Run:  python src/train.py
Input:  data/features.parquet
Output: models/logreg.joblib, models/wp_model.json, models/test_games.txt
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from features import FEATURES, LABEL
from training_data import season_weights

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "features.parquet"
MODEL_DIR = ROOT / "models"

SEED = 42  # fixed random seed so results are the same every run


def split_by_game(df: pd.DataFrame, test_size=0.2):
    """Put 80% of GAMES in train and 20% in test. All plays from one game stay together."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=SEED)
    train_idx, test_idx = next(splitter.split(df, groups=df["game_id"]))
    return df.iloc[train_idx], df.iloc[test_idx]


def score(name, y_true, prob):
    """Print log loss (lower = better) and accuracy (higher = better)."""
    ll = log_loss(y_true, prob)
    acc = accuracy_score(y_true, prob > 0.5)
    print(f"{name:<28} log loss: {ll:.4f}   accuracy: {acc:.1%}")


def main():
    df = pd.read_parquet(DATA_FILE)
    train, test = split_by_game(df)

    # Safety check: no game appears in both sets
    assert set(train["game_id"]).isdisjoint(test["game_id"])
    print(f"Train: {len(train):,} plays from {train['game_id'].nunique()} games")
    print(f"Test:  {len(test):,} plays from {test['game_id'].nunique()} games\n")

    X_train, y_train = train[FEATURES], train[LABEL]
    X_test, y_test = test[FEATURES], test[LABEL]

    # --- Model 1: Logistic regression (simple baseline) ---
    # StandardScaler puts every feature on a similar scale, which helps it learn
    logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    # Recent seasons count more (see SEASON_WEIGHT_DECAY in config.py)
    logreg.fit(X_train, y_train, logisticregression__sample_weight=season_weights(train["season"]))
    logreg_prob = logreg.predict_proba(X_test)[:, 1]

    # --- Model 2: XGBoost (many small decision trees) ---
    # Hold out some TRAINING games as a "validation" set. XGBoost keeps adding
    # trees only while the validation score improves ("early stopping").
    # The test set stays untouched until the very end.
    fit, val = split_by_game(train)
    xgb = XGBClassifier(
        n_estimators=2000,         # upper limit; early stopping picks the real number
        learning_rate=0.03,        # how much each tree adds
        max_depth=3,               # shallow trees = less overfitting
        min_child_weight=50,       # each leaf must cover lots of plays
        subsample=0.8,             # each tree sees a random 80% of rows
        colsample_bytree=0.8,      # ...and a random 80% of features
        eval_metric="logloss",
        early_stopping_rounds=50,  # stop after 50 trees with no improvement
        random_state=SEED,
    )
    xgb.fit(fit[FEATURES], fit[LABEL], sample_weight=season_weights(fit["season"]),
            eval_set=[(val[FEATURES], val[LABEL])], verbose=False)
    print(f"XGBoost stopped at {xgb.best_iteration + 1} trees\n")
    xgb_prob = xgb.predict_proba(X_test)[:, 1]

    # --- Compare on the test games, against nflverse's own models ---
    # wp = nflverse model without the Vegas line; vegas_wp = with it.
    # (Only plays where nflverse has a value, so everyone is scored on the same plays.)
    ok = (test["wp"].notna() & test["vegas_wp"].notna()).to_numpy()
    print(f"Results on {ok.sum():,} test plays:")
    score("Logistic regression", y_test[ok], logreg_prob[ok])
    score("XGBoost", y_test[ok], xgb_prob[ok])
    score("nflverse wp", y_test[ok], test["wp"][ok])
    score("nflverse vegas_wp", y_test[ok], test["vegas_wp"][ok])

    # --- Save models so the notebook and the live tracker can use them ---
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(logreg, MODEL_DIR / "logreg.joblib")
    # wp_model.json is the model the live tracker (src/live.py) loads.
    # Early stopping kept training a bit past the best tree, so we save only
    # the trees up to the best one: smaller file, and no doubt about which
    # trees make the prediction.
    best_trees = xgb.get_booster()[: xgb.best_iteration + 1]
    best_trees.save_model(MODEL_DIR / "wp_model.json")
    (MODEL_DIR / "test_games.txt").write_text("\n".join(sorted(test["game_id"].unique())))
    print(f"\nSaved models to {MODEL_DIR}")


if __name__ == "__main__":
    main()
