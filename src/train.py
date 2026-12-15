"""Step 3: Train win probability models and see how good they are.

Run:  python src/train.py
Input:  data/features.parquet
Output: models/logreg.joblib, models/wp_model.json

Games are split with splits/ (see training_data.py): the test and validation
games are fixed lists, and every other game (2006-2025) is training data.
"""

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from features import FEATURES, LABEL
from config import FEATURES_FILE as DATA_FILE
from config import MODEL_DIR
from training_data import season_weights, split_games

SEED = 42  # fixed random seed so results are the same every run

# XGBoost settings, shared with score_baselines.py (its fold models must match)
XGB_PARAMS = dict(
    learning_rate=0.03,        # how much each tree adds
    max_depth=3,               # shallow trees = less overfitting
    min_child_weight=50,       # each leaf must cover lots of plays
    subsample=0.8,             # each tree sees a random 80% of rows
    colsample_bytree=0.8,      # ...and a random 80% of features
    eval_metric="logloss",
    random_state=SEED,
)


def score(name, y_true, prob):
    """Print log loss (lower = better) and accuracy (higher = better)."""
    ll = log_loss(y_true, prob)
    acc = accuracy_score(y_true, prob > 0.5)
    print(f"{name:<28} log loss: {ll:.4f}   accuracy: {acc:.1%}")


def main():
    df = pd.read_parquet(DATA_FILE)
    fit, val, test = split_games(df)
    train = pd.concat([fit, val])   # all non-test games

    # Safety check: no game appears in two sets
    assert set(train["game_id"]).isdisjoint(test["game_id"])
    assert set(fit["game_id"]).isdisjoint(val["game_id"])
    for name, part in [("Train", fit), ("Validation", val), ("Test", test)]:
        print(f"{name:<11} {len(part):8,} plays from {part['game_id'].nunique():5,} games "
              f"({part['season'].min()}-{part['season'].max()})")
    print()

    X_train, y_train = train[FEATURES], train[LABEL]
    X_test, y_test = test[FEATURES], test[LABEL]

    # --- Model 1: Logistic regression (simple baseline) ---
    # StandardScaler puts every feature on a similar scale, which helps it learn
    logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    # Recent seasons count more (see SEASON_WEIGHT_DECAY in config.py)
    logreg.fit(X_train, y_train, logisticregression__sample_weight=season_weights(train["season"]))
    logreg_prob = logreg.predict_proba(X_test)[:, 1]

    # --- Model 2: XGBoost (many small decision trees) ---
    # The validation games decide when to stop adding trees ("early stopping").
    # The test set stays untouched until the very end.
    xgb = XGBClassifier(
        n_estimators=2000,         # upper limit; early stopping picks the real number
        early_stopping_rounds=50,  # stop after 50 trees with no improvement
        **XGB_PARAMS,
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
    print(f"\nSaved models to {MODEL_DIR}")


if __name__ == "__main__":
    main()
