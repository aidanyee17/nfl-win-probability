"""Train the late-game model (last 3:00 of the 4th quarter, plus overtime).

Trains four versions, each 5 times with different random seeds (one run can be
lucky), and compares them:
  correction                on top of the main model (main raw score + correction)
  correction, no momentum   same, without the momentum features
  separate                  its own model from scratch
  separate, no momentum

Which one to keep is decided on VALIDATION games (the fixed 2021-2024
validation + test games in splits/), never on 2025. 2025 is only for reporting.

Then: feature importance for the kept model, and it's saved to models/wp_late.json.

Run (after src/late_features.py):  python src/train_late.py
"""

import json

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from xgboost import XGBClassifier

from config import LATE_FILE, LATE_TEST_SEASON, REPORTS_DIR
from features import FEATURES, LABEL
from late_features import LATE_FEATURES, LATE_INPUTS, MOMENTUM_FEATURES
from late_model import late_raw_score, model_inputs, save_late_model, sigmoid
from train import XGB_PARAMS
from training_data import read_games, season_weights

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEEDS = [42, 0, 1, 2, 3]   # 42 is the one we save
NO_MOMENTUM = [f for f in LATE_INPUTS if f not in MOMENTUM_FEATURES]
VERSIONS = {
    "correction": ("correction", LATE_INPUTS),
    "correction, no momentum": ("correction", NO_MOMENTUM),
    "separate": ("separate", LATE_INPUTS),
    "separate, no momentum": ("separate", NO_MOMENTUM),
}
BLUE, ORANGE, GRAY, INK, MUTED = "#257de0", "#f47230", "#999999", "#191919", "#666666"


def load():
    df = pd.read_parquet(LATE_FILE)
    df = df[df["in_late_window"] == 1]
    train, test = df[df["is_test"] == 0], df[df["is_test"] == 1]
    val_games = read_games("val_games.txt") | read_games("test_games.txt")
    is_val = train["game_id"].isin(val_games)
    return train[~is_val], train[is_val], test


def fit(approach, features, fit_df, val_df, seed):
    inputs = model_inputs(approach, features)
    model = XGBClassifier(n_estimators=2000, early_stopping_rounds=50,
                          **{**XGB_PARAMS, "random_state": seed})
    margin = {}
    if approach == "correction":   # start from the main model's answer
        margin = dict(base_margin=fit_df["main_raw"], base_margin_eval_set=[val_df["main_raw"]])
    model.fit(fit_df[inputs], fit_df[LABEL], sample_weight=season_weights(fit_df["season"]),
              eval_set=[(val_df[inputs], val_df[LABEL])], verbose=False, **margin)
    return model


def score(model, approach, features, part):
    raw = late_raw_score(model, approach, part[model_inputs(approach, features)], part["main_raw"])
    return log_loss(part[LABEL], sigmoid(raw))


def permutation_importance(model, approach, features, test, repeats=5):
    """How much worse does 2025 log loss get if we shuffle one feature (or a group)?
    Bigger = the model relies on it more."""
    inputs = model_inputs(approach, features)
    base = score(model, approach, features, test)
    rng = np.random.default_rng(0)
    groups = {f: [f] for f in inputs}
    groups["ALL momentum features together"] = [f for f in MOMENTUM_FEATURES if f in inputs]
    result = {}
    for name, cols in groups.items():
        if not cols:
            continue
        losses = []
        for _ in range(repeats):
            shuffled = test.copy()
            order = rng.permutation(len(test))
            for c in cols:   # shuffle the group's columns together (same row order)
                shuffled[c] = test[c].to_numpy()[order]
            if "main_raw" in cols and approach == "correction":
                continue   # main_raw is also the starting point; don't shuffle that
            losses.append(score(model, approach, features, shuffled))
        if losses:
            result[name] = float(np.mean(losses) - base)
    return result


def group_of(feature):
    if feature in MOMENTUM_FEATURES:
        return "momentum"
    if feature in LATE_FEATURES:
        return "late-game situation"
    if feature == "main_raw":
        return "main model's score"
    return "main model's features"


def importance_chart(gain, perm, path, title):
    feats = sorted(gain, key=gain.get)
    colors = {"momentum": ORANGE, "late-game situation": BLUE,
              "main model's features": "#8fbcee", "main model's score": GRAY}
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.28 * len(feats) + 1.6), sharey=True)
    for ax, values, panel_title in [(axes[0], gain, "Share of total gain (how much each feature is used)"),
                              (axes[1], perm, f"Log loss increase when shuffled ({LATE_TEST_SEASON})")]:
        vals = [values.get(f, 0) for f in feats]
        ax.barh(feats, vals, color=[colors[group_of(f)] for f in feats], height=0.7)
        ax.set_title(panel_title, loc="left", fontsize=10, color=INK)
        ax.axvline(0, color=MUTED, lw=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8)
    axes[0].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    fig.legend(handles, colors.keys(), loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    fit_df, val_df, test = load()
    print(f"fit {fit_df['game_id'].nunique():,} games / {len(fit_df):,} plays (2006-2024)   "
          f"validation {val_df['game_id'].nunique()} games / {len(val_df):,}   "
          f"test {test['game_id'].nunique()} games / {len(test):,} ({LATE_TEST_SEASON})")
    main_val = log_loss(val_df[LABEL], sigmoid(val_df["main_raw"]))
    main_test = log_loss(test[LABEL], sigmoid(test["main_raw"]))

    results, models = {}, {}
    for name, (approach, features) in VERSIONS.items():
        runs = []
        for seed in SEEDS:
            model = fit(approach, features, fit_df, val_df, seed)
            runs.append((score(model, approach, features, val_df),
                         score(model, approach, features, test), model.best_iteration + 1))
            if seed == SEEDS[0]:
                models[name] = model
        val, tst, trees = map(np.array, zip(*runs))
        results[name] = {"val": val.mean(), "test": tst.mean(), "test_min": tst.min(),
                         "test_max": tst.max(), "trees": int(np.median(trees))}
        print(f"  trained {name:<24} validation {val.mean():.4f}  {LATE_TEST_SEASON} {tst.mean():.4f}", flush=True)

    print(f"\nLate-game log loss (lower is better; average of {len(SEEDS)} runs):")
    print(f"  {'Version':<26}{'validation':>11}{LATE_TEST_SEASON:>9}   {LATE_TEST_SEASON} range   trees")
    print(f"  {'main model alone':<26}{main_val:11.4f}{main_test:9.4f}")
    for name, r in results.items():
        print(f"  {name:<26}{r['val']:11.4f}{r['test']:9.4f}   {r['test_min']:.4f}-{r['test_max']:.4f}  {r['trees']:5}")

    # --- Keep the best version, judged on validation games
    best = min(results, key=lambda n: results[n]["val"])
    approach, features = VERSIONS[best]
    print(f"\nKept: {best} (best on validation games).")
    mom = "correction" if approach == "correction" else "separate"
    with_m, without_m = results[mom], results[f"{mom}, no momentum"]
    print(f"Momentum ({mom}): with {with_m['test']:.4f} vs without {without_m['test']:.4f} on {LATE_TEST_SEASON} "
          f"({without_m['test'] - with_m['test']:+.4f} gained); validation {with_m['val']:.4f} vs {without_m['val']:.4f}.")

    model = models[best]
    save_late_model(model, approach, features)

    # --- Feature importance: for the kept model, and for the same approach WITH
    # momentum (so we can see how much it leans on the momentum features)
    importance = {}
    for name in dict.fromkeys([best, mom]):
        m_approach, m_features = VERSIONS[name]
        inputs = model_inputs(m_approach, m_features)
        gain = models[name].get_booster().get_score(importance_type="total_gain")
        total = sum(gain.values())
        gain = {f: gain.get(f, 0) / total for f in inputs}
        perm = permutation_importance(models[name], m_approach, m_features, test)
        importance[name] = (gain, perm)
        print(f"\nFeature importance: {name}" + (" (kept)" if name == best else ""))
        print(f"  {'Feature':<30}{'group':<24}{'share of gain':>14}{'shuffle cost':>14}")
        for f in sorted(inputs, key=lambda f: -gain[f]):
            p = f"{perm[f]:+.4f}" if f in perm else "-"
            print(f"  {f:<30}{group_of(f):<24}{gain[f]:14.1%}{p:>14}")
        if "ALL momentum features together" in perm:
            share = sum(gain[f] for f in MOMENTUM_FEATURES if f in gain)
            print(f"  {'ALL momentum features':<54}{share:14.1%}"
                  f"{perm['ALL momentum features together']:+14.4f}")
    print("  (share of gain: how much the trees use it. shuffle cost: how much worse 2025\n"
          "   log loss gets when that input is scrambled; ~0 = the model doesn't need it.)")
    REPORTS_DIR.mkdir(exist_ok=True)
    importance_chart(*importance[mom], REPORTS_DIR / "late_feature_importance.png",
                     title=f"Which inputs does the late-game model rely on? ({mom}, with momentum)")

    (REPORTS_DIR / "late_training.json").write_text(json.dumps({
        "seeds": SEEDS, "main_model_alone": {"val": round(main_val, 4), "test": round(main_test, 4)},
        "versions": {n: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
                     for n, r in results.items()},
        "kept": best,
        "importance": {name: {f: {"gain_share": round(g[f], 4), "shuffle_cost": round(pm.get(f, 0), 5)}
                              for f in g} | {"ALL momentum": round(pm.get("ALL momentum features together", 0), 5)}
                       for name, (g, pm) in importance.items()},
    }, indent=2) + "\n")
    print(f"\nSaved models/wp_late.json, reports/late_feature_importance.png, reports/late_training.json")


if __name__ == "__main__":
    main()
