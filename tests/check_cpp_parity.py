"""Check that the C++ live tracker agrees with Python.

Two checks:
  1. MODEL: give Python and C++ the exact same feature rows -> same probabilities?
  2. FEATURES: replay a 2024 game in C++ (from ESPN) and compare each feature
     with what nflverse recorded for the same moment of the same game.

Run (after building live/ and running src/train.py):
    python tests/check_cpp_parity.py
    python tests/check_cpp_parity.py --game 2024_01_TEN_CHI
"""

import argparse
import subprocess
import sys
from pathlib import Path

import nflreadpy as nfl
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))  # so we can import our own src/features.py
from features import FEATURES  # noqa: E402
DATA_DIR = ROOT / "data"
TRACKER = ROOT / "live" / "build" / "wp_tracker"

# Features that come straight from the situation; we match plays on these.
# (The clock is matched separately, because ESPN's is sometimes 1 second off.)
MATCH_ON = ["qtr", "home", "down", "ydstogo", "yardline_100"]
CLOCK_TOLERANCE = 2  # seconds
# Features we then compare between C++ and nflverse.
COMPARE = ["score_differential", "game_seconds_remaining", "half_seconds_remaining", "posteam_timeouts_remaining",
           "defteam_timeouts_remaining", "receive_2h_ko", "spread_line"]


def load_model():
    model = XGBClassifier()
    model.load_model(ROOT / "models" / "wp_model.json")
    return model


def check_model(df, model, n_rows=2000):
    """Same 11 numbers in -> same probability out?"""
    rows = df[FEATURES].sample(n_rows, random_state=0).astype("float32")
    input_csv = DATA_DIR / "parity_input.csv"
    rows.to_csv(input_csv, index=False)

    out = subprocess.run([TRACKER, "--predict-csv", input_csv],
                         capture_output=True, text=True, check=True)
    cpp = np.array([float(x) for x in out.stdout.split()])
    py = model.predict_proba(rows)[:, 1]

    diff = np.abs(cpp - py).max()
    ok = diff < 1e-5
    print(f"1. MODEL: {n_rows} rows, biggest difference = {diff:.2e}  ->  {'PASS' if ok else 'FAIL'}")
    return ok


def check_features(df, model, game_id):
    """Rebuild one game's features in C++ from ESPN and compare with nflverse."""
    sched = nfl.load_schedules([int(game_id[:4])]).to_pandas()
    game = sched[sched["game_id"] == game_id]
    if game.empty:
        sys.exit(f"Unknown game {game_id}")
    espn_id = str(int(game["espn"].iloc[0]))
    spread = float(game["spread_line"].iloc[0])  # nflverse: + = home favored

    # ESPN no longer shows old betting lines, so we pass nflverse's.
    cpp_csv = DATA_DIR / "cpp_replay.csv"
    subprocess.run([TRACKER, "--replay", espn_id, "--spread", str(spread), "--csv", cpp_csv],
                   capture_output=True, text=True, check=True)
    cpp = pd.read_csv(cpp_csv)
    cpp = cpp[cpp["kickoff_next"] == 0].rename(columns={"period": "qtr"})

    nflv = df[df["game_id"] == game_id].copy()

    # Line up the same moments: same quarter, team, down, distance, field position,
    # and a clock within 2 seconds. If several C++ rows fit, keep the closest clock.
    nflv["row"] = range(len(nflv))
    merged = nflv.merge(cpp, on=MATCH_ON, suffixes=("_py", "_cpp"))
    merged["clock_gap"] = (merged["game_seconds_remaining_py"]
                           - merged["game_seconds_remaining_cpp"]).abs()
    merged = (merged[merged["clock_gap"] <= CLOCK_TOLERANCE]
              .sort_values("clock_gap").drop_duplicates("row"))

    print(f"\n2. FEATURES for {game_id} (ESPN game {espn_id}):")
    print(f"   matched {len(merged)} of {len(nflv)} nflverse plays "
          f"({len(merged) / len(nflv):.0%})")
    all_ok = len(merged) / len(nflv) > 0.8
    # The clock counts as "the same" within CLOCK_TOLERANCE seconds
    tolerance = {"game_seconds_remaining": CLOCK_TOLERANCE,
                 "half_seconds_remaining": CLOCK_TOLERANCE}
    differs = pd.DataFrame({
        col: (merged[f"{col}_py"] - merged[f"{col}_cpp"]).abs() > tolerance.get(col, 0)
        for col in COMPARE})
    for col in COMPARE:
        same = 1 - differs[col].mean()
        print(f"   {col:<28} same on {same:.1%} of matched plays")
        all_ok &= same > 0.95

    # Probability from C++ (ESPN features) vs Python (nflverse features)
    nflverse_features = merged.rename(columns={f"{c}_py": c for c in COMPARE})[FEATURES]
    py_wp = model.predict_proba(nflverse_features)[:, 1]
    gap = np.abs(py_wp - merged["posteam_wp"])
    print(f"   win prob difference: average {gap.mean():.2%}, biggest {gap.max():.2%}")

    mismatches = merged[differs.any(axis=1)]
    if len(mismatches):
        print("\n   Examples where a feature differs:")
        show = ["qtr", "game_seconds_remaining_py", "desc"] + \
               [f"{c}_{s}" for c in COMPARE for s in ("py", "cpp")]
        with pd.option_context("display.width", 250, "display.max_colwidth", 50):
            print(mismatches[show].head(5).to_string(index=False))

    print(f"   ->  {'PASS' if all_ok else 'FAIL'}")
    return all_ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", default="2024_10_DET_HOU", help="nflverse game_id")
    args = parser.parse_args()

    if not TRACKER.exists():
        sys.exit(f"Build the C++ tracker first: {TRACKER} not found (see README)")

    df = pd.read_parquet(DATA_DIR / "features.parquet")
    model = load_model()
    ok = check_model(df, model)
    ok &= check_features(df, model, args.game)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
