"""Check that the live tracker builds the same features the model was trained on.

Replays a 2024 game from ESPN with the live code (src/live_features.py) and
compares every feature with what nflverse recorded for the same moment of the
same game. If they disagree, live predictions would be wrong even though the
model is fine.

Run (after src/features.py and src/train.py):
    python tests/check_live_features.py
    python tests/check_live_features.py --game 2024_01_TEN_CHI
"""

import argparse
import sys
from pathlib import Path

import nflreadpy as nfl
import pandas as pd
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))   # so we can import our own code from src/
import espn  # noqa: E402
from features import FEATURES  # noqa: E402
from live_features import build_snapshots  # noqa: E402

# Features that describe the situation; we pair up plays on these.
# (The clock is paired separately, because ESPN's is sometimes a second or two off.)
MATCH_ON = ["qtr", "home", "down", "ydstogo", "yardline_100"]
CLOCK_TOLERANCE = 2  # seconds
# Features we then compare between the live code and nflverse.
COMPARE = ["score_differential", "game_seconds_remaining", "half_seconds_remaining",
           "posteam_timeouts_remaining", "defteam_timeouts_remaining",
           "receive_2h_ko", "spread_line"]


def live_rows(game_id):
    """Replay the game from ESPN with the live code. Returns one row per play."""
    sched = nfl.load_schedules([int(game_id[:4])]).to_pandas()
    match = sched[sched["game_id"] == game_id]
    if match.empty:
        sys.exit(f"Unknown game {game_id}")
    espn_id = str(int(match["espn"].iloc[0]))
    spread = float(match["spread_line"].iloc[0])   # ESPN drops old lines, so use nflverse's

    game = espn.fetch_game(espn_id)
    snapshots = build_snapshots(game, spread, game_is_live=False)
    rows = pd.DataFrame([{"qtr": s.period, **s.features}
                         for s in snapshots if not s.kickoff_next])
    return espn_id, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", default="2024_10_DET_HOU", help="nflverse game_id")
    args = parser.parse_args()

    df = pd.read_parquet(ROOT / "data" / "features.parquet")
    nflv = df[df["game_id"] == args.game].copy()
    espn_id, live = live_rows(args.game)

    # Pair up the same moments: same quarter, team, down, distance, field
    # position, and a clock within 2 seconds. Keep the closest clock.
    nflv["row"] = range(len(nflv))
    merged = nflv.merge(live, on=MATCH_ON, suffixes=("_nflv", "_live"))
    merged["clock_gap"] = (merged["game_seconds_remaining_nflv"]
                           - merged["game_seconds_remaining_live"]).abs()
    merged = (merged[merged["clock_gap"] <= CLOCK_TOLERANCE]
              .sort_values("clock_gap").drop_duplicates("row"))

    print(f"{args.game} (ESPN game {espn_id}):")
    print(f"  paired {len(merged)} of {len(nflv)} nflverse plays ({len(merged) / len(nflv):.0%})")
    ok = len(merged) / len(nflv) > 0.8

    # Clock values count as "the same" within CLOCK_TOLERANCE seconds
    tolerance = {"game_seconds_remaining": CLOCK_TOLERANCE,
                 "half_seconds_remaining": CLOCK_TOLERANCE}
    differs = pd.DataFrame({
        col: (merged[f"{col}_nflv"] - merged[f"{col}_live"]).abs() > tolerance.get(col, 0)
        for col in COMPARE})
    for col in COMPARE:
        same = 1 - differs[col].mean()
        print(f"  {col:<28} same on {same:.1%} of paired plays")
        ok &= same > 0.95

    # How much do the predictions differ because of feature differences?
    model = XGBClassifier()
    model.load_model(ROOT / "models" / "wp_model.json")
    nflv_wp = model.predict_proba(
        merged.rename(columns={f"{c}_nflv": c for c in COMPARE})[FEATURES])[:, 1]
    live_wp = model.predict_proba(
        merged.rename(columns={f"{c}_live": c for c in COMPARE})[FEATURES])[:, 1]
    gap = abs(nflv_wp - live_wp)
    print(f"  win prob difference: average {gap.mean():.2%}, biggest {gap.max():.2%}")

    mismatches = merged[differs.any(axis=1)]
    if len(mismatches):
        print("\n  Examples where a feature differs:")
        show = ["qtr", "game_seconds_remaining_nflv", "desc"] + \
               [f"{c}_{side}" for c in COMPARE for side in ("nflv", "live")]
        with pd.option_context("display.width", 250, "display.max_colwidth", 50):
            print(mismatches[show].head(5).to_string(index=False))

    print(f"  ->  {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
