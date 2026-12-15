"""Check that the live tracker gives the same numbers as the offline pipeline.

Replays games from ESPN with the live code (src/live_features.py,
src/live_sequences.py, src/live_models.py) and compares, for the same moments of
the same games, with what we compute offline from nflverse's data:
  1. the 11 main features
  2. the late-game inputs (4th quarter, 5:00 or less left, and overtime)
  3. every model step: XGBoost, + LSTM, + late-game, and the final number

The offline side uses the same model files: models/wp_model.json, the LSTM
from models/wp_lstm.onnx with models/lstm_scaler.json (tests/test_lstm_onnx.py
checks ONNX matches PyTorch), and models/wp_late.json.

Run (after training everything and python src/late_features.py):
    python tests/check_live_features.py                         # default games
    python tests/check_live_features.py --game 2025_09_CAR_GB   # one or more games

Plays are paired up on quarter, team, down, distance and field position, with
the clock within 2 seconds (ESPN's clock is sometimes a second or two off). A
few plays can't be paired: ESPN occasionally skips a play or records its clock
further off.
"""

import argparse
import sys
from pathlib import Path

import nflreadpy as nfl
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))   # so we can import our own code from src/
import espn  # noqa: E402
from features import FEATURES  # noqa: E402
from late_features import LATE_FEATURES, MOMENTUM_FEATURES  # noqa: E402
from late_model import LateModel, blend_weight, sigmoid  # noqa: E402
from live import load_model  # noqa: E402
from live_features import build_snapshots  # noqa: E402
from live_models import LivePredictor, Warnings  # noqa: E402
from sequences import build_sequences  # noqa: E402

DEFAULT_GAMES = [
    "2024_10_DET_HOU",   # the original check game
    "2025_09_CAR_GB",    # tied in the last 3 minutes, won by a field goal at 0:01
    "2025_03_GB_CLE",    # behind late, won by a 55-yard field goal at 0:02
    "2025_05_SF_LA",     # overtime
]
MATCH_ON = ["qtr", "home", "down", "ydstogo", "yardline_100"]
CLOCK_TOLERANCE = 2  # seconds
COMPARE = ["score_differential", "game_seconds_remaining", "half_seconds_remaining",
           "posteam_timeouts_remaining", "defteam_timeouts_remaining",
           "receive_2h_ko", "spread_line"]
LATE_COMPARE = LATE_FEATURES + MOMENTUM_FEATURES
# Allowed differences: clock-based numbers move with ESPN's clock being 2 s off
TOLERANCE = {"game_seconds_remaining": CLOCK_TOLERANCE, "half_seconds_remaining": CLOCK_TOLERANCE,
             "seconds_per_stop": CLOCK_TOLERANCE, "plays_left": 0.1 + 1e-6}   # plays_left is rounded to 0.1
STEPS = ["xgb_wp", "lstm_wp", "late_wp", "final_wp"]
WP_TOLERANCE = 0.01      # a play "matches" if the two win probabilities are within 1 point
MIN_SHARE = 0.95         # ...on at least 95% of paired plays
MIN_FEATURE_SHARE = 0.95


def offline_numbers(game_id, xgb, predictor, late_model):
    """The offline pipeline on nflverse's data: one row per play with every step."""
    feats = pd.read_parquet(ROOT / "data" / "features.parquet")
    feats = feats[feats["game_id"] == game_id].reset_index(drop=True)
    pbp = pd.read_parquet(ROOT / "data" / "pbp.parquet")
    pbp = pbp[pbp["game_id"] == game_id]
    late = pd.read_parquet(ROOT / "data" / "late_plays.parquet",
                           columns=["game_id", "play_id"] + LATE_COMPARE)
    feats = feats.merge(late[late["game_id"] == game_id], on=["game_id", "play_id"], how="left")

    raw = xgb.predict(feats[FEATURES], output_margin=True).astype(float)
    X = predictor.scaler.transform(build_sequences(pbp, feats))
    lstm = predictor.lstm.run(["correction"], {"sequences": X})[0]
    w = blend_weight(feats["qtr"], feats["game_seconds_remaining"])
    is_late = (w > 0) & feats[LATE_FEATURES[0]].notna().to_numpy()
    late_raw = np.full(len(feats), np.nan)
    if is_late.any():
        late_raw[is_late] = late_model.raw_score(feats[is_late].reset_index(drop=True), raw[is_late])
    feats["xgb_wp"] = sigmoid(raw)
    feats["lstm_wp"] = sigmoid(raw + lstm)
    feats["late_wp"] = sigmoid(late_raw)
    feats["final_wp"] = np.where(is_late, (1 - w) * feats["lstm_wp"] + w * feats["late_wp"],
                                 feats["lstm_wp"])
    return feats


def live_numbers(game_id, predictor):
    """Replay the game from ESPN with the live code. One row per play."""
    sched = nfl.load_schedules([int(game_id[:4])]).to_pandas()
    match = sched[sched["game_id"] == game_id]
    if match.empty:
        sys.exit(f"Unknown game {game_id}")
    espn_id = str(int(match["espn"].iloc[0]))
    spread = float(match["spread_line"].iloc[0])   # ESPN drops old lines, so use nflverse's
    game = espn.fetch_game(espn_id)
    snapshots = build_snapshots(game, spread, game_is_live=False)
    preds = predictor.predict(game, snapshots, spread)
    rows = pd.DataFrame([{"qtr": s.period, **s.features, **s.late,
                          "xgb_wp": p.xgb_wp, "lstm_wp": p.lstm_wp,
                          "late_wp": p.late_wp if p.late_wp is not None else np.nan,
                          "final_wp": p.final_wp}
                         for s, p in zip(snapshots, preds) if not s.kickoff_next])
    return espn_id, rows


def pair(offline, live):
    """Same quarter, team, down, distance, field position; clock within 2 s; closest clock wins."""
    offline = offline.assign(row=range(len(offline)))
    merged = offline.merge(live, on=MATCH_ON, suffixes=("_nflv", "_live"))
    merged["clock_gap"] = (merged["game_seconds_remaining_nflv"]
                           - merged["game_seconds_remaining_live"]).abs()
    return (merged[merged["clock_gap"] <= CLOCK_TOLERANCE]
            .sort_values("clock_gap").drop_duplicates("row").sort_values("row"))


def compare_columns(merged, columns, title):
    """Share of paired plays where each column matches. Returns (ok, mismatching rows)."""
    ok = True
    print(f"  {title}")
    differs = pd.DataFrame({
        c: (merged[f"{c}_nflv"] - merged[f"{c}_live"]).abs() > TOLERANCE.get(c, 0) for c in columns})
    for c in columns:
        same = 1 - differs[c].mean()
        flag = "" if same >= MIN_FEATURE_SHARE else "   <- too different"
        print(f"    {c:<28} same on {same:6.1%}{flag}")
        ok &= same >= MIN_FEATURE_SHARE
    return ok, merged[differs.any(axis=1)]


def check_game(game_id, xgb, predictor, late_model):
    offline = offline_numbers(game_id, xgb, predictor, late_model)
    espn_id, live = live_numbers(game_id, predictor)
    merged = pair(offline, live)
    share = len(merged) / len(offline)
    print(f"\n{game_id} (ESPN game {espn_id}): paired {len(merged)} of {len(offline)} plays ({share:.0%})")
    ok = share > 0.8

    feat_ok, mismatches = compare_columns(merged, COMPARE, "main features:")
    ok &= feat_ok
    late = merged[merged[f"{LATE_FEATURES[0]}_nflv"].notna() & merged[f"{LATE_FEATURES[0]}_live"].notna()]
    print(f"  late-game plays (Q4 5:00 or less, or OT): {len(late)} paired")
    if len(late):
        late_ok, late_mismatches = compare_columns(late, LATE_COMPARE, "late-game inputs:")
        ok &= late_ok
    else:
        late_mismatches = late

    print(f"  model steps (win prob for the team with the ball; match = within {WP_TOLERANCE:.0%}):")
    print(f"    {'step':<10}{'plays':>6}{'average gap':>13}{'biggest':>9}{'within 1 pt':>13}")
    for step in STEPS:
        both = merged[merged[f"{step}_nflv"].notna() & merged[f"{step}_live"].notna()]
        if not len(both):
            print(f"    {step:<10}{0:>6}   (no late-game plays)")
            continue
        gap = (both[f"{step}_nflv"] - both[f"{step}_live"]).abs()
        within = (gap <= WP_TOLERANCE).mean()
        flag = "" if within >= MIN_SHARE else "   <- too different"
        print(f"    {step:<10}{len(both):>6}{gap.mean():>12.2%}{gap.max():>9.2%}{within:>12.1%}{flag}")
        ok &= within >= MIN_SHARE

    mismatches = mismatches.assign(desc=mismatches["desc"].str[:60])
    late_mismatches = late_mismatches.assign(desc=late_mismatches["desc"].str[:60])
    with pd.option_context("display.width", 250):
        if len(mismatches):
            cols = [c for c in COMPARE if ((mismatches[f"{c}_nflv"] - mismatches[f"{c}_live"]).abs()
                                           > TOLERANCE.get(c, 0)).any()]
            show = ["qtr", "game_seconds_remaining_nflv", "desc"] + \
                   [f"{c}_{side}" for c in cols for side in ("nflv", "live")]
            print("  Examples where a main feature differs:")
            print(mismatches[show].head(3).to_string(index=False))
        if len(late_mismatches):
            print("  Examples where a late-game input differs:")
            cols = [c for c in LATE_COMPARE
                    if ((late_mismatches[f"{c}_nflv"] - late_mismatches[f"{c}_live"]).abs()
                        > TOLERANCE.get(c, 0)).any()]
            show = ["game_seconds_remaining_nflv", "desc"] + [f"{c}_{s}" for c in cols for s in ("nflv", "live")]
            print(late_mismatches[show].head(3).to_string(index=False))
    print(f"  ->  {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", nargs="+", default=DEFAULT_GAMES, help="nflverse game ids")
    args = parser.parse_args()

    xgb = load_model()
    predictor = LivePredictor(xgb, warnings=Warnings())
    if predictor.lstm is None or predictor.late is None:
        sys.exit("The LSTM (ONNX) and late-game model are needed for this check.")
    results = {g: check_game(g, xgb, predictor, LateModel()) for g in args.game}

    print("\nSummary: " + ", ".join(f"{g} {'PASS' if ok else 'FAIL'}" for g, ok in results.items()))
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
