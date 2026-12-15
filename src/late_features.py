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
  - the late-game features below (LATE_FEATURES and MOMENTUM_FEATURES).

The feature functions only take plain inputs (play text, clock, team with the
ball, drive results and scores), so the live tracker (src/live_features.py)
calls the SAME functions on ESPN's data. ESPN and nflverse both use the NFL's
own play descriptions ("pass incomplete", "pushed ob"), so text rules work for both.

Run (after src/score_baselines.py):  python src/late_features.py
"""

import re

import numpy as np
import pandas as pd

from config import (FEATURES_FILE, LATE_FILE, LATE_GAME_SECONDS, LATE_PLOT_SECONDS,
                    LATE_TEST_SEASON, DATA_DIR, PBP_CACHE_DIR)
from features import FEATURES

# --- Feature names (the order the late-game model uses) ---
LATE_FEATURES = [
    "score_possessions",      # score difference in possessions: +1 = up one score (1-8 pts)
    "kneel_can_end",          # 1 = team with the ball leads and can kneel out the clock
    "fg_range",               # 1 = within 35 yards of the end zone (a ~52-yard kick or shorter)
    "trailer_timeouts",       # timeouts left for the team that's behind (tied: the defense)
    "trailer_stops",          # ...plus 1 if the two-minute warning is still to come
    "seconds_per_stop",       # seconds left / (trailer_stops + 1): can they stop the clock enough?
    "two_min_warning_ahead",  # 1 = the two-minute warning hasn't happened yet
    "clock_running",          # 1 = the clock was running after the last play
    "plays_left",             # rough number of snaps left: 1 per 30 seconds + 1 per stoppage
]
DRIVE_RESULTS = ["td", "fg", "punt", "turnover", "downs", "missed_fg"]   # anything else: "other"
MOMENTUM_FEATURES = [
    "pos_points_last2",       # points the team with the ball scored during the last 2 drives
    "def_points_last2",       # points the other team scored during the last 2 drives
    "prev_drive_own",         # 1 = the team with the ball also had the previous drive
] + [f"prev_drive_{r}" for r in DRIVE_RESULTS] + [   # how the previous drive ended
    "pos_forced_to_last2",    # 1 = the team with the ball took it away (INT/fumble) in the last 2 drives
    "def_forced_to_last2",    # 1 = the defense took it away in the last 2 drives
]
LATE_INPUTS = FEATURES + LATE_FEATURES + MOMENTUM_FEATURES

# Play text that means the clock stopped after the play
CLOCK_STOPPERS = re.compile(
    r"incomplete|\bob\b|out of bounds|timeout|touchdown|field goal|extra point|two-point|"
    r"punts|kicks|intercepted|spiked|two-minute warning|injur|safety|no play", re.IGNORECASE)


# ---------- Shared feature functions (also used live) ----------

def clock_stopped_by(text):
    text = str(text).lower()
    if "penalty" in text and "declined" not in text:
        return True
    return bool(CLOCK_STOPPERS.search(text))


def clock_running(texts, prev_period, prev_clock, prev_team, period, clock, team):
    """Was the clock running at this snap?

    texts: descriptions of the previous play and anything between it and this
    snap (timeouts...). clock: seconds left in the quarter (or overtime) at
    each snap. Stopped after a change of possession, a new quarter, the
    two-minute warning, or a play whose text says so (incomplete, out of bounds, ...).
    """
    if period != prev_period or team != prev_team:
        return 0
    if any(clock_stopped_by(t) for t in texts):
        return 0
    if period in (2, 4, 5) and prev_clock > 120 >= clock:   # two-minute warning
        return 0
    return 1


def drive_result_category(result):
    """nflverse ('Touchdown', 'Turnover on downs', ...) and ESPN ('TD', 'INT',
    'MISSED FG', ...) drive results -> one of DRIVE_RESULTS or 'other'."""
    r = str(result).upper()
    if r == "OPP TOUCHDOWN" or "INT" in r.split() or "FUMBLE" in r or "INTERCEPTION" in r:
        return "turnover"
    if "DOWNS" in r:
        return "downs"
    if r == "TURNOVER":
        return "turnover"
    if r in ("TOUCHDOWN", "TD"):
        return "td"
    if "MISSED" in r or r in ("BLOCKED FG", "FG MISSED"):
        return "missed_fg"
    if r in ("FIELD GOAL", "FG"):
        return "fg"
    if "PUNT" in r:
        return "punt"
    return "other"


def momentum_features(prev_drives, start_home, start_away, posteam, pos_is_home):
    """Momentum from the drives before the current one.

    prev_drives: completed drives, oldest first, each a dict with "team",
                 "result" (a DRIVE_RESULTS category) and the score when it
                 started ("home_start", "away_start").
    start_home, start_away: the score when the CURRENT drive started.
    """
    def pos_def(home, away):
        return (home, away) if pos_is_home else (away, home)

    pos_now, def_now = pos_def(start_home, start_away)
    pos_then, def_then = (pos_def(prev_drives[-2]["home_start"], prev_drives[-2]["away_start"])
                          if len(prev_drives) >= 2 else (0, 0))
    last = prev_drives[-1] if prev_drives else {"team": None, "result": "other"}
    last2 = prev_drives[-2:]
    out = {"pos_points_last2": pos_now - pos_then,
           "def_points_last2": def_now - def_then,
           "prev_drive_own": int(last["team"] == posteam)}
    for r in DRIVE_RESULTS:
        out[f"prev_drive_{r}"] = int(last["result"] == r)
    out["pos_forced_to_last2"] = int(any(d["result"] == "turnover" and d["team"] != posteam for d in last2))
    out["def_forced_to_last2"] = int(any(d["result"] == "turnover" and d["team"] == posteam for d in last2))
    return out


def situation_features(f, running):
    """LATE_FEATURES from the main features (a dict) and whether the clock is running.
    Only meaningful in the 4th quarter and overtime, where game_seconds_remaining
    is the clock of the current period."""
    t = f["game_seconds_remaining"]
    diff = f["score_differential"]
    pos_to, def_to = f["posteam_timeouts_remaining"], f["defteam_timeouts_remaining"]
    two_min = int(t > 120)
    trailer_to = pos_to if diff < 0 else def_to
    stops = trailer_to + two_min

    # Kneel-downs: each one takes ~2 seconds, and between them the clock runs
    # ~40 seconds unless the defense stops it (timeout or two-minute warning).
    down = f["down"]
    downs_left = 5 - int(down) if 1 <= down <= 4 else 0
    runoffs = max(downs_left - 1 - (def_to + two_min), 0)
    kneel = int(diff > 0 and downs_left > 0 and t <= 40 * runoffs + 2 * downs_left)

    possessions = int(np.sign(diff) * np.ceil(abs(diff) / 8))
    return {
        "score_possessions": possessions,
        "kneel_can_end": kneel,
        "fg_range": int(f["yardline_100"] <= 35),
        "trailer_timeouts": trailer_to,
        "trailer_stops": stops,
        "seconds_per_stop": t / (stops + 1),
        "two_min_warning_ahead": two_min,
        "clock_running": int(running),
        "plays_left": round(t / 30 + pos_to + def_to + two_min, 1),
    }


# ---------- nflverse: compute the inputs for every late-game play ----------

PBP_COLUMNS = ["game_id", "play_id", "order_sequence", "qtr", "game_seconds_remaining",
               "posteam", "home_team", "desc", "timeout", "fixed_drive", "fixed_drive_result",
               "total_home_score", "total_away_score"]


def nflverse_inputs(game, late_ids, base):
    """Clock + drive inputs for the late plays of one game (rows sorted by order).
    base: the main features of those plays, indexed by play_id."""
    game = game.reset_index(drop=True)
    # Score BEFORE each row = score after the row before it
    home_before = game["total_home_score"].shift(1, fill_value=0).fillna(0).to_numpy()
    away_before = game["total_away_score"].shift(1, fill_value=0).fillna(0).to_numpy()
    is_snap = (game["posteam"].notna() & (game["timeout"] != 1)).to_numpy()

    # One entry per drive, in order: who had it, how it ended, score when it started
    first_rows = game.dropna(subset=["fixed_drive"]).groupby("fixed_drive", sort=True).head(1)
    drives, drive_pos = [], {}
    for idx, row in first_rows.iterrows():
        rows = game[game["fixed_drive"] == row["fixed_drive"]]
        team = rows["posteam"].mode()
        drive_pos[row["fixed_drive"]] = len(drives)
        drives.append({"team": team.iloc[0] if len(team) else None,
                       "result": drive_result_category(row["fixed_drive_result"]),
                       "home_start": home_before[idx], "away_start": away_before[idx]})

    out = []
    snaps = np.flatnonzero(is_snap)
    for r in np.flatnonzero(game["play_id"].isin(late_ids).to_numpy()):
        earlier = snaps[snaps < r]
        if len(earlier):
            p = earlier[-1]
            running = clock_running(game["desc"].iloc[p:r].tolist(), game["qtr"].iloc[p],
                                    game["game_seconds_remaining"].iloc[p], game["posteam"].iloc[p],
                                    game["qtr"].iloc[r], game["game_seconds_remaining"].iloc[r],
                                    game["posteam"].iloc[r])
        else:
            running = 0
        k = drive_pos.get(game["fixed_drive"].iloc[r], len(drives))
        start = drives[k] if k < len(drives) else {"home_start": home_before[r], "away_start": away_before[r]}
        f = base.loc[game["play_id"].iloc[r]]
        row = {"play_id": game["play_id"].iloc[r], **situation_features(f, running),
               **momentum_features(drives[:k], start["home_start"], start["away_start"],
                                   game["posteam"].iloc[r], game["posteam"].iloc[r] == game["home_team"].iloc[r])}
        out.append(row)
    return out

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

    # Late-game features, one season at a time
    rows = []
    for season, plays in df.groupby("season"):
        pbp = pd.read_parquet(PBP_CACHE_DIR / f"pbp_{season}.parquet", columns=PBP_COLUMNS)
        pbp = pbp[pbp["game_id"].isin(plays["game_id"].unique())]
        for game_id, game in pbp.sort_values(["game_id", "order_sequence"]).groupby("game_id"):
            mine = plays[plays["game_id"] == game_id].set_index("play_id")
            for row in nflverse_inputs(game, set(mine.index), mine):
                rows.append({"game_id": game_id, **row})
        print(f"  {season}: {len(plays):,} plays", flush=True)
    late = pd.DataFrame(rows)
    df = df.merge(late, on=["game_id", "play_id"], how="left", validate="one_to_one")
    if df[LATE_FEATURES + MOMENTUM_FEATURES].isna().any().any():
        raise SystemExit("Some plays are missing late-game features")

    df["in_late_window"] = in_late_window(df["qtr"], df["game_seconds_remaining"]).astype(int)
    df["is_test"] = (df["season"] == LATE_TEST_SEASON).astype(int)

    df.to_parquet(LATE_FILE, index=False)
    late = df[df["in_late_window"] == 1]
    for name, part in [("train (2006-2024)", late[late["is_test"] == 0]),
                       (f"test ({LATE_TEST_SEASON})", late[late["is_test"] == 1])]:
        print(f"{name:<18} {part['game_id'].nunique():5,} games  {len(part):6,} late-game plays "
              f"({(part['qtr'] >= 5).mean():.0%} in overtime)")
    print(f"Saved {len(df):,} plays (incl. 5:00-3:00 for the hand-off and charts) to {LATE_FILE}")

    print("\nLate-game features (plays with 3:00 or less left, or overtime):")
    print(late_summary(df[df["in_late_window"] == 1]))


def late_summary(late):
    """Average of each late-game feature, to sanity-check them."""
    return late[LATE_FEATURES + MOMENTUM_FEATURES].mean().round(3).to_string()


if __name__ == "__main__":
    main()
