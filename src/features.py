"""Step 2: Turn raw play-by-play data into a clean table for machine learning.

Each row = one play. Columns = the game situation (features) + whether the
team with the ball ended up winning (label).

Run:  python src/features.py
Input:  data/pbp_2021_2024.parquet
Output: data/features.parquet
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
INPUT_FILE = DATA_DIR / "pbp_2021_2024.parquet"
OUTPUT_FILE = DATA_DIR / "features.parquet"

# The inputs the model is allowed to see. All are from the view of the
# team with the ball ("posteam").
FEATURES = [
    "score_differential",          # posteam score minus defense score
    "game_seconds_remaining",
    "half_seconds_remaining",
    "down",
    "ydstogo",                     # yards needed for a first down
    "yardline_100",                # yards away from the opponent's end zone
    "posteam_timeouts_remaining",
    "defteam_timeouts_remaining",
    "home",                        # 1 if posteam is the home team
    "receive_2h_ko",               # 1 if posteam gets the ball to start the 2nd half
    "spread_line",                 # Vegas spread, + means posteam is favored
]

LABEL = "posteam_won"

# Extra columns we keep (NOT given to the model) for splitting, comparing, and plotting
EXTRA = ["game_id", "play_id", "season", "week", "home_team", "away_team",
         "posteam", "qtr", "desc", "wp", "vegas_wp"]


def build_features(pbp: pd.DataFrame) -> pd.DataFrame:
    df = pbp.copy()

    # Only plays where some team has the ball, and no tie games
    df = df[df["posteam"].notna()]
    df = df[df["result"] != 0]

    # home: is the team with the ball the home team?
    is_home = df["posteam"] == df["home_team"]
    df["home"] = is_home.astype(int)

    # receive_2h_ko: nflverse doesn't publish this column, so we compute it.
    # home_opening_kickoff = 1 means the home team RECEIVED the opening kickoff,
    # so the away team receives the 2nd-half kickoff (and vice versa).
    home_gets_2h_ball = df["home_opening_kickoff"] == 0
    posteam_gets_2h_ball = (is_home & home_gets_2h_ball) | (~is_home & ~home_gets_2h_ball)
    # Only matters in the 1st half; after halftime it's always 0
    in_first_half = df["game_half"] == "Half1"
    df["receive_2h_ko"] = (posteam_gets_2h_ball & in_first_half).astype(int)
    # If we don't know who kicked off first, mark it missing (dropped below)
    df.loc[df["home_opening_kickoff"].isna(), "receive_2h_ko"] = None

    # spread_line is from the HOME team's view (+3 = home favored by 3).
    # Flip it when the team with the ball is the away team.
    df["spread_line"] = df["spread_line"].where(is_home, -df["spread_line"])

    # Label: result = home final score minus away final score
    home_won = df["result"] > 0
    df[LABEL] = (home_won == is_home).astype(int)

    # Keep only the columns we need, then drop rows with missing values
    # (e.g. kickoffs and extra points have no "down")
    df = df[EXTRA + FEATURES + [LABEL]]
    df = df.dropna(subset=FEATURES + [LABEL])

    return df.reset_index(drop=True)


def main():
    print(f"Reading {INPUT_FILE}...")
    pbp = pd.read_parquet(INPUT_FILE)

    df = build_features(pbp)

    print(f"Kept {len(df):,} plays from {df['game_id'].nunique():,} games.")
    print(f"Team with the ball won {df[LABEL].mean():.1%} of the time.")
    df.to_parquet(OUTPUT_FILE, index=False)
    print(f"Saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
