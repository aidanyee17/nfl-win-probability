"""Step 1: Download NFL play-by-play data and save it locally.

Each season is downloaded once and cached in data/pbp_cache/, so re-running only
downloads seasons you don't have yet. Then all seasons in config.py are combined
into one file with just the columns this project uses.

Run:  python src/load_data.py
Output: data/pbp.parquet
"""

import nflreadpy as nfl
import pandas as pd

from config import PBP_CACHE_DIR, PBP_FILE, SEASONS

# The columns the rest of the project uses (the full data has about 370)
KEEP_COLUMNS = [
    # identifying the game and play, and play order
    "game_id", "play_id", "order_sequence", "season", "week", "season_type",
    "home_team", "away_team", "posteam", "defteam", "desc",
    # game situation
    "qtr", "game_half", "game_seconds_remaining", "half_seconds_remaining",
    "score_differential", "down", "ydstogo", "yardline_100",
    "posteam_timeouts_remaining", "defteam_timeouts_remaining",
    "home_timeouts_remaining", "away_timeouts_remaining",
    "home_opening_kickoff", "spread_line", "result",
    # what happened on the play (for the LSTM)
    "play_type", "yards_gained", "interception", "fumble_lost", "first_down",
    # nflverse's own win probability models (for comparison)
    "wp", "vegas_wp",
]


def season_file(season):
    return PBP_CACHE_DIR / f"pbp_{season}.parquet"


def main():
    PBP_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    missing = [s for s in SEASONS if not season_file(s).exists()]
    if missing:
        print(f"Downloading {len(missing)} season(s): {missing}")
    for season in missing:
        # nflreadpy returns a Polars DataFrame; convert it to pandas
        pbp = nfl.load_pbp(seasons=[season]).to_pandas()
        pbp.to_parquet(season_file(season), index=False)
        print(f"  {season}: {len(pbp):,} plays")
    print(f"Using cached seasons {SEASONS[0]}-{SEASONS[-1]} from {PBP_CACHE_DIR}")

    pbp = pd.concat([pd.read_parquet(season_file(s), columns=KEEP_COLUMNS) for s in SEASONS],
                    ignore_index=True)
    print(f"Got {len(pbp):,} plays from {pbp['game_id'].nunique():,} games.")
    pbp.to_parquet(PBP_FILE, index=False)
    print(f"Saved to {PBP_FILE}")


if __name__ == "__main__":
    main()
