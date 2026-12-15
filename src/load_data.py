"""Step 1: Download NFL play-by-play data and save it locally.

Run:  python src/load_data.py
Output: data/pbp_2021_2024.parquet
"""

from pathlib import Path

import nflreadpy as nfl

SEASONS = [2021, 2022, 2023, 2024]

# Path to the project's data/ folder (works no matter where you run from)
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_FILE = DATA_DIR / "pbp_2021_2024.parquet"


def main():
    DATA_DIR.mkdir(exist_ok=True)

    print(f"Downloading play-by-play data for {SEASONS}...")
    # nflreadpy returns a Polars DataFrame; convert it to pandas, which we use everywhere else
    pbp = nfl.load_pbp(seasons=SEASONS).to_pandas()

    print(f"Got {len(pbp):,} plays from {pbp['game_id'].nunique():,} games.")

    # Parquet is a compact, fast file format for tables
    pbp.to_parquet(OUTPUT_FILE, index=False)
    print(f"Saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
