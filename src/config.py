"""Settings shared by the whole project. Change them here."""

from pathlib import Path

# --- Seasons of play-by-play data to use ---
# 2026 is still being played, so it's left out: its data would change every day.
FIRST_SEASON = 2006
LAST_SEASON = 2025
SEASONS = list(range(FIRST_SEASON, LAST_SEASON + 1))

# --- Folders and files ---
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
SPLITS_DIR = ROOT / "splits"           # which games are validation / test (in git)

PBP_CACHE_DIR = DATA_DIR / "pbp_cache" # one downloaded file per season
PBP_FILE = DATA_DIR / "pbp.parquet"    # all seasons combined (only the columns we use)
FEATURES_FILE = DATA_DIR / "features.parquet"
