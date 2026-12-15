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

# --- How much older seasons count in training ---
# weight = SEASON_WEIGHT_DECAY ^ (years before the newest training season).
# 0.9: last season counts 1.0, the one before 0.9, then 0.81, ... (2006 counts about 0.14).
# 1.0 = every season counts the same.
SEASON_WEIGHT_DECAY = 0.9

# --- Late-game model (src/late_features.py, src/train_late.py) ---
LATE_GAME_SECONDS = 180      # the late-game model covers the last 3:00 of Q4, plus overtime
BLEND_START_SECONDS = 210    # from 3:30 to 3:00 it slides in from 0% to 100%
LATE_PLOT_SECONDS = 300      # we also keep plays from 5:00 left, for charts
LATE_TEST_SEASON = 2025      # this whole season is held out to test the late-game model
LATE_FILE = DATA_DIR / "late_plays.parquet"
LATE_MODEL_FILE = MODEL_DIR / "wp_late.json"
