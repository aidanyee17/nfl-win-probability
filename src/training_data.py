"""Which games each model trains on, and how much each play counts."""

import numpy as np
import pandas as pd

from config import SEASON_WEIGHT_DECAY, SPLITS_DIR


def season_weights(seasons: pd.Series, decay: float = SEASON_WEIGHT_DECAY) -> np.ndarray:
    """Recent seasons count more: decay ^ (years before the newest season).

    The newest season in `seasons` gets weight 1. Older seasons play a bit
    differently (rule changes, more passing today), so they count less.
    """
    years_back = seasons.max() - seasons
    return (decay ** years_back).to_numpy(dtype=np.float32)


def read_games(name):
    return set((SPLITS_DIR / name).read_text().split())


def split_games(df: pd.DataFrame):
    """Split plays by GAME into training, validation and test sets.

    Test and validation games are fixed lists in splits/ (from the original
    2021-2024 model), so results stay comparable as more seasons are added.
    Every other game is training data.
    """
    test_games, val_games = read_games("test_games.txt"), read_games("val_games.txt")
    is_test = df["game_id"].isin(test_games)
    is_val = df["game_id"].isin(val_games)
    missing = (test_games | val_games) - set(df["game_id"])
    if missing:
        raise ValueError(f"{len(missing)} split games aren't in the data (e.g. {sorted(missing)[0]})")
    return df[~is_test & ~is_val], df[is_val], df[is_test]
