"""Which games each model trains on, and how much each play counts."""

import numpy as np
import pandas as pd

from config import SEASON_WEIGHT_DECAY


def season_weights(seasons: pd.Series, decay: float = SEASON_WEIGHT_DECAY) -> np.ndarray:
    """Recent seasons count more: decay ^ (years before the newest season).

    The newest season in `seasons` gets weight 1. Older seasons play a bit
    differently (rule changes, more passing today), so they count less.
    """
    years_back = seasons.max() - seasons
    return (decay ** years_back).to_numpy(dtype=np.float32)
