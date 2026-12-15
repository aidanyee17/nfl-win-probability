"""Build "the last 10 plays" for every play, for the LSTM.

For each play the XGBoost model predicts on (each row of data/features.parquet),
we collect that play plus the 9 plays before it in the same game. Each step has:
  - the game situation (the same 11 features XGBoost uses)
  - what happened on that play: yards gained, play type, turnover, first down
  - whether the ball changed hands since the previous play

Rules:
  - Everything is from the view of the CURRENT play's possession team ("P"),
    even for earlier plays when the other team had the ball.
  - No peeking at the future: the current play is described as it looks BEFORE
    the snap, so its result (yards, play type, turnover, first down) is zeroed.
  - Plays are ordered as in nflverse's file (order_sequence). play_id is NOT
    always in time order.
  - Early in a game there are fewer than 9 earlier plays: missing steps are all zeros.

Run:  python src/sequences.py
Input:  data/pbp_2021_2024.parquet, data/features.parquet
Output: data/sequences.npz  (unscaled; train_lstm.py scales it)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PBP_FILE = DATA_DIR / "pbp_2021_2024.parquet"
FEATURES_FILE = DATA_DIR / "features.parquet"
OUTPUT_FILE = DATA_DIR / "sequences.npz"

SEQ_LEN = 10

PLAY_TYPES = ["pass", "run", "punt", "field_goal", "kickoff", "extra_point",
              "no_play", "qb_kneel", "qb_spike", "other"]

# The numbers in each step, in order. (This is the LSTM's input layout.)
STATE_FEATURES = [
    "score_differential", "game_seconds_remaining", "half_seconds_remaining",
    "down", "ydstogo", "yardline_100", "posteam_timeouts_remaining",
    "defteam_timeouts_remaining", "home", "receive_2h_ko", "spread_line",
]
RESULT_FEATURES = ["yards_gained"] + [f"play_{t}" for t in PLAY_TYPES] + \
                  ["turnover", "first_down"]
SEQ_FEATURES = STATE_FEATURES + ["has_ball", "possession_changed"] + RESULT_FEATURES + ["is_real"]

# Numbers that get scaled (the rest are already 0/1)
CONTINUOUS = ["score_differential", "game_seconds_remaining", "half_seconds_remaining",
              "down", "ydstogo", "yardline_100", "posteam_timeouts_remaining",
              "defteam_timeouts_remaining", "spread_line", "yards_gained"]

COL = {name: i for i, name in enumerate(SEQ_FEATURES)}


def build_steps(pbp: pd.DataFrame) -> pd.DataFrame:
    """One row per play that has a possession team, described from the HOME
    team's view (so it can be flipped to either team later)."""
    df = pbp[pbp["posteam"].notna()].sort_values(["game_id", "order_sequence"]).copy()
    home_has_ball = df["posteam"] == df["home_team"]
    flip = np.where(home_has_ball, 1, -1)

    prev_posteam = df.groupby("game_id")["posteam"].shift(1)
    play_type = df["play_type"].where(df["play_type"].isin(PLAY_TYPES[:-1]), "other")

    steps = pd.DataFrame({
        "game_id": df["game_id"].to_numpy(),
        "play_id": df["play_id"].to_numpy(),
        "home_has_ball": home_has_ball.to_numpy(),
        "home_score_diff": (df["score_differential"] * flip).to_numpy(),
        "game_seconds_remaining": df["game_seconds_remaining"].to_numpy(),
        "half_seconds_remaining": df["half_seconds_remaining"].to_numpy(),
        "down": df["down"].to_numpy(),
        "ydstogo": df["ydstogo"].to_numpy(),
        "yardline_100": df["yardline_100"].to_numpy(),
        "home_timeouts": df["home_timeouts_remaining"].to_numpy(),
        "away_timeouts": df["away_timeouts_remaining"].to_numpy(),
        "home_spread": df["spread_line"].to_numpy(),            # + = home favored
        # home_opening_kickoff = 1: home received first, so AWAY gets the 2nd-half kickoff
        "home_gets_2h_ball": (df["home_opening_kickoff"] == 0).to_numpy(),
        "first_half": (df["game_half"] == "Half1").to_numpy(),
        "yards_gained": df["yards_gained"].to_numpy(),           # by the team with the ball
        "play_type": play_type.to_numpy(),
        "turnover": ((df["interception"] == 1) | (df["fumble_lost"] == 1)).to_numpy(),
        "first_down": (df["first_down"] == 1).to_numpy(),
        "possession_changed": (prev_posteam.notna() & (prev_posteam != df["posteam"])).to_numpy(),
    })
    return steps.fillna(0).reset_index(drop=True)


def build_sequences(pbp: pd.DataFrame, features: pd.DataFrame) -> np.ndarray:
    """Returns X with shape (plays, SEQ_LEN, len(SEQ_FEATURES)), one sequence per
    row of `features`, in the same order. The last step is the current play."""
    steps = build_steps(pbp)

    # Where is each current play in the steps table?
    steps["step_index"] = np.arange(len(steps))
    current = features[["game_id", "play_id"]].merge(
        steps[["game_id", "play_id", "step_index"]], on=["game_id", "play_id"], how="left")
    if current["step_index"].isna().any():
        raise ValueError("some plays in features.parquet weren't found in the play-by-play")
    cur = current["step_index"].to_numpy(dtype=int)

    # Index of each game's first step, so windows never reach into the previous game
    game_start = steps.groupby("game_id")["step_index"].transform("min").to_numpy()

    # window[i] = indexes of the 10 steps ending at the current play (oldest first)
    window = cur[:, None] + np.arange(-(SEQ_LEN - 1), 1)[None, :]
    is_real = window >= game_start[cur][:, None]          # False = padding before the game
    window = np.where(is_real, window, 0)                 # any valid index; zeroed below

    def take(column):
        return steps[column].to_numpy(dtype=np.float32)[window]

    # --- Flip everything to the current possession team's view ---
    p_is_home = steps["home_has_ball"].to_numpy()[cur][:, None]   # (plays, 1)
    sign = np.where(p_is_home, 1.0, -1.0).astype(np.float32)
    has_ball = take("home_has_ball") == p_is_home                  # did P have the ball?
    home_to, away_to = take("home_timeouts"), take("away_timeouts")
    p_gets_2h = np.where(p_is_home, take("home_gets_2h_ball"), 1 - take("home_gets_2h_ball"))
    yardline = take("yardline_100")

    X = np.zeros((len(cur), SEQ_LEN, len(SEQ_FEATURES)), dtype=np.float32)
    X[..., COL["score_differential"]] = sign * take("home_score_diff")
    X[..., COL["game_seconds_remaining"]] = take("game_seconds_remaining")
    X[..., COL["half_seconds_remaining"]] = take("half_seconds_remaining")
    X[..., COL["down"]] = take("down")
    X[..., COL["ydstogo"]] = take("ydstogo")
    # distance P needs to score: if the other team had the ball, flip the field
    X[..., COL["yardline_100"]] = np.where(has_ball, yardline, 100 - yardline)
    X[..., COL["posteam_timeouts_remaining"]] = np.where(p_is_home, home_to, away_to)
    X[..., COL["defteam_timeouts_remaining"]] = np.where(p_is_home, away_to, home_to)
    X[..., COL["home"]] = np.broadcast_to(p_is_home, has_ball.shape)
    X[..., COL["receive_2h_ko"]] = p_gets_2h * take("first_half")
    X[..., COL["spread_line"]] = sign * take("home_spread")
    X[..., COL["has_ball"]] = has_ball
    X[..., COL["possession_changed"]] = take("possession_changed")
    # yards gained BY P's side (negative when the other team gained them)
    X[..., COL["yards_gained"]] = np.where(has_ball, 1, -1) * take("yards_gained")
    play_type = steps["play_type"].to_numpy()[window]
    for t in PLAY_TYPES:
        X[..., COL[f"play_{t}"]] = play_type == t
    X[..., COL["turnover"]] = take("turnover")
    X[..., COL["first_down"]] = take("first_down")
    X[..., COL["is_real"]] = is_real

    # No peeking: the current play's RESULT hasn't happened yet
    for name in RESULT_FEATURES:
        X[:, -1, COL[name]] = 0
    # Padding steps are all zeros
    X[~is_real] = 0
    return X


# ---------- Scaling ----------

class Scaler:
    """Rescales the continuous numbers to mean 0, spread 1 (like StandardScaler).
    Fit on TRAINING sequences only; padding steps are ignored and stay 0."""

    def __init__(self, mean=None, std=None):
        self.mean, self.std = mean, std
        self.idx = [COL[name] for name in CONTINUOUS]

    def fit(self, X):
        real = X[..., COL["is_real"]] == 1
        values = X[..., self.idx][real]                  # (real steps, continuous)
        self.mean = values.mean(axis=0)
        self.std = values.std(axis=0) + 1e-6
        return self

    def transform(self, X):
        X = X.copy()
        real = X[..., COL["is_real"]] == 1
        X[..., self.idx] = (X[..., self.idx] - self.mean) / self.std
        X[~real] = 0                                     # keep padding at exactly 0
        for name in RESULT_FEATURES:                     # keep "no result yet" at 0
            X[:, -1, COL[name]] = 0
        return X.astype(np.float32)

    def save(self, path):
        Path(path).write_text(json.dumps({
            "seq_len": SEQ_LEN,
            "features": SEQ_FEATURES,
            "continuous": CONTINUOUS,
            "mean": [float(m) for m in self.mean],
            "std": [float(s) for s in self.std],
            "notes": "x_scaled = (x - mean) / std for the continuous features; "
                     "padding steps are all 0; the last step's result features are 0.",
        }, indent=2))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        if d["features"] != SEQ_FEATURES:
            raise ValueError(f"{path} was made for different sequence features")
        return cls(np.array(d["mean"], dtype=np.float32), np.array(d["std"], dtype=np.float32))


def main():
    print("Reading data...")
    pbp = pd.read_parquet(PBP_FILE)
    features = pd.read_parquet(FEATURES_FILE)

    X = build_sequences(pbp, features)

    # Sanity check: the current step must match the XGBoost features exactly
    for name in STATE_FEATURES:
        if not np.allclose(X[:, -1, COL[name]], features[name].to_numpy()):
            raise AssertionError(f"current-play {name} doesn't match features.parquet")

    print(f"Built {X.shape[0]:,} sequences of {SEQ_LEN} plays x {X.shape[2]} numbers.")
    print(f"Average real (non-padding) plays per sequence: {X[..., COL['is_real']].sum(1).mean():.1f}")
    np.savez(OUTPUT_FILE, X=X,
             game_id=features["game_id"].to_numpy(), play_id=features["play_id"].to_numpy())
    print(f"Saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
