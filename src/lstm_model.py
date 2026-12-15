"""The LSTM correction model, and helpers to combine it with XGBoost.

    win probability = sigmoid(XGBoost raw score + LSTM correction)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

# Don't import xgboost here: on macOS it can't share a program with PyTorch
# (see score_baselines.py). We read its saved scores instead.

ROOT = Path(__file__).resolve().parent.parent
SCORES_FILE = ROOT / "data" / "baseline_scores.parquet"
LSTM_FILE = ROOT / "models" / "wp_lstm.pt"


class CorrectionLSTM(nn.Module):
    """Reads a sequence of plays (batch, 10, features) and outputs one number per
    sequence: how much to nudge XGBoost's log-odds up or down."""

    def __init__(self, n_features, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.config = {"n_features": n_features, "hidden": hidden,
                       "layers": layers, "dropout": dropout}
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, 1)
        # Start at zero: before training, the correction is exactly 0, so the
        # combined model gives exactly XGBoost's answer.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        outputs, _ = self.lstm(x)              # the LSTM's output after each play
        last = outputs[:, -1, :]               # after reading the current play
        return self.head(last).squeeze(-1)     # one correction per sequence


def load_baseline_scores(df):
    """XGBoost's raw score (log-odds) and logistic regression's probability for
    each play in df, saved by score_baselines.py."""
    if not SCORES_FILE.exists():
        raise SystemExit(f"Can't find {SCORES_FILE}. Run python src/score_baselines.py")
    scores = pd.read_parquet(SCORES_FILE)
    merged = df[["game_id", "play_id"]].merge(scores, on=["game_id", "play_id"], how="left")
    if merged["xgb_raw"].isna().any():
        raise SystemExit("Saved scores are out of date: re-run python src/score_baselines.py")
    return merged


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def pick_device():
    """Use the Mac's GPU ("mps") when available, otherwise the CPU."""
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


@torch.no_grad()
def predict_corrections(model, X, batch_size=4096, device=None):
    """LSTM corrections (log-odds) for scaled sequences X."""
    device = device or next(model.parameters()).device
    model.eval()
    out = [model(torch.from_numpy(X[i:i + batch_size]).to(device)).cpu().numpy()
           for i in range(0, len(X), batch_size)]
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def save_lstm(model, path=LSTM_FILE):
    torch.save({"config": model.config, "state_dict": model.state_dict()}, path)


def load_lstm(path=LSTM_FILE, device="cpu"):
    if not Path(path).exists():
        raise SystemExit(f"Can't find {path}. Train it first: python src/train_lstm.py")
    saved = torch.load(path, map_location=device)
    model = CorrectionLSTM(**saved["config"])
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval()
