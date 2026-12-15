"""The three models, combined live exactly as they were trained.

    step 1  XGBoost          raw = XGBoost's raw score (log-odds)        -> XGB win prob
    step 2  + LSTM           raw + LSTM correction                        -> "+LSTM" win prob
    step 3  + late-game      raw + late-game correction                   -> "+late" win prob
    final   before 3:30 left: +LSTM.  3:00 or less (and overtime): +late.
            in between: blend from +LSTM to +late (late_model.blend_weight).

Why does the late-game step start from XGBoost's raw score, not from +LSTM?
Because that's how it was trained: train_late.py gave it XGBoost's raw score
(both as its starting point and as an input), never the LSTM's. Feeding it
XGBoost + LSTM would hand it numbers it never saw in training, so its
correction would be partly double-counted. So in the late game its correction
REPLACES the LSTM's, and the blend hands over from one to the other.

Fallbacks: if a step can't run (model file missing, onnxruntime not
installed, missing data for a play), that play uses the step before it, and a
short warning is printed once.

Uses onnxruntime for the LSTM (models/wp_lstm.onnx), so no PyTorch is needed.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import MODEL_DIR
from features import FEATURES
from late_model import LateModel, blend_weight, sigmoid
from live_sequences import snapshot_sequences

LSTM_ONNX_FILE = MODEL_DIR / "wp_lstm.onnx"
LSTM_SCALER_FILE = MODEL_DIR / "lstm_scaler.json"


@dataclass
class Prediction:
    """All the steps for one play, for the team with the ball."""
    xgb_raw: float
    xgb_wp: float
    lstm_correction: float | None   # None = LSTM step didn't run
    lstm_wp: float                  # = xgb_wp if the LSTM didn't run
    late_correction: float | None   # None = late-game step didn't run (or not late yet)
    late_wp: float | None
    late_weight: float              # 0 = not late yet, 1 = late-game model only
    final_wp: float


class Warnings:
    """Print each kind of warning only once."""

    def __init__(self, out=print):
        self.seen, self.out = set(), out

    def once(self, key, message):
        if key not in self.seen:
            self.seen.add(key)
            self.out(f"[!] {message}")


class LivePredictor:
    def __init__(self, xgb_model, use_lstm=True, use_late=True, warnings=None):
        self.xgb = xgb_model
        self.warn = warnings or Warnings()
        self.lstm = self.scaler = None
        self.late = None
        if use_lstm:
            self._load_lstm()
        if use_late:
            try:
                self.late = LateModel()
            except Exception as error:   # missing file, bad file...
                self.warn.once("late-load", f"Late-game model not available ({error}). "
                                            "Using XGBoost + LSTM in the last minutes.")

    def _load_lstm(self):
        try:
            import onnxruntime as ort
            from sequences import Scaler
            if not LSTM_ONNX_FILE.exists():
                raise FileNotFoundError(f"{LSTM_ONNX_FILE.name} not found (run src/export_lstm_onnx.py)")
            self.scaler = Scaler.load(LSTM_SCALER_FILE)
            self.lstm = ort.InferenceSession(str(LSTM_ONNX_FILE), providers=["CPUExecutionProvider"])
        except Exception as error:
            self.lstm = self.scaler = None
            self.warn.once("lstm-load", f"LSTM not available ({error}). Using XGBoost alone before the late game.")

    def lstm_corrections(self, game, snapshots, spread_line_home):
        """LSTM correction per snapshot (NaN where it couldn't run)."""
        out = np.full(len(snapshots), np.nan)
        if self.lstm is None or not snapshots:
            return out
        try:
            X = self.scaler.transform(snapshot_sequences(game, snapshots, spread_line_home))
            out[:] = self.lstm.run(["correction"], {"sequences": X})[0]
        except Exception as error:
            self.warn.once("lstm-run", f"LSTM step failed ({error}). Using XGBoost alone for those plays.")
        return out

    def late_corrections(self, snapshots, xgb_raw, weight):
        """Late-game correction per snapshot (NaN where not late or it couldn't run)."""
        out = np.full(len(snapshots), np.nan)
        need = [i for i in range(len(snapshots)) if weight[i] > 0]
        if self.late is None or not need:
            return out
        have = [i for i in need if snapshots[i].late]
        if len(have) < len(need):
            self.warn.once("late-data", "Some late-game inputs are missing. Those plays use XGBoost + LSTM.")
        if not have:
            return out
        try:
            rows = pd.DataFrame([{**snapshots[i].features, **snapshots[i].late} for i in have])
            out[have] = self.late.raw_score(rows, xgb_raw[have]) - xgb_raw[have]
        except Exception as error:
            self.warn.once("late-run", f"Late-game step failed ({error}). Using XGBoost + LSTM.")
        return out

    def predict(self, game, snapshots, spread_line_home):
        if not snapshots:
            return []
        rows = pd.DataFrame([s.features for s in snapshots], columns=FEATURES)
        xgb_raw = self.xgb.predict(rows, output_margin=True).astype(float)

        lstm = self.lstm_corrections(game, snapshots, spread_line_home)
        weight = blend_weight([s.period for s in snapshots],
                              [s.features["game_seconds_remaining"] for s in snapshots])
        late = self.late_corrections(snapshots, xgb_raw, weight)

        out = []
        for i in range(len(snapshots)):
            xgb_wp = float(sigmoid(xgb_raw[i]))
            lstm_wp = float(sigmoid(xgb_raw[i] + lstm[i])) if not np.isnan(lstm[i]) else xgb_wp
            late_ok = not np.isnan(late[i])
            late_wp = float(sigmoid(xgb_raw[i] + late[i])) if late_ok else None
            w = float(weight[i]) if late_ok else 0.0
            final = (1 - w) * lstm_wp + w * late_wp if late_ok else lstm_wp
            out.append(Prediction(
                xgb_raw=float(xgb_raw[i]), xgb_wp=xgb_wp,
                lstm_correction=None if np.isnan(lstm[i]) else float(lstm[i]), lstm_wp=lstm_wp,
                late_correction=float(late[i]) if late_ok else None, late_wp=late_wp,
                late_weight=w, final_wp=float(final)))
        return out
