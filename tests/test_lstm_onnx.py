"""Check that the exported ONNX LSTM gives the same corrections as PyTorch.

Run (after src/train_lstm.py and src/export_lstm_onnx.py):
    python tests/test_lstm_onnx.py
"""

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))   # so we can import our own code from src/
from lstm_model import load_lstm, predict_corrections  # noqa: E402
from sequences import Scaler  # noqa: E402

TOLERANCE = 1e-4   # log-odds; about 0.0025 percentage points of win probability


def main():
    # Real sequences from test games, scaled with the SAVED scaling values,
    # exactly as another program would do it
    df = pd.read_parquet(ROOT / "data" / "features.parquet")
    seq = np.load(ROOT / "data" / "sequences.npz", allow_pickle=True)
    test_games = set((ROOT / "models" / "test_games.txt").read_text().split())
    rows = np.flatnonzero(df["game_id"].isin(test_games).to_numpy())
    rows = np.random.default_rng(0).choice(rows, 3000, replace=False)
    X = Scaler.load(ROOT / "models" / "lstm_scaler.json").transform(seq["X"][rows])

    torch_out = predict_corrections(load_lstm(), X)
    session = ort.InferenceSession(str(ROOT / "models" / "wp_lstm.onnx"),
                                   providers=["CPUExecutionProvider"])

    ok = True
    # One big batch, one play at a time (like live tracking), and odd batch sizes
    for name, batch in [("batch of 3000", 3000), ("one at a time", 1), ("batches of 7", 7)]:
        onnx_out = np.concatenate([
            session.run(["correction"], {"sequences": X[i:i + batch]})[0]
            for i in range(0, len(X) if batch != 1 else 200, batch)])
        diff = np.abs(onnx_out - torch_out[:len(onnx_out)]).max()
        passed = diff < TOLERANCE
        ok &= passed
        print(f"{name:<15} {len(onnx_out):5} sequences  biggest difference {diff:.1e}  "
              f"->  {'PASS' if passed else 'FAIL'}")

    # The corrections shouldn't all be zero (that would mean an untrained model)
    nonzero = np.abs(torch_out).mean() > 1e-3
    ok &= nonzero
    print(f"corrections are not all zero: {'PASS' if nonzero else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
