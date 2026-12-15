"""Export ONLY the LSTM correction to ONNX, a portable model file that other
programs can run without PyTorch (onnxruntime in Python, C++, ...).

To get a win probability elsewhere:
    1. scale the 10-play sequence with models/lstm_scaler.json
    2. correction = run models/wp_lstm.onnx  (input "sequences": [batch, 10, 27])
    3. raw = XGBoost's raw score (log-odds) from models/wp_model.json
    4. win probability = 1 / (1 + exp(-(raw + correction)))

Run (after src/train_lstm.py):  python src/export_lstm_onnx.py
Output: models/wp_lstm.onnx
"""

from pathlib import Path

import onnx
import torch

from lstm_model import load_lstm
from sequences import SEQ_FEATURES, SEQ_LEN

ROOT = Path(__file__).resolve().parent.parent
ONNX_FILE = ROOT / "models" / "wp_lstm.onnx"


def main():
    model = load_lstm()  # on the CPU, in evaluation mode (dropout off)
    # The example batch must NOT be 1: the exporter locks a size of 1 in place,
    # even when we say the batch size can change.
    example = torch.zeros(2, SEQ_LEN, len(SEQ_FEATURES))
    torch.onnx.export(
        model, (example,), ONNX_FILE,
        input_names=["sequences"], output_names=["correction"],
        # the batch size can change (1 play live, thousands when testing)
        dynamic_shapes={"x": {0: torch.export.Dim("batch")}},
        dynamo=True,          # the newer exporter (needs onnxscript)
        external_data=False,  # keep the weights inside the .onnx file (one file to copy)
    )
    leftover = ONNX_FILE.with_name(ONNX_FILE.name + ".data")   # from older exports
    leftover.unlink(missing_ok=True)
    onnx.checker.check_model(onnx.load(ONNX_FILE))   # is the file well-formed?
    print(f"Saved {ONNX_FILE} (input 'sequences' [batch, {SEQ_LEN}, {len(SEQ_FEATURES)}], "
          f"output 'correction' [batch])")


if __name__ == "__main__":
    main()
