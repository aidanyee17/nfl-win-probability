# NFL Win Probability

Predicts, after every play, the chance that the team with the ball wins the game.

- **Python pipeline:** downloads NFL play-by-play data (2021–2024) from
  [nflverse](https://github.com/nflverse), builds features, and trains a
  logistic regression and an XGBoost model.
- **C++ live tracker:** follows a live game on ESPN and prints the win
  probability after every play, using the trained XGBoost model.

```
Q2 0:25 | PIT 6 - JAX 17 | PIT ball, 1st & 10 at JAX 31 | PIT win prob: 12.4% | JAX (home): 87.6%
```

## Results

On 228 test games the models never saw during training:

| Model | Log loss (lower is better) | Accuracy |
|---|---|---|
| Logistic regression | 0.4669 | 76.8% |
| **XGBoost** | **0.4577** | **77.8%** |
| nflverse `wp` (no Vegas line) | 0.4940 | 73.8% |
| nflverse `vegas_wp` | 0.4462 | 78.2% |

- **Log loss**: how good the probabilities are. It punishes confident wrong guesses heavily.
- **Accuracy**: how often the team given more than 50% actually won.

## Project layout

```
src/                 Python pipeline
  load_data.py         1. download play-by-play data
  features.py          2. build features and labels
  train.py             3. train + evaluate; exports models/wp_model.json
live/                C++ live tracker (has its own README)
  CMakeLists.txt
  src/                 espn, features, model, main
tests/
  check_cpp_parity.py  checks the C++ tracker matches Python
notebooks/
  explore.ipynb        plots win probability over one game
data/                downloaded data      (created by scripts, not in git)
models/              trained models       (created by scripts, not in git)
```

## Quick start

```bash
# 1. Python setup
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
brew install libomp                 # macOS only: XGBoost needs OpenMP

# 2. Data + model
python src/load_data.py             # download data (~1-2 min)
python src/features.py              # build features
python src/train.py                 # train + print results

# 3. Explore
jupyter notebook notebooks/explore.ipynb
```

To build and run the live tracker, see **[live/README.md](live/README.md)**.

## How it works

1. **Load data**: every play from 2021–2024 with `nflreadpy`.
2. **Build features**: for each play, the game situation from the view of the
   team with the ball: score difference, time left, down, distance, field
   position, timeouts, home field, who gets the 2nd-half kickoff, and the Vegas spread.
3. **Label**: `1` if the team with the ball went on to win, `0` if it lost (ties removed).
4. **Train**: games are split into train and test sets as whole games, so the
   model never sees plays from a test game during training.
5. **Evaluate**: compare against nflverse's own win probability models.

## Known limits

- The model doesn't know when a game is basically over (e.g. down 3 with 9
  seconds left at your own 20 still shows about 20%) and doesn't treat overtime
  specially. Adding features for these is a good next step.
