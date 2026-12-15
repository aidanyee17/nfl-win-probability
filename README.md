# NFL Win Probability

A machine learning model that predicts, after every play, the chance that the
team with the ball wins the game. It learns from NFL play-by-play data
(2021–2024) from [nflverse](https://github.com/nflverse).

> Status: v1, trained on past seasons. Live, in-game predictions come next.

## How it works

1. **Load data**: download every play from 2021–2024 with `nflreadpy`.
2. **Build features**: for each play, keep the game situation: score difference,
   time left, down, distance, field position, timeouts, home field, who gets the
   2nd-half kickoff, and the Vegas point spread.
3. **Label**: `1` if the team with the ball went on to win, `0` if it lost (ties removed).
4. **Train**: fit a logistic regression and an XGBoost model. Games are split
   into train and test sets as whole games, so the model never sees plays from a
   test game during training.
5. **Evaluate**: compare log loss and accuracy against nflverse's own `wp` model.

## Project layout

```
data/        downloaded and processed data (not in git)
models/      trained models (not in git)
notebooks/   explore.ipynb: plots win probability over one game
src/
  load_data.py   download play-by-play data
  features.py    build features and labels
  train.py       train and evaluate the models
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# macOS only: XGBoost needs OpenMP
brew install libomp
```

## Run it

```bash
python src/load_data.py   # download data (~1-2 min)
python src/features.py    # build features
python src/train.py       # train + print results
jupyter notebook notebooks/explore.ipynb
```

## Metrics

- **Log loss**: how good the probabilities are. Lower is better. It punishes
  confident wrong guesses heavily.
- **Accuracy**: how often the team given more than 50% actually won.
