# NFL Win Probability

Predicts, after every play, the chance that the team with the ball wins the game.

- **Model:** trained on NFL play-by-play data (2021–2024) from
  [nflverse](https://github.com/nflverse), with logistic regression and XGBoost.
- **Live tracker:** follows a live game on ESPN and prints the win probability
  after every play.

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
src/
  load_data.py         1. download play-by-play data
  features.py          2. build features and labels (the official feature list)
  train.py             3. train + evaluate; saves models/wp_model.json
  live.py              live tracker: run this to follow a game
  espn.py                - downloads and reads ESPN's game data
  live_features.py       - turns ESPN plays into the model's features
tests/
  check_live_features.py   checks live features match the training data
notebooks/
  explore.ipynb        plots win probability over one game
data/                  downloaded data   (created by scripts, not in git)
models/                trained models    (created by scripts, not in git)
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
brew install libomp                 # macOS only: XGBoost needs OpenMP
```

## Train the model

```bash
python src/load_data.py             # download data (~1-2 min)
python src/features.py              # build features
python src/train.py                 # train + print results
jupyter notebook notebooks/explore.ipynb   # optional: plot a game
```

## Live tracker

```bash
python src/live.py                                  # pick one of today's games, follow it live
python src/live.py --game 401873123                 # follow a game by its ESPN id
python src/live.py --replay 401873122               # replay a finished game (for testing)
python src/live.py --replay 401873122 --delay 500   # ...with a pause between plays
python src/live.py --help                           # all options
```

The ESPN game id is the number in an ESPN game URL (`.../game/_/gameId/401873122`).
Live mode checks ESPN every 10 seconds; press Ctrl+C to stop. Network errors are
reported and retried; halftime and the end of the game are announced.

### How live features are built

Every feature is from the view of the team with the ball, the same as in training:

| Feature | Where it comes from live |
|---|---|
| score, down, distance, clock | the next play's `start` on ESPN (the newest play uses its `end` and the current clock) |
| `yardline_100` | ESPN's `yardLine` (its `yardsToEndzone` field is often wrong) |
| timeouts | counted from ESPN's "Timeout #N by TEAM" entries, reset each half |
| `receive_2h_ko` | the team that kicked off first receives the 2nd-half kickoff |
| `spread_line` | ESPN `pickcenter` (sign flipped: ESPN uses - for the favorite) |

After a score (or at halftime) the next snap is a kickoff, so the tracker
estimates "receiving team, 1st & 10 at its own 30".

**Missing betting line:** ESPN drops the line for old games. Pass it yourself
with `--spread X` (+X = home team favored by X), or the tracker uses 0 and warns you.

### Check the live features

```bash
python tests/check_live_features.py                       # default game: 2024_10_DET_HOU
python tests/check_live_features.py --game 2024_01_TEN_CHI
```

Replays a 2024 game from ESPN with the live code and compares every feature with
nflverse's values for the same moments. A few plays can't be paired up because
ESPN occasionally skips a play or records its clock a few seconds off.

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
