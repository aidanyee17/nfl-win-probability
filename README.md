# NFL Win Probability

A machine learning model that predicts, after every play, the chance that the
team with the ball wins the game. It learns from NFL play-by-play data
(2021–2024) from [nflverse](https://github.com/nflverse).

> Status: v1. Trained on past seasons, with a C++ program that tracks live games.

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
  load_data.py         download play-by-play data
  features.py          build features and labels
  train.py             train and evaluate the models; exports models/wp_model.json
tests/
  check_cpp_parity.py  check the C++ tracker matches Python
live/        C++ live tracker (see below)
  src/espn.cpp      download + read ESPN's JSON
  src/features.cpp  turn ESPN plays into the model's 11 features
  src/model.cpp     run the XGBoost model (C API)
  src/main.cpp      menu, polling loop, printing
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

## Live tracker (C++)

A C++ program that follows a live game on ESPN and prints the win probability
after every play:

```
Q2 0:25 | PIT 6 - JAX 17 | PIT ball, 1st & 10 at JAX 31 | PIT win prob: 12.4% | JAX (home): 87.6%
```

### Install (macOS)

You need Apple's compiler (`xcode-select --install` if `c++ --version` fails),
plus these. libcurl already comes with macOS.

```bash
brew install cmake nlohmann-json xgboost libomp
```

### Build

The tracker loads `models/wp_model.json`, so train the model first.

```bash
python src/train.py                 # writes models/wp_model.json + feature_order.txt
cmake -S live -B live/build         # set up the build (once)
cmake --build live/build            # compile (re-run after editing C++ code)
```

### Run

```bash
live/build/wp_tracker                          # pick one of today's games, follow it live
live/build/wp_tracker --game 401873123         # follow a game by its ESPN id
live/build/wp_tracker --replay 401873122       # replay a finished game (testing)
live/build/wp_tracker --replay 401873122 --delay 500   # ...with a pause between plays
live/build/wp_tracker --help                   # all options
```

The ESPN game id is the number in an ESPN game URL (`.../game/_/gameId/401873122`).
The live mode checks ESPN every 10 seconds; press Ctrl+C to stop. Network errors
are reported and retried; halftime and the end of the game are announced.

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

### Check C++ against Python

```bash
python tests/check_cpp_parity.py                       # default game: 2024_10_DET_HOU
python tests/check_cpp_parity.py --game 2024_01_TEN_CHI
```

1. **Model:** sends 2,000 rows through both Python and C++; probabilities must match.
2. **Features:** replays a 2024 game from ESPN in C++ and compares every feature
   with nflverse's values for the same moments. A few plays can't be paired up
   because ESPN occasionally skips a play or records its clock a few seconds off.

### Known limits

- The model doesn't know when a game is basically over (e.g. down 3 with 9
  seconds left at your own 20 still shows about 20%) and doesn't treat overtime
  specially. Adding features for these is a good next step.
