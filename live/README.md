# Live tracker (C++)

Follows a live NFL game on ESPN and prints the win probability after every play:

```
Q2 0:25 | PIT 6 - JAX 17 | PIT ball, 1st & 10 at JAX 31 | PIT win prob: 12.4% | JAX (home): 87.6%
```

It runs the same XGBoost model the Python pipeline trains (`models/wp_model.json`).

All commands below are run from the **repo root**.

## Install (macOS)

You need Apple's compiler (`xcode-select --install` if `c++ --version` fails),
plus these. libcurl already comes with macOS.

```bash
brew install cmake nlohmann-json xgboost libomp
```

## Build

The tracker loads `models/wp_model.json`, so train the model first
(see the [main README](../README.md)).

```bash
python src/train.py                 # writes models/wp_model.json + feature_order.txt
cmake -S live -B live/build         # set up the build (once)
cmake --build live/build            # compile (re-run after editing C++ code)
```

## Run

```bash
live/build/wp_tracker                                  # pick one of today's games, follow it live
live/build/wp_tracker --game 401873123                 # follow a game by its ESPN id
live/build/wp_tracker --replay 401873122               # replay a finished game (testing)
live/build/wp_tracker --replay 401873122 --delay 500   # ...with a pause between plays
live/build/wp_tracker --help                           # all options
```

The ESPN game id is the number in an ESPN game URL (`.../game/_/gameId/401873122`).
Live mode checks ESPN every 10 seconds; press Ctrl+C to stop. Network errors are
reported and retried; halftime and the end of the game are announced.

## Code

| File | What it does |
|---|---|
| `src/espn.cpp` | downloads ESPN's JSON (libcurl) and reads it (nlohmann/json) |
| `src/features.cpp` | turns ESPN plays into the model's 11 features |
| `src/model.cpp` | loads and runs the model with XGBoost's C API |
| `src/main.cpp` | game menu, polling loop, printing, test modes |

## How live features are built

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

## Check C++ against Python

```bash
python tests/check_cpp_parity.py                       # default game: 2024_10_DET_HOU
python tests/check_cpp_parity.py --game 2024_01_TEN_CHI
```

1. **Model:** sends 2,000 rows through both Python and C++; probabilities must match.
2. **Features:** replays a 2024 game from ESPN in C++ and compares every feature
   with nflverse's values for the same moments. A few plays can't be paired up
   because ESPN occasionally skips a play or records its clock a few seconds off.
