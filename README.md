# NFL Win Probability

Predicts, after every play, the chance that the team with the ball wins the game.

- **Models:** trained on NFL play-by-play data (2006–2025, about 800,000 plays)
  from [nflverse](https://github.com/nflverse): XGBoost, an LSTM that corrects
  XGBoost using the last 10 plays, and a late-game model for the last 3
  minutes and overtime (plus logistic regression as a baseline).
- **Live tracker:** follows a live game on ESPN and prints, after every play,
  each model's win probability and the final one.
- **Website:** a Streamlit site that replays games and follows live ones from
  the tracker's CSV files (see [Website](#website)).

```
Q4 0:40 | CAR 13 - GB 13 | CAR ball, 1st & 10 at GB 31 | XGB 28.9% | +LSTM 67.0% | +late 72.5% | CAR win prob: 72.5%
```

## Results

On 228 test games (2021–2024) the models never saw during training. "Old" is
the first version, trained on 2021–2024 only; "new" is trained on 2006–2025.
The test games are the same in both, so the numbers compare directly.

| Model | Old log loss | New log loss | New accuracy |
|---|---|---|---|
| Logistic regression | 0.4669 | 0.4644 | 77.1% |
| XGBoost | 0.4577 | 0.4542 | 77.6% |
| **XGBoost + LSTM** | 0.4588 | **0.4524** | **78.0%** |
| nflverse `wp` (no Vegas line) | 0.4940 | 0.4940 | 73.8% |
| nflverse `vegas_wp` | 0.4462 | 0.4462 | 78.2% |

- **Log loss**: how good the probabilities are. It punishes confident wrong guesses heavily.
- **Accuracy**: how often the team given more than 50% actually won.

## Project layout

```
src/
  config.py            settings: seasons, how much older seasons count, file paths
  training_data.py     which games are train/validation/test, season weights
  load_data.py         1. download play-by-play data (cached per season)
  features.py          2. build features and labels (the official feature list)
  train.py             3. train + evaluate; saves models/wp_model.json
  live.py              live tracker: run this to follow a game
  espn.py                - downloads and reads ESPN's game data (plays, drives)
  live_features.py       - turns ESPN plays into the features (main + late-game)
  live_sequences.py      - builds the LSTM's 10-play sequences from ESPN
  live_models.py         - runs XGBoost -> LSTM -> late-game, as trained
  sequences.py         XGBoost + LSTM: build the last-10-plays sequences
  score_baselines.py   XGBoost + LSTM: save XGBoost's scores for every play
  lstm_model.py        XGBoost + LSTM: the LSTM correction model
  train_lstm.py        XGBoost + LSTM: train + report
  learning_curve.py    XGBoost + LSTM: would more data help?
  test_game.py         XGBoost + LSTM: see one test game play by play
  plot_game_lstm.py    XGBoost + LSTM: compare both on one game
  export_lstm_onnx.py  XGBoost + LSTM: export the LSTM to models/wp_lstm.onnx
  late_features.py     late-game: plays + features (shared with the live tracker)
  train_late.py        late-game: train, compare versions, save models/wp_late.json
  late_model.py        late-game: load + predict, and the 3:30-3:00 blend
  report_late.py       late-game: results on 2025, calibration, example games
  make_game_csvs.py    website: save tracker CSVs for finished games -> data/games/
app/
  app.py               the website (Streamlit): reads data/games/ and reports/
tests/
  check_live_features.py   checks live replay = offline pipeline (features + all models)
  test_lstm_onnx.py        checks the ONNX LSTM matches PyTorch
notebooks/
  explore.ipynb        plots win probability over one game
splits/                the fixed validation and test games
reports/               results and charts from the XGBoost + LSTM report
data/games/            game CSVs for the website (in git)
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
python src/load_data.py             # download data (first time ~1 min; cached after that)
python src/features.py              # build features
python src/train.py                 # train + print results
jupyter notebook notebooks/explore.ipynb   # optional: plot a game
```

### Settings (`src/config.py`)

| Setting | Default | What it does |
|---|---|---|
| `FIRST_SEASON`, `LAST_SEASON` | 2006, 2025 | seasons to download and train on (2026 is still being played) |
| `SEASON_WEIGHT_DECAY` | 0.9 | how much older seasons count: weight = 0.9 ^ (years before 2025), so 2024 counts 0.9 and 2006 about 0.14. 1.0 = all equal |

**Test and validation games** are fixed lists in `splits/`: 228 test and 182
validation games from 2021–2024, chosen at random for the first version. Every
other game is training data, so adding seasons never changes what the models
are tested on.

## Live tracker

```bash
python src/live.py                                  # pick one of today's games, follow it live
python src/live.py --game 401873123                 # follow a game by its ESPN id
python src/live.py --replay 401873122               # replay a finished game (for testing)
python src/live.py --replay 401873122 --delay 500   # ...with a pause between plays
python src/live.py --replay 401772872 --csv game.csv   # also save every number to a CSV
python src/live.py --simple                         # only the final win probability
python src/live.py --help                           # all options (--spread, --no-lstm, --no-late)
```

The ESPN game id is the number in an ESPN game URL (`.../game/_/gameId/401873122`).
Live mode checks ESPN every 10 seconds; press Ctrl+C to stop. Network errors are
reported and retried; halftime and the end of the game are announced.

### What each line shows

```
Q4 3:01 | CAR 13 - GB 6 | GB ball, 2nd & Goal at CAR 3 | XGB 64.0% | +LSTM 56.6% | +late 56.3% (97%) | GB win prob: 56.3%
```

Every number is the win probability of the team with the ball, after each step:

| Step | What it is |
|---|---|
| `XGB` | XGBoost alone (`models/wp_model.json`) |
| `+LSTM` | XGBoost + the LSTM's correction from the last 10 plays (`models/wp_lstm.onnx`, run with onnxruntime: no PyTorch needed) |
| `+late` | XGBoost + the late-game model's correction (`models/wp_late.json`). `-` = not late yet. `(97%)` = how much it counts during the 3:30-3:00 hand-off |
| `win prob` | the final number: `+LSTM` until 3:30 left in the 4th quarter, `+late` from 3:00 on and in overtime, a blend in between |

**Why does `+late` start from XGBoost, not from `+LSTM`?** That's how it was
trained: `train_late.py` gave the late-game model XGBoost's raw score (as its
starting point and as an input), never the LSTM's. Adding it on top of the
LSTM would give it numbers it never saw in training and partly count the same
correction twice. So in the late game its correction *replaces* the LSTM's,
and the blend hands over smoothly from one to the other.

**Fallbacks:** if a step can't run (a model file is missing, onnxruntime isn't
installed, or a play is missing late-game data), that play uses the step
before it, and the tracker prints a short warning once.

**CSV (`--csv`)**, one row per play, for building on (e.g. a website):
situation (`period`, `clock_seconds`, teams, scores, `posteam`, `situation`),
all main and late-game inputs, and every step: `xgb_raw`, `xgb_wp`,
`lstm_correction`, `lstm_wp`, `late_correction`, `late_wp`, `late_weight`,
`final_wp`, `home_final_wp`. The corrections are in log-odds; empty = that step
didn't run. In live mode the file is rewritten after each update.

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

**LSTM sequences:** ESPN's plays are turned into a table with nflverse's
columns, and the same `build_sequences()` as training builds the last 10 plays.
To look like nflverse: kickoffs belong to the receiving team, each touchdown
gets its own extra-point (or two-point) row, Q1 and Q3 end with an "END
QUARTER" row, lost fumbles are read from "RECOVERED by TEAM", and first downs
include automatic ones from penalties.

**Late-game inputs** come from the same functions as training
(`src/late_features.py`). See [the late-game model](#late-game-model) for the list.

**Lost challenges cost a timeout:** "Carolina challenged ... Upheld ... (Timeout
#1.)" is charged to the challenging team.

**Missing betting line:** ESPN drops the line for old games. Pass it yourself
with `--spread X` (+X = home team favored by X), or the tracker uses 0 and warns you.

### Check the live tracker

```bash
python tests/check_live_features.py                        # 4 default games
python tests/check_live_features.py --game 2024_01_TEN_CHI  # any games (nflverse ids)
```

Replays games from ESPN with the live code and compares, for the same moments,
with the offline pipeline on nflverse's data (same model files): the main
features, the late-game inputs, and every step (XGB, +LSTM, +late, final). A
step passes if at least 95% of plays are within 1 percentage point. Default
games: 2024_10_DET_HOU, 2025_09_CAR_GB (tied in the last 3 minutes), 2025_03_GB_CLE
(field goal at 0:02) and 2025_05_SF_LA (overtime). Last run:

| Game | Plays paired | XGB | +LSTM | +late | final |
|---|---|---|---|---|---|
| 2024_10_DET_HOU | 138 / 149 | 100% | 99.3% | 100% | 99.3% |
| 2025_09_CAR_GB | 128 / 134 | 100% | 100% | 100% | 100% |
| 2025_03_GB_CLE | 148 / 152 | 100% | 100% | 100% | 100% |
| 2025_05_SF_LA | 160 / 169 | 99.4% | 99.4% | 100% | 99.4% |

(share of paired plays within 1 point). A few plays can't be paired because
ESPN skips a play or records its clock a few seconds off; the leftover LSTM
differences come from ESPN's clock and the yardage on a few fumbles.

## Website

```bash
source .venv/bin/activate
streamlit run app/app.py
```

Then open **http://localhost:8501** in your browser (Streamlit usually opens it
for you). Stop it with Ctrl+C in the terminal.

The site only **reads files**; it never runs the models: Its look (dark theme, Inter font, one
blue accent) is in `.streamlit/config.toml` and `app/style.css`.

| Page | What it shows | Reads |
|---|---|---|
| Game replay | pick a game; the home team's win probability over game time, each model step, a slider to scrub through plays, and the 5 biggest swings | `data/games/` |
| Live game | follows a game the tracker is recording, re-reading the CSV every 10 seconds | the tracker's `--csv` file |
| Model results | the results tables and charts | `reports/` |
| How it works | the three models in plain language | - |

**Add games:** `python src/make_game_csvs.py 2025_14_KC_DEN` replays finished
games with the live tracker and saves `data/games/<game_id>.csv` plus a row in
`data/games/index.csv`. Without arguments it (re)makes the default 10 games:
5 comebacks, 2 playoff games and 3 close finishes from 2025.

**Watch a live game:** in one terminal start the tracker with a CSV, in another
run the site and open the Live game page:

```bash
python src/live.py --game <ESPN game id> --csv data/live.csv
```

## XGBoost + LSTM

An experiment: can the last 10 plays improve on XGBoost, which only sees the
current play? Instead of replacing XGBoost, an LSTM (a neural network that reads
plays in order and remembers what came before) learns a small **correction** to
XGBoost's answer, the same idea as boosting:

```
current play ──> XGBoost (frozen) ──> raw score (log-odds) ─┐
                                                            ├─ add ─> sigmoid ─> win probability
last 10 plays ─> LSTM (2 layers, 64 units) ─> correction ───┘
```

- **XGBoost stays frozen.** Only the LSTM learns, so it only has to learn what
  XGBoost gets wrong.
- **It starts as XGBoost.** The LSTM's last layer starts at zero, so before
  training the combined model gives exactly XGBoost's answer.
- **Each of the 10 plays** has the 11 game-state features plus what happened:
  yards gained, play type, turnover, first down, and whether the ball changed
  hands, all from the current possession team's view. The current play's result
  is hidden (it hasn't happened yet), and plays from before the game are zeros.
- **Honest XGBoost scores ("out-of-fold"):** the LSTM learns XGBoost's
  mistakes, but XGBoost looks better than it really is on plays it trained on
  (training log loss 0.4484 vs 0.4539 on unseen games). So for training games,
  `score_baselines.py` splits them into 5 folds by game, trains XGBoost on 4
  folds and scores the 5th; every training play gets a score from a model that
  never saw its game. Validation, test and live use the XGBoost trained on all
  training games (`models/wp_model.json`).
- **Same games as XGBoost:** identical test games, and the same validation
  games for early stopping. Scaling is fit on training games only, and recent
  seasons count more (same weights as XGBoost).

### Results: more data made it work

With only 2021–2024 (726 training games) the LSTM made XGBoost slightly worse
(0.4588 vs 0.4577). With 2006–2025 (5,007 games) it beats XGBoost:
**0.4524 vs 0.4542** test log loss. It changes XGBoost's answer by about 2
percentage points on average; its biggest corrections are late-game situations
(like a team lining up a game-winning field goal with seconds left), which is
where XGBoost on its own is weakest.

![Calibration](reports/calibration_lstm.png)
![DEN at BAL](reports/game_2022_13_DEN_BAL_lstm.png)

### Look at one test game

```bash
python src/test_game.py                     # search test games by team/season, then pick one
python src/test_game.py KC 2023             # KC's 2023 test games
python src/test_game.py 2022_13_DEN_BAL     # one game directly
python src/test_game.py DEN BAL --every 5   # only every 5th play
```

Prints every play with the home team's win probability from XGBoost, XGBoost +
LSTM and nflverse (`<` marks plays where the LSTM moved XGBoost by 10+ points),
a log-loss scorecard for that game, and opens a chart (saved in
`reports/games/`). Only test games are allowed: the models trained on the rest.

### Would even more data help?

The learning curve trains the LSTM on 25%, 50%, 75% and 100% of the training
games (3 runs each) and measures test log loss:

![Learning curve](reports/learning_curve_lstm.png)

It needs about 3,700 games to beat XGBoost, then **flattens out** between 75%
and 100% (0.4523 → 0.4522). So adding seasons before 2006 probably wouldn't help
much; better inputs (e.g. drive-level features) are a more promising next step.

### Retrain

Run after the main model (`src/train.py`). Everything takes a few minutes on
a MacBook (the LSTM itself trains in about 10 seconds on the Mac's GPU).

```bash
python src/sequences.py          # build the 10-play sequences      -> data/sequences.npz
python src/score_baselines.py    # XGBoost scores, incl. out-of-fold -> data/baseline_scores.parquet
python src/train_lstm.py         # train the LSTM, print the report  -> models/wp_lstm.pt, reports/
python src/learning_curve.py     # optional: learning curve (~1 min) -> reports/
python src/plot_game_lstm.py     # chart one game (--game ID)        -> reports/
python src/export_lstm_onnx.py   # export the LSTM                   -> models/wp_lstm.onnx
python tests/test_lstm_onnx.py   # check ONNX matches PyTorch
```

`python src/train_lstm.py --evaluate-only` prints the report again without
retraining, with every model's results next to the first version's
(`reports/results_2021_2024.json`).

**Why is XGBoost scored in a separate step?** On macOS, XGBoost and PyTorch each
bring their own copy of OpenMP (a library for using many CPU cores), and loading
both in one Python program crashes or freezes. So `score_baselines.py` runs
XGBoost and saves its scores, and the PyTorch scripts only read them.
(`onnxruntime` and XGBoost *can* share a program.)

### Using the exported LSTM elsewhere

`models/wp_lstm.onnx` contains only the LSTM. To get a win probability:

1. Build the 10-play sequence (as in `src/sequences.py`) and scale it with
   `models/lstm_scaler.json`: `(x - mean) / std` for the continuous features,
   padding steps all 0, and the current play's result features 0.
2. `correction` = run the ONNX model on input `sequences` with shape `[batch, 10, 27]`.
3. `raw` = XGBoost's raw score (log-odds) from `models/wp_model.json`.
4. Win probability = `1 / (1 + exp(-(raw + correction)))`.

The live tracker uses it (see [Live tracker](#live-tracker)).

## Late-game model

A specialist for the **last 3:00 of the 4th quarter and overtime**, where XGBoost
is weakest (it doesn't know a kneel-down ends the game, or how much a tie with
40 seconds left in field goal range is worth). The main model stays as it is;
this one takes over late.

**Data:** every play with 3:00 or less left in Q4, plus overtime, 2006–2024
(59,991 plays), weighted by season like the main model. **All of 2025** (284
games, 3,321 plays) is held out as a test season the late-game model never sees.
The main model *did* train on 2025, so on 2025 it's scored with its
out-of-fold scores (from an XGBoost that never saw that game), for a fair comparison.

**Extra inputs** (on top of the main model's 11):

| Input | Meaning |
|---|---|
| `score_possessions` | score difference in possessions (1-8 points = 1 score) |
| `kneel_can_end` | the leader has the ball and can kneel out the clock |
| `fg_range` | within 35 yards of the end zone |
| `trailer_timeouts`, `trailer_stops` | the trailing team's timeouts (+1 if the two-minute warning is still to come) |
| `seconds_per_stop` | seconds left / (stops + 1): can the trailing team stop the clock enough? |
| `two_min_warning_ahead` | the two-minute warning hasn't happened yet |
| `clock_running` | the clock was running after the last play |
| `plays_left` | rough snaps left: 1 per 30 seconds + 1 per timeout/two-minute warning |
| momentum (11 inputs) | points by each team over the last 2 drives, how the previous drive ended (TD, FG, punt, turnover, downs, missed FG), turnovers forced in the last 2 drives |

**How it's built:** like the LSTM, *on top of* the main model. It starts from
XGBoost's raw score and a small XGBoost learns a correction:
`late win prob = sigmoid(XGBoost raw score + correction)`. It also sees the raw
score as an input. `train_late.py` trains 4 versions, 5 times each, and keeps
the best on validation games (never on 2025):

| Version (2025 late-game plays) | Log loss |
|---|---|
| main model alone | 0.3185 |
| correction on top of the main model | 0.2769 |
| **correction, no momentum (kept)** | **0.2736** |
| separate model from scratch | 0.2753 |
| separate, no momentum | 0.2723 |

The correction version won on validation games (0.2638 vs 0.2657), so it's the
one kept. On 2025 the separate version without momentum came out slightly
better (0.2723); the gap is small either way.

**Did momentum help? No.** The trees did use it (about 5% of the gain), but
shuffling the momentum inputs made 2025 log loss slightly *better*, and the
versions without momentum did better on 2025 (0.2736 vs 0.2769) and the same on
validation. Late in a game, the score, clock, field position and timeouts
already say what matters; recent drives add noise. The kept model has no momentum inputs.

![Feature importance](reports/late_feature_importance.png)

### Results on 2025

| Model (3,321 plays, last 3:00 + OT) | Log loss | Accuracy |
|---|---|---|
| Main model alone | 0.3185 | 84.4% |
| **Main + late-game model** | **0.2743** | 86.0% |
| nflverse `wp` | 0.2777 | 86.3% |
| nflverse `vegas_wp` | 0.2659 | 86.4% |

![Late-game calibration](reports/late_calibration.png)

The games it changed most are all ties late in the game, where the team with
the ball near field goal range is a big favorite and the main model doesn't
see it (e.g. CAR at GB, tied with 0:40 left at the GB 31: 23.5% -> 66.1%; CAR won).

![Biggest changes](reports/late_games.png)

### Hand-off (3:30 to 3:00)

The late-game model slides in from 0% at 3:30 to 100% at 3:00 left
(`late_model.blend_weight`), so the number doesn't jump at 3:00. On 2025 the
average jump caused by switching models drops from 4.7 to 3.5 points. In about
1 game in 5 no snap falls between 3:30 and 3:00 (the clock ran through), so the
switch still happens between two plays. In the hand-off zone the late-game
model is a little *worse* (0.3379 vs 0.3347): it was trained only on 3:00 and under.

### Inputs a live tracker must send

`models/wp_late.json` (XGBoost) with `models/wp_late_info.json` (approach +
input order). For each play, in this order:

1. The main model's 11 features: `score_differential`, `game_seconds_remaining`,
   `half_seconds_remaining`, `down`, `ydstogo`, `yardline_100`,
   `posteam_timeouts_remaining`, `defteam_timeouts_remaining`, `home`,
   `receive_2h_ko`, `spread_line`
2. `score_possessions`, `kneel_can_end`, `fg_range`, `trailer_timeouts`,
   `trailer_stops`, `seconds_per_stop`, `two_min_warning_ahead`, `clock_running`,
   `plays_left`
3. `main_raw`: XGBoost's raw score (log-odds) for the same play

Then `late raw = main_raw + (sum of the trees in wp_late.json)` (pass `main_raw`
as XGBoost's *base margin*; the file's own base score is not used), and
`late win prob = 1 / (1 + exp(-late raw))`. Most inputs are simple formulas of
the main features (see `situation_features()` in `src/late_features.py`). The
ones that need the play-by-play are `clock_running` (from the last play's text:
incomplete, out of bounds, timeout, penalty, score, change of possession,
two-minute warning, new quarter) and the timeout counts (including lost
challenges). The Python tracker builds all of them from ESPN (`late_inputs()` in
`src/live_features.py`); `tests/check_live_features.py` checks they match nflverse's.

### Retrain

```bash
python src/late_features.py   # late-game plays + features   -> data/late_plays.parquet
python src/train_late.py      # 4 versions, keep the best     -> models/wp_late.json, reports/
python src/report_late.py     # 2025 results + charts         -> reports/
```

## How it works

1. **Load data**: every play from 2006–2025 with `nflreadpy`.
2. **Build features**: for each play, the game situation from the view of the
   team with the ball: score difference, time left, down, distance, field
   position, timeouts, home field, who gets the 2nd-half kickoff, and the Vegas spread.
3. **Label**: `1` if the team with the ball went on to win, `0` if it lost (ties removed).
4. **Train**: games are split into train, validation and test sets as whole
   games, so the model never sees plays from a test game during training.
   Recent seasons count more.
5. **Evaluate**: compare against nflverse's own win probability models.

## Known limits

- XGBoost alone doesn't know when a game is basically over and doesn't treat
  overtime specially. The late-game model fixes much of this from 3:00 left,
  but before 3:30 the tracker relies on XGBoost + LSTM.
- The late-game model was trained on top of XGBoost alone. Retraining it on top
  of XGBoost + LSTM would need out-of-fold LSTM scores for the training games
  (training the LSTM 5 times).
- ESPN sometimes drops the betting line (the tracker then uses 0 unless you pass
  `--spread`), and its clock can be a few seconds off from the official one.
