"""Save the live tracker's CSV for a list of finished games, for the website.

Runs the same code as `python src/live.py --replay <id> --csv ...` on each game
and writes:
  data/games/<game_id>.csv   one row per play (same columns as live.py --csv)
  data/games/index.csv       one row per game: id, date, teams, final score, why it's interesting

The betting line comes from nflverse (ESPN drops it for finished games).

Run:  python src/make_game_csvs.py                      the default list below
      python src/make_game_csvs.py 2025_09_CAR_GB ...   (adds/updates these games)
"""

import sys

import nflreadpy as nfl
import pandas as pd

import espn
from config import DATA_DIR
from live import csv_row, load_model
from live_features import build_snapshots
from live_models import LivePredictor, Warnings

GAMES_DIR = DATA_DIR / "games"
INDEX_FILE = GAMES_DIR / "index.csv"

# 10 interesting 2025 games (picked from nflverse's win probabilities)
GAMES = {
    "2025_05_TEN_ARI": "Comeback: TEN won after being down to about 1%",
    "2025_01_BAL_BUF": "Comeback: BUF won after being down to about 2%",
    "2025_07_NYG_DEN": "Comeback: DEN won after being down to about 2%",
    "2025_12_PHI_DAL": "Comeback: DAL won after being down to about 3%",
    "2025_16_LA_SEA": "Comeback in overtime: SEA won after being down to about 2%",
    "2025_19_GB_CHI": "Playoff comeback: CHI won after being down to about 3%",
    "2025_20_BUF_DEN": "Playoff game decided in overtime",
    "2025_09_CAR_GB": "Close finish: tied late, CAR won with a field goal at 0:01",
    "2025_03_GB_CLE": "Close finish: CLE won with a 55-yard field goal at 0:02",
    "2025_05_SF_LA": "Overtime: SF won in overtime",
}


def make_game(game_id, schedule, predictor):
    row = schedule[schedule["game_id"] == game_id]
    if row.empty:
        raise ValueError(f"unknown game {game_id}")
    row = row.iloc[0]
    spread = float(row["spread_line"])   # + = home favored (nflverse)
    game = espn.fetch_game(str(int(row["espn"])))
    if game.state != "post":
        raise ValueError(f"{game_id} isn't finished")
    snapshots = build_snapshots(game, spread, game_is_live=False)
    preds = predictor.predict(game, snapshots, spread)
    rows = pd.DataFrame([csv_row(game, s, p) for s, p in zip(snapshots, preds)])
    rows.insert(0, "nflverse_game_id", game_id)
    rows.to_csv(GAMES_DIR / f"{game_id}.csv", index=False)
    return {
        "game_id": game_id, "espn_id": game.id, "date": row["gameday"],
        "season": int(row["season"]), "week": int(row["week"]), "game_type": row["game_type"],
        "away_team": game.away.abbr, "home_team": game.home.abbr,
        "away_score": game.away_score, "home_score": game.home_score,
        "spread_line": spread, "plays": len(rows), "note": GAMES.get(game_id, ""),
    }


def main():
    wanted = sys.argv[1:] or list(GAMES)
    GAMES_DIR.mkdir(parents=True, exist_ok=True)
    schedule = nfl.load_schedules(sorted({int(g[:4]) for g in wanted})).to_pandas()
    predictor = LivePredictor(load_model(), warnings=Warnings())

    index = pd.read_csv(INDEX_FILE) if INDEX_FILE.exists() and sys.argv[1:] else pd.DataFrame()
    for game_id in wanted:
        try:
            info = make_game(game_id, schedule, predictor)
        except Exception as error:   # one bad game shouldn't stop the rest
            print(f"  {game_id}: skipped ({error})")
            continue
        if len(index):
            index = index[index["game_id"] != game_id]
        index = pd.concat([index, pd.DataFrame([info])], ignore_index=True)
        print(f"  {game_id}: {info['away_team']} {info['away_score']} at "
              f"{info['home_team']} {info['home_score']}, {info['plays']} plays", flush=True)
    index.sort_values(["date", "game_id"]).to_csv(INDEX_FILE, index=False)
    print(f"Saved {len(index)} games to {GAMES_DIR}")


if __name__ == "__main__":
    main()
