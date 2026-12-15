"""Pick a game from the TEST set and see how each model did, play by play.

Test games were never used for training, so this is how the models do on games
they've never seen.

Run (after src/train_lstm.py):
    python src/test_game.py                      search by team or season, then pick
    python src/test_game.py 2022_13_DEN_BAL      go straight to one game
    python src/test_game.py KC 2023              list KC's 2023 test games
    python src/test_game.py DEN_BAL --every 5    show every 5th play

Shows every play with each model's HOME team win probability, then a scorecard
(log loss for this game) and a chart in reports/games/.
"""

import argparse
import re
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from config import PBP_CACHE_DIR, REPORTS_DIR, SPLITS_DIR
from plot_game_lstm import game_probabilities, plot

GAMES_DIR = REPORTS_DIR / "games"   # charts made here aren't saved in git


def test_game_ids():
    return sorted((SPLITS_DIR / "test_games.txt").read_text().split())


def final_scores(game_ids):
    """{game_id: (away score, home score)} from the cached play-by-play."""
    scores = {}
    for season in sorted({g[:4] for g in game_ids}):
        pbp = pd.read_parquet(PBP_CACHE_DIR / f"pbp_{season}.parquet",
                              columns=["game_id", "total_home_score", "total_away_score"])
        last = pbp[pbp["game_id"].isin(game_ids)].groupby("game_id").last()
        for gid, row in last.iterrows():
            scores[gid] = (int(row["total_away_score"]), int(row["total_home_score"]))
    return scores


def describe(gid, scores):
    """'2022 wk 13  DEN 9 at BAL 10'"""
    season, week, away, home = gid.split("_")
    a, h = scores[gid]
    return f"{season} wk {int(week):2}  {away:>3} {a:2} at {home:<3} {h:2}"


def choose_game(search):
    """Find test games matching the search words and let the user pick one."""
    games = test_game_ids()
    while True:
        if not search:
            try:
                search = input("Search test games by team and/or season "
                               "(e.g. KC, 2023, DEN BAL; q to quit): ").strip()
            except EOFError:
                return None
            if search.lower() == "q":
                return None
        words = search.upper().replace("_", " ").split()
        matches = [g for g in games if all(w in g.split("_") for w in words)]
        search = ""
        if not matches:
            print("No test games match that. Try a team abbreviation (KC) or a season (2022).")
            continue
        if len(matches) == 1:
            return matches[0]

        scores = final_scores(matches)
        shown = matches[:40]
        print(f"\n{len(matches)} test games match:")
        for i, gid in enumerate(shown, start=1):
            print(f"  {i:2}) {describe(gid, scores)}   ({gid})")
        if len(matches) > len(shown):
            print(f"  ...and {len(matches) - len(shown)} more: add a season or team to narrow it down")
        try:
            answer = input(f"Pick a game (1-{len(shown)}), or type a new search: ").strip()
        except EOFError:
            return None
        if answer.isdigit() and 1 <= int(answer) <= len(shown):
            return shown[int(answer) - 1]
        search = answer


def play_details(game):
    """Pre-snap score and field position ("DEN 28") for each play, from the cached data."""
    season = game["game_id"].iloc[0][:4]
    pbp = pd.read_parquet(PBP_CACHE_DIR / f"pbp_{season}.parquet",
                          columns=["game_id", "play_id", "posteam_score", "defteam_score", "yrdln"])
    return game.merge(pbp, on=["game_id", "play_id"], how="left")


def ordinal(down):
    return {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}.get(int(down), "?")


def main():
    parser = argparse.ArgumentParser(description="See how the models did on one test game.")
    parser.add_argument("search", nargs="*", help="game id, or team / season to search for")
    parser.add_argument("--every", type=int, default=1, help="show every Nth play (default: all)")
    parser.add_argument("--no-open", action="store_true", help="don't open the chart")
    args = parser.parse_args()

    search = " ".join(args.search)
    # A full game id like 2022_13_DEN_BAL: use it directly (if it's a test game)
    if re.fullmatch(r"\d{4}_\d{2}_[A-Z]+_[A-Z]+", search.upper()):
        if search.upper() not in test_game_ids():
            sys.exit(f"{search} isn't a test game, so the models trained on it. "
                     "Run without arguments to search the test games.")
        game_id = search.upper()
    else:
        game_id = choose_game(search)
    if not game_id:
        return

    game = play_details(game_probabilities(game_id))
    home, away = game["home_team"].iloc[0], game["away_team"].iloc[0]
    # nflverse's own model (with the Vegas line), turned to the home team's view
    home_has_ball = game["posteam"] == home
    game["nflverse"] = np.where(home_has_ball, game["vegas_wp"], 1 - game["vegas_wp"])
    away_final, home_final = final_scores([game_id])[game_id]
    home_won = home_final > away_final

    print(f"\n{describe(game_id, {game_id: (away_final, home_final)})}   "
          f"-> {home if home_won else away} won")
    print("Win probability for the HOME team before each snap "
          f"({home}). Models never trained on this game.\n")
    print(f"{'':>3} {'Time':<8} {'Score':<14} {'Ball':<5} {'Situation':<17} "
          f"{'XGBoost':>8} {'+LSTM':>7} {'nflverse':>8}  Play")
    for i, row in game.iterrows():
        if i % args.every and i != len(game) - 1:
            continue
        clock = int(row["game_seconds_remaining"])
        quarter = "OT" if row["qtr"] == 5 else f"Q{int(row['qtr'])}"
        q_clock = clock % 900 if row["qtr"] <= 4 else clock
        if row["qtr"] <= 4 and q_clock == 0 and clock > 0:
            q_clock = 900
        home_score = row["posteam_score"] if row["posteam"] == home else row["defteam_score"]
        away_score = row["defteam_score"] if row["posteam"] == home else row["posteam_score"]
        situation = f"{ordinal(row['down'])} & {int(row['ydstogo'])} {row['yrdln'] or ''}"
        lstm_moved = row["XGBoost + LSTM"] - row["XGBoost alone"]
        flag = " <" if abs(lstm_moved) >= 0.10 else "  "   # LSTM moved it by 10+ points
        print(f"{i:3} {quarter} {q_clock // 60:2}:{q_clock % 60:02d} "
              f"{away:>3} {int(away_score):2}-{int(home_score):<2} {home:<3}  {row['posteam']:<5} {situation:<17} "
              f"{row['XGBoost alone']:8.1%} {row['XGBoost + LSTM']:7.1%}{flag}"
              f"{row['nflverse']:7.1%}  {str(row['desc'])[:60]}")
    print("  (< = the LSTM moved XGBoost's answer by 10 points or more)")

    # --- Scorecard for this game
    y = np.full(len(game), float(home_won))
    print(f"\nScorecard for this game (log loss over its {len(game)} plays, lower is better):")
    for name in ["XGBoost alone", "XGBoost + LSTM", "nflverse"]:
        p = game[name].to_numpy()
        ok = ~np.isnan(p)
        print(f"  {name:<16} {log_loss(y[ok], p[ok], labels=[0, 1]):.4f}")
    gap = (game["XGBoost + LSTM"] - game["XGBoost alone"]).abs()
    print(f"  The LSTM changed XGBoost's answer by {gap.mean():.1%} on average "
          f"(most: {gap.max():.1%}, play {gap.idxmax()}).")
    print("  One game is a small sample: a model can lose a game and still be better "
          "overall (see reports/results.json for all test games).")

    GAMES_DIR.mkdir(parents=True, exist_ok=True)
    path = GAMES_DIR / f"{game_id}.png"
    plot(game, path)
    print(f"\nChart: {path}")
    if not args.no_open and sys.platform == "darwin":
        subprocess.run(["open", str(path)], check=False)


if __name__ == "__main__":
    main()
