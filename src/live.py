"""Track an NFL game and print the win probability after every play.

Run (from the repo root):
    python src/live.py                     pick one of today's games, follow it live
    python src/live.py --game 401873123    follow a specific game live
    python src/live.py --replay 401873122  replay a finished game, play by play
    python src/live.py --help              all options

Example output:
    Q2 0:25 | PIT 6 - JAX 17 | PIT ball, 1st & 10 at JAX 31 | PIT win prob: 12.4% | JAX (home): 87.6%
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from xgboost import XGBClassifier

import espn
from features import FEATURES
from live_features import build_snapshots

ROOT = Path(__file__).resolve().parent.parent
MODEL_FILE = ROOT / "models" / "wp_model.json"
POLL_SECONDS = 10


# ---------- Model ----------

def load_model(path=MODEL_FILE):
    if not path.exists():
        sys.exit(f"Can't find {path}. Train the model first: python src/train.py")
    model = XGBClassifier()
    model.load_model(path)
    # The model remembers the feature names it was trained with. Make sure they match.
    trained_on = model.get_booster().feature_names
    if trained_on and list(trained_on) != FEATURES:
        sys.exit(f"{path} was trained on different features. Re-run python src/train.py")
    return model


def predict(model, snapshots):
    """Win probability for the team with the ball, one per snapshot."""
    if not snapshots:
        return []
    rows = pd.DataFrame([s.features for s in snapshots], columns=FEATURES)
    return model.predict_proba(rows)[:, 1]


# ---------- Formatting ----------

def describe_error(error):
    """Turn a long technical error into a short, readable reason."""
    if isinstance(error, requests.ConnectionError):
        return "can't connect to ESPN - is your internet working?"
    if isinstance(error, requests.Timeout):
        return "ESPN took too long to answer"
    if isinstance(error, requests.HTTPError):
        return f"ESPN returned error {error.response.status_code}"
    return f"unexpected data from ESPN: {error}"


def period_text(period):
    if period <= 4:
        return f"Q{period}"
    return "OT" if period == 5 else f"OT{period - 4}"


def format_line(game, s, posteam_wp):
    """'Q3 8:42 | PIT 6 - JAX 17 | JAX ball, 2nd & 6 at PIT 35 | JAX win prob: 68.4% | JAX (home): 68.4%'"""
    home_has_ball = s.posteam_id == game.home.id
    pos = game.home.abbr if home_has_ball else game.away.abbr
    home_wp = posteam_wp if home_has_ball else 1 - posteam_wp
    when = "HALFTIME" if s.halftime else \
        f"{period_text(s.period)} {s.clock_seconds // 60}:{s.clock_seconds % 60:02d}"
    return (f"{when} | {game.away.abbr} {s.away_score} - {game.home.abbr} {s.home_score} | "
            f"{pos} ball, {s.situation} | {pos} win prob: {posteam_wp:.1%} | "
            f"{game.home.abbr} (home): {home_wp:.1%}")


def print_final(game):
    score = f"FINAL | {game.away.abbr} {game.away_score} - {game.home.abbr} {game.home_score} | "
    if game.home_score == game.away_score:
        print(score + "Tie game")
    else:
        winner = game.home if game.home_score > game.away_score else game.away
        print(score + f"{winner.abbr} wins")


# ---------- Spread ----------

def choose_spread(args, game):
    """Our model uses nflverse's convention (+ = home favored). ESPN's is the
    opposite (JAX -6 means JAX, the home team, is favored), so we flip the sign."""
    if args.spread is not None:
        return args.spread
    if game.espn_spread is not None:
        print(f"Vegas line from ESPN: {game.home.abbr} {game.espn_spread:+g}")
        return -game.espn_spread
    print("[!] ESPN has no betting line for this game. Using 0 (an even matchup).\n"
          "    Pass --spread X for better predictions (+X = home favored by X).")
    return 0.0


# ---------- Modes ----------

def print_new_plays(game, snapshots, model, printed, delay=0.0):
    """Print every snapshot we haven't printed yet. Returns them (for --csv)."""
    new = [s for s in snapshots if s.play_id not in printed]
    for s, wp in zip(new, predict(model, new)):
        print(format_line(game, s, wp), flush=True)
        printed.add(s.play_id)
        if delay:
            time.sleep(delay)
    return new


def save_csv(path, game, snapshots, model):
    rows = pd.DataFrame([{
        "play_id": s.play_id, "period": s.period, "clock_seconds": s.clock_seconds,
        "posteam": game.home.abbr if s.posteam_id == game.home.id else game.away.abbr,
        "home_score": s.home_score, "away_score": s.away_score,
        "kickoff_next": int(s.kickoff_next), **s.features,
    } for s in snapshots])
    rows["posteam_wp"] = predict(model, snapshots)
    rows.to_csv(path, index=False)
    print(f"Saved rows to {path}")


def run_replay(args, model):
    print(f"Downloading game {args.replay}...")
    game = espn.fetch_game(args.replay)
    if game.state != "post":
        print("[!] This game isn't finished. Replaying the plays so far.")
    print(f"{game.away.abbr} at {game.home.abbr}, {len(game.plays)} ESPN entries")

    spread = choose_spread(args, game)
    snapshots = build_snapshots(game, spread, game_is_live=False)
    print_new_plays(game, snapshots, model, printed=set(), delay=args.delay / 1000)
    if game.state == "post":
        print_final(game)
    if args.csv:
        save_csv(args.csv, game, snapshots, model)


def run_live(args, model, game_id):
    print(f"Following game {game_id}. Checking every {POLL_SECONDS} seconds. "
          "Press Ctrl+C to stop.")
    printed = set()
    spread = None          # decided once, from the first good download
    last_status = None
    failures = 0

    while True:
        try:
            game = espn.fetch_game(game_id)
            failures = 0
            if spread is None:
                print(f"{game.away.abbr} at {game.home.abbr}")
                spread = choose_spread(args, game)

            # Tell the user when the game's status changes (halftime, delays, etc.)
            if game.status_name != last_status:
                if game.state == "pre":
                    print(f"Not started yet: {game.detail}")
                elif game.status_name != "STATUS_IN_PROGRESS" and game.state != "post":
                    print(f"[{game.detail}]")
                last_status = game.status_name

            if game.state != "pre":
                snapshots = build_snapshots(game, spread, game_is_live=game.state == "in")
                print_new_plays(game, snapshots, model, printed)
            if game.state == "post":
                print_final(game)
                return
        except (requests.RequestException, ValueError, KeyError, TypeError) as error:
            # Network hiccup or a strange response: report it and try again next time
            failures += 1
            streak = f" ({failures} failures in a row)" if failures > 1 else ""
            print(f"[!] Couldn't update ({describe_error(error)}). "
                  f"Retrying in {POLL_SECONDS}s{streak}",
                  flush=True)
        time.sleep(POLL_SECONDS)


def pick_game():
    """Ask which of today's games to follow. Returns None if the user quits."""
    games = espn.fetch_scoreboard()
    if not games:
        print("No NFL games on ESPN's scoreboard right now.")
        return None
    print("NFL games:")
    for i, g in enumerate(games, start=1):
        live = "   <- LIVE" if g.state == "in" else ""
        print(f"  {i:2}) {g.away.abbr:<4} {g.away_score:2} @ {g.home.abbr:<4} "
              f"{g.home_score:2}   {g.detail}{live}")
    while True:
        try:
            answer = input(f"Pick a game (1-{len(games)}, q to quit): ").strip()
        except EOFError:
            return None
        if answer == "q":
            return None
        if answer.isdigit() and 1 <= int(answer) <= len(games):
            game = games[int(answer) - 1]
            if game.state == "post":
                print("That game is over, so here's a replay instead.")
            return game.id
        print("Please type a number from the list.")


def main():
    parser = argparse.ArgumentParser(
        description="Print NFL win probability after every play.")
    parser.add_argument("--game", help="follow this ESPN game id live")
    parser.add_argument("--replay", help="replay this finished ESPN game")
    parser.add_argument("--delay", type=int, default=0,
                        help="in replay, wait this many milliseconds between plays")
    parser.add_argument("--spread", type=float,
                        help="Vegas spread for the HOME team, + = home favored "
                             "(default: ESPN's line, or 0 if ESPN has none)")
    parser.add_argument("--csv", help="in replay, also save every row to this CSV file")
    args = parser.parse_args()

    model = load_model()
    try:
        if args.replay:
            run_replay(args, model)
        else:
            game_id = args.game or pick_game()
            if game_id:
                run_live(args, model, game_id)
    except KeyboardInterrupt:
        print("\nStopped.")
    except requests.HTTPError as error:
        sys.exit(f"Error: {describe_error(error)} (is the game id right?)")
    except requests.RequestException as error:
        sys.exit(f"Error: {describe_error(error)}")


if __name__ == "__main__":
    main()
