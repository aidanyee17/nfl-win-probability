"""Build the LSTM's "last 10 plays" sequences live, from ESPN, exactly like training.

Instead of writing a second version of the sequence code, we turn ESPN's plays
into a small table with the SAME columns as nflverse's play-by-play, and run the
SAME build_sequences() from sequences.py on it. So the order (by play order),
the possession-team view, the padding at the start of a game and the zeroed
current-play result are identical by construction.

Making ESPN look like nflverse (each row = one play, described BEFORE the snap):
  - kickoffs: nflverse gives the ball to the RECEIVING team, with down 0,
    distance 0 and yardline_100 = how far the receiver is from scoring at the kick spot
  - extra points: ESPN puts the extra point inside the touchdown entry, nflverse
    has its own row for it (down 0, 15 yards out; two-point tries at the 2,
    as a pass or run play). We add that row.
  - play types: pass (incl. sacks), run (incl. scrambles), punt, field_goal,
    kickoff, extra_point, no_play (penalty, "No Play"), qb_kneel, qb_spike
  - yards gained: only on pass/run/kneel/spike plays (nflverse uses 0 for
    kicks, interceptions and "no play" penalties)
  - first down: the team keeps the ball and the next play is 1st down having
    gained at least the distance (touchdowns count as first downs, like nflverse)
"""

import re

import numpy as np
import pandas as pd

from espn import GameData
from live_features import (NFL_TO_ESPN, NON_PLAYS, count_timeouts, is_kickoff, make_features,
                           opening_kicker_of)
from sequences import SEQ_FEATURES, SEQ_LEN, build_sequences

GAME = "live"   # game_id used inside the table (there's only one game)


def is_kick_play(play):
    """A kickoff, also when ESPN files it as 'Penalty' (a flag on the kickoff)."""
    return is_kickoff(play) or (" kicks " in play.text and play.start_down <= 0)


def play_type_of(play, kickoff):
    """ESPN play -> nflverse play_type."""
    t, text = play.type.lower(), play.text.lower()
    if kickoff:
        return "kickoff"
    if "no play" in text:
        return "no_play"
    if "punt" in t or " punts " in text:
        return "punt"
    if "field goal" in t or "field goal" in text:
        return "field_goal"
    if "kneels" in text:
        return "qb_kneel"
    if "spiked" in text:
        return "qb_spike"
    if "scrambles" in text:
        return "run"
    if "pass" in t or "sack" in t or "interception" in t or " pass " in text or "sacked" in text:
        return "pass"
    return "run" if 1 <= play.start_down <= 4 else "other"


def is_interception(play):
    return "interception" in play.type.lower() or "INTERCEPTED" in play.text.upper()


def is_fumble_lost(play, game: GameData, posteam):
    """A fumble the other team recovered: 'FUMBLES ..., RECOVERED by CAR-N.Scott'."""
    t = play.type.lower()
    if "fumble recovery (opponent)" in t or "fumble return" in t:
        return True
    upper = play.text.upper()
    if "FUMBLES" not in upper or "RECOVERED BY " not in upper:
        return False
    code = upper.rsplit("RECOVERED BY ", 1)[1].split("-", 1)[0].strip()
    code = NFL_TO_ESPN.get(code, code)
    team = game.home if posteam == game.home.id else game.away
    return code != team.abbr.upper()


def text_yards(text):
    """'... up the middle to SF 2 for 1 yard (...)' -> 1 ('for no gain' -> 0)."""
    match = re.search(r"for (-?\d+) yards?", text)
    return int(match.group(1)) if match else 0


def is_touchdown(play):
    """ESPN's type says so ('Rushing Touchdown'), or the text does. Some entries use a
    short summary ('Josh Jacobs 1 Yd Run (Brandon McManus Kick)') without the word."""
    upper = play.text.upper()
    return ("touchdown" in play.type.lower() or "TOUCHDOWN" in upper) and "NULLIFIED" not in upper


def espn_table(game: GameData, spread_line_home):
    """ESPN plays as an nflverse-style table (one row per play, in order)."""
    plays = game.plays
    used_before = count_timeouts(game)
    opening_kicker = opening_kicker_of(game)
    home_opening_kickoff = (np.nan if not opening_kicker else
                            float(opening_kicker == game.away.id))   # 1 = home received first

    def next_real(k):
        j = k + 1
        while j < len(plays) and plays[j].type in NON_PLAYS:
            j += 1
        return j

    rows = []

    def add(play_id, posteam, period, clock, home_score, away_score, down, ydstogo,
            yardline, used, play_type, yards=0, interception=0, fumble_lost=0, espn_index=-1):
        f = make_features(game, posteam, period, clock, home_score, away_score, down, ydstogo,
                          yardline, used, opening_kicker, spread_line_home)
        home = posteam == game.home.id
        rows.append({
            "game_id": GAME, "play_id": play_id, "order_sequence": len(rows),
            "posteam": posteam, "home_team": game.home.id,
            **f,
            "home_timeouts_remaining": f["posteam_timeouts_remaining"] if home else f["defteam_timeouts_remaining"],
            "away_timeouts_remaining": f["defteam_timeouts_remaining"] if home else f["posteam_timeouts_remaining"],
            "spread_line": spread_line_home,
            "home_opening_kickoff": home_opening_kickoff,
            "game_half": "Half1" if period <= 2 else ("Half2" if period <= 4 else "Overtime"),
            "yards_gained": yards, "play_type": play_type,
            "interception": interception, "fumble_lost": fumble_lost, "first_down": 0,
            "espn_index": espn_index,
        })

    for k, play in enumerate(plays):
        if play.type == "End Period" and play.period in (1, 3):
            # nflverse has an "END QUARTER" row (down 0, the team with the ball) after Q1 and Q3
            j = next_real(k)
            team = plays[j].start_team_id if j < len(plays) and not is_kick_play(plays[j]) else ""
            team = team or (rows[-1]["posteam"] if rows else "")
            if team:
                add(f"endq-{play.id}", team, play.period, 0, play.home_score, play.away_score,
                    0, 0, 0, used_before[k], "other", espn_index=k)
            continue
        if play.type in NON_PLAYS or play.type in ("End of Half", "End of Game") or not play.start_team_id:
            continue
        home_before = plays[k - 1].home_score if k else 0
        away_before = plays[k - 1].away_score if k else 0
        kickoff = is_kick_play(play)
        if kickoff:
            posteam = game.away.id if play.start_team_id == game.home.id else game.home.id
            down, ydstogo, yardline = 0, 0, 100 - play.start_yards_to_endzone
        else:
            posteam = play.start_team_id
            down = play.start_down if 1 <= play.start_down <= 4 else 0
            ydstogo = play.start_distance if down else 0
            yardline = play.start_yards_to_endzone
        ptype = play_type_of(play, kickoff)
        interception, fumble_lost = int(is_interception(play)), int(is_fumble_lost(play, game, posteam))
        yards = play.stat_yardage if ptype in ("pass", "run", "qb_kneel", "qb_spike") and not interception else 0
        if fumble_lost and ptype in ("pass", "run"):
            yards = text_yards(play.text)   # ESPN reports 0; nflverse keeps the yards before the fumble
        add(play.id, posteam, play.period, play.clock_seconds, home_before, away_before,
            down, ydstogo, yardline, used_before[k], ptype, yards, interception, fumble_lost, k)

        # nflverse has a separate row for the extra point / two-point try
        upper = play.text.upper()
        if is_touchdown(play):
            j = next_real(k)
            if j >= len(plays):
                continue   # walk-off touchdown: no try
            home_scored = play.home_score - home_before >= 6
            scorer = game.home.id if home_scored else game.away.id
            two_point = "TWO-POINT" in upper or "TWO POINT" in upper
            try_text = upper.split("TWO-POINT", 1)[-1] if two_point else ""
            add(f"try-{play.id}", scorer, plays[j].period, plays[j].clock_seconds,
                home_before + 6 * home_scored, away_before + 6 * (not home_scored),
                0, 0, 2 if two_point else 15, used_before[j],
                ("pass" if " PASS" in try_text else "run") if two_point else "extra_point")

    table = pd.DataFrame(rows)
    if table.empty:
        return table

    # First downs: same team keeps the ball and the next play is 1st down,
    # having gained at least the distance. Touchdowns count too (like nflverse).
    real = table[table["espn_index"] >= 0]
    for a, b in zip(real.index[:-1], real.index[1:]):
        r, nxt = table.loc[a], table.loc[b]
        if r["down"] == 0 or r["play_type"] not in ("pass", "run", "no_play"):
            continue
        play = plays[int(r["espn_index"])]
        if is_touchdown(play) and r["play_type"] != "no_play":
            table.loc[a, "first_down"] = int(not (r["interception"] or r["fumble_lost"]))
        elif nxt["posteam"] == r["posteam"] and nxt["down"] == 1:
            gained = r["yardline_100"] - nxt["yardline_100"]
            # a NEW set of downs: 1st & 10, or 1st & goal (distance = yards to the end zone)
            fresh = nxt["ydstogo"] in (10, nxt["yardline_100"]) and gained > 0
            if r["down"] > 1 or gained >= r["ydstogo"] or fresh:
                table.loc[a, "first_down"] = 1   # incl. automatic first downs from penalties
    return table


def snapshot_sequences(game: GameData, snapshots, spread_line_home):
    """Unscaled LSTM input for each snapshot: array (len(snapshots), 10, 27)."""
    X = np.zeros((len(snapshots), SEQ_LEN, len(SEQ_FEATURES)), dtype=np.float32)
    table = espn_table(game, spread_line_home)
    if table.empty or not snapshots:
        return X
    ids = set(table["play_id"])

    # Most snapshots describe the moment right before the next play, which is a
    # row of the table: build all of those in one go.
    direct = [i for i, s in enumerate(snapshots) if s.next_play_id in ids]
    if direct:
        wanted = pd.DataFrame({"game_id": GAME, "play_id": [snapshots[i].next_play_id for i in direct]})
        X[direct] = build_sequences(table, wanted)

    # The rest (kickoff next, the newest play of a live game): add the snapshot's
    # own situation as the current row, after everything that has happened.
    for i, s in enumerate(snapshots):
        if s.next_play_id in ids:
            continue
        done = table[table["espn_index"].between(0, s.play_index)]
        last = done.index.max() if len(done) else -1
        if last >= 0 and last + 1 < len(table) and table.loc[last + 1, "espn_index"] < 0:
            last += 1   # include the extra-point row that follows the play
        current = table.iloc[:1].copy() if len(table) else None
        f = s.features
        home = s.posteam_id == game.home.id
        current = current.assign(
            play_id="current", order_sequence=last + 0.5, posteam=s.posteam_id, **f,
            home_timeouts_remaining=f["posteam_timeouts_remaining"] if home else f["defteam_timeouts_remaining"],
            away_timeouts_remaining=f["defteam_timeouts_remaining"] if home else f["posteam_timeouts_remaining"],
            game_half="Half1" if s.period <= 2 else "Half2",
            yards_gained=0, play_type="other", interception=0, fumble_lost=0, first_down=0, espn_index=-1)
        part = pd.concat([table.loc[:last], current], ignore_index=True) if last >= 0 else current
        X[i] = build_sequences(part, pd.DataFrame({"game_id": [GAME], "play_id": ["current"]}))[0]
    return X
