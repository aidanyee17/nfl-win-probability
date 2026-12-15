"""Turn ESPN plays into the exact inputs the model was trained on.

Everything is from the view of the team with the ball ("posteam"), just like
features.py. For each play we describe the situation right after it, which is
the situation right before the NEXT real play. That's exactly what each nflverse
training row describes (the moment before the snap).
"""

from dataclasses import dataclass, field

from espn import GameData, Play
from features import FEATURES   # the single source of truth for feature names and order
from late_features import (LATE_FEATURES, MOMENTUM_FEATURES, clock_running, drive_result_category,
                           momentum_features, situation_features)

# ESPN entries that are not real plays. We read them (timeouts) but don't print them.
NON_PLAYS = {"Timeout", "Official Timeout", "Two-minute warning", "End Period",
             "End of Regulation", "End of Game", "Coin Toss"}

# The play text uses the NFL's own team codes, which sometimes differ from ESPN's
# abbreviations ("Timeout #1 by HST" means HOU).
NFL_TO_ESPN = {"ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU",
               "JAC": "JAX", "LA": "LAR", "WAS": "WSH"}


@dataclass
class Snapshot:
    """The game situation right after one play: what we show and predict on."""
    play_id: str
    period: int = 0
    clock_seconds: int = 0
    home_score: int = 0
    away_score: int = 0
    posteam_id: str = ""        # team with the ball now
    situation: str = ""         # "2nd & 6 at BUF 35" or "kickoff next"
    halftime: bool = False
    kickoff_next: bool = False  # after a score we estimate "1st & 10 at own 30"
    features: dict = field(default_factory=dict)  # FEATURES name -> value
    play_index: int = 0         # index (in game.plays) of the play this snapshot comes after
    next_play_id: str = ""      # set when the state comes from the next play's start
    late: dict = field(default_factory=dict)      # late-game inputs (4th quarter and overtime only)


def is_kickoff(play: Play):
    return "Kickoff" in play.type


def is_scrimmage(down, yards_to_endzone, team_id):
    """A normal down: 1st-4th, on the field, with a team that has the ball."""
    return 1 <= down <= 4 and 0 < yards_to_endzone < 100 and bool(team_id)


def half_of(period):
    """Timeouts reset each half (and again in overtime)."""
    return 1 if period <= 2 else (2 if period <= 4 else 3)


def timeouts_per_half(period):
    return 2 if period >= 5 else 3


def game_seconds_remaining(period, clock):
    """Same formula as nflverse. In overtime it equals the overtime clock."""
    return (4 - period) * 900 + clock if period <= 4 else clock


def half_seconds_remaining(period, clock):
    if period >= 5:
        return clock
    return (900 if period % 2 == 1 else 0) + clock   # Q1/Q3 still have a full quarter after


def timeout_team_id(text, game: GameData):
    """'Timeout #2 by GB at 01:34.' -> GB's team id ("" if we can't tell)."""
    if " by " not in text:
        return ""
    abbr = text.split(" by ", 1)[1].split(" ")[0]
    abbr = NFL_TO_ESPN.get(abbr, abbr)
    if abbr == game.home.abbr:
        return game.home.id
    if abbr == game.away.abbr:
        return game.away.id
    # Unknown code: if only one team's abbreviation starts with the same letter, it's them
    home_like = bool(abbr) and game.home.abbr[:1] == abbr[:1]
    away_like = bool(abbr) and game.away.abbr[:1] == abbr[:1]
    if home_like != away_like:
        return game.home.id if home_like else game.away.id
    return ""


def challenger_id(text, game: GameData):
    """'Carolina challenged the pass completion ruling...' -> Carolina's team id.
    Picks the team whose name matches the longest piece of text before 'challenged'."""
    before = text.split("challenged", 1)[0].rsplit(".", 1)[-1]
    best, best_len = "", 0
    for team in (game.home, game.away):
        for name in team.names + (team.abbr,):
            if name and name in before and len(name) > best_len:
                best, best_len = team.id, len(name)
    return best


def count_timeouts(game: GameData):
    """used_before[k] = {team id: {half: timeouts used}} counting entries BEFORE entry k."""
    used = {game.home.id: {1: 0, 2: 0, 3: 0}, game.away.id: {1: 0, 2: 0, 3: 0}}
    used_before = []
    for play in game.plays:
        used_before.append({team: dict(halves) for team, halves in used.items()})
        team = ""
        if play.type == "Timeout":
            team = timeout_team_id(play.text, game)
        elif "challenged" in play.text and "(Timeout #" in play.text:
            team = challenger_id(play.text, game)   # a lost challenge costs a timeout
        if team in used:
            used[team][half_of(play.period)] += 1
    used_before.append(used)   # after the last entry
    return used_before


def make_features(game: GameData, posteam_id, period, clock, home_score, away_score,
                  down, ydstogo, yardline_100, used, opening_kicker, spread_line_home):
    """The 11 main-model features, from the view of the team with the ball.
    used: timeouts used so far ({team id: {half: count}}); scores are before the snap."""
    home = posteam_id == game.home.id
    defteam = game.away.id if home else game.home.id
    pos_score = home_score if home else away_score
    def_score = away_score if home else home_score
    half = half_of(period)
    max_timeouts = timeouts_per_half(period)
    # receive_2h_ko only matters in the 1st half (0 after halftime, like training).
    # If ESPN didn't record the opening kickoff, we can't know, so we use 0.
    receives_2h = bool(opening_kicker) and posteam_id == opening_kicker and period <= 2
    return {
        "score_differential": pos_score - def_score,
        "game_seconds_remaining": game_seconds_remaining(period, clock),
        "half_seconds_remaining": half_seconds_remaining(period, clock),
        "down": down,
        "ydstogo": ydstogo,
        "yardline_100": yardline_100,
        "posteam_timeouts_remaining": max(0, max_timeouts - used.get(posteam_id, {}).get(half, 0)),
        "defteam_timeouts_remaining": max(0, max_timeouts - used.get(defteam, {}).get(half, 0)),
        "home": int(home),
        "receive_2h_ko": int(receives_2h),
        "spread_line": spread_line_home if home else -spread_line_home,
    }


def opening_kicker_of(game: GameData):
    """Who kicked off to start the game? That team receives the 2nd-half kickoff."""
    return next((p.start_team_id for p in game.plays if is_kickoff(p) and p.period == 1), "")


def build_snapshots(game: GameData, spread_line_home: float, game_is_live: bool):
    """One Snapshot per real play.

    spread_line_home: Vegas spread from the HOME team's view, nflverse style
                      (+3 means the home team is favored by 3).
    game_is_live:     True while the game is in progress (affects the clock
                      after the newest play).
    """
    plays = game.plays
    n = len(plays)

    # Who kicked off to start the game? That team receives the 2nd-half kickoff.
    opening_kicker = opening_kicker_of(game)
    used_before = count_timeouts(game)

    snapshots = []
    for i, play in enumerate(plays):
        if play.type in NON_PLAYS:
            continue

        prev_home = plays[i - 1].home_score if i > 0 else 0
        prev_away = plays[i - 1].away_score if i > 0 else 0
        home_scored = play.home_score > prev_home
        away_scored = play.away_score > prev_away

        s = Snapshot(play_id=play.id, home_score=play.home_score, away_score=play.away_score,
                     play_index=i)
        down = ydstogo = yardline_100 = 0
        timeouts_index = i + 1   # count timeouts before this entry

        # The next entry that's a real play (skipping timeouts etc.), if any
        j = i + 1
        while j < n and plays[j].type in NON_PLAYS:
            j += 1
        nxt = plays[j] if j < n else None

        if play.type == "End of Half":
            # Halftime: next up is the 2nd-half kickoff to the team that kicked first
            if not opening_kicker:
                continue
            s.halftime = s.kickoff_next = True
            s.period, s.clock_seconds = 3, 900
            s.posteam_id = opening_kicker
        elif (nxt and nxt.type != "End of Half" and
              is_scrimmage(nxt.start_down, nxt.start_yards_to_endzone, nxt.start_team_id)):
            # Best case: the next play's "start" tells us exactly where things stand
            s.posteam_id = nxt.start_team_id
            down, ydstogo, yardline_100 = nxt.start_down, nxt.start_distance, nxt.start_yards_to_endzone
            s.situation = nxt.start_text
            s.period, s.clock_seconds = nxt.period, nxt.clock_seconds
            timeouts_index = j
            s.next_play_id = nxt.id
        elif nxt and is_kickoff(nxt):
            # A kickoff is next: the team NOT kicking will get the ball
            s.kickoff_next = True
            s.posteam_id = game.away.id if nxt.start_team_id == game.home.id else game.home.id
            s.period, s.clock_seconds = nxt.period, nxt.clock_seconds
            timeouts_index = j
        elif not nxt and game.state == "post":
            continue   # the game's last play (e.g. a walk-off score): "FINAL" says it all
        else:
            # No next play yet (newest play of a live game) or end of a half:
            # use ESPN's "end" of this play and the current clock.
            if i + 1 < n:
                s.period, s.clock_seconds = plays[i + 1].period, plays[i + 1].clock_seconds
            elif game_is_live:
                s.period, s.clock_seconds = game.period, game.clock_seconds
            else:
                s.period, s.clock_seconds = play.period, play.clock_seconds

            if is_scrimmage(play.end_down, play.end_yards_to_endzone, play.end_team_id):
                s.posteam_id = play.end_team_id
                down, ydstogo, yardline_100 = play.end_down, play.end_distance, play.end_yards_to_endzone
                s.situation = play.end_text
            elif home_scored or away_scored:
                # After a score there's a kickoff. The team that was scored on
                # receives, except after a safety.
                points = (play.home_score - prev_home) + (play.away_score - prev_away)
                safety = points == 2 and "SAFETY" in play.text.upper()
                home_receives = home_scored if safety else away_scored
                s.posteam_id = game.home.id if home_receives else game.away.id
                s.kickoff_next = True
            else:
                continue   # nothing we can predict on (rare)

        if s.kickoff_next:
            # Estimate the receiving team will start at about its own 30
            down, ydstogo, yardline_100 = 1, 10, 70
            s.situation = "2nd-half kickoff next" if s.halftime else "kickoff next"
        if not s.situation:
            s.situation = f"{down} & {ydstogo}"

        s.features = make_features(game, s.posteam_id, s.period, s.clock_seconds,
                                   s.home_score, s.away_score, down, ydstogo, yardline_100,
                                   used_before[min(timeouts_index, n)], opening_kicker,
                                   spread_line_home)
        # Safety net: if features.py ever changes, this fails loudly instead of
        # quietly sending the model the wrong inputs.
        assert list(s.features) == FEATURES, "live features don't match features.py"
        if s.period >= 4:
            s.late = late_inputs(game, i, j, s)
        snapshots.append(s)
    return snapshots


def late_inputs(game: GameData, i, j, s: Snapshot):
    """Late-game inputs for the snapshot after play i (j = index of the next real
    play, or len(plays) if none yet). Same functions as training (late_features.py)."""
    plays = game.plays
    play = plays[i]

    # Was the clock running? Look at play i and anything between it and the next snap
    # (timeouts, two-minute warning). TV timeouts only happen when the clock is stopped.
    texts = [p.text or p.type for p in plays[i:j] if p.type != "Official Timeout"]
    running = clock_running(texts, play.period, play.clock_seconds, play.start_team_id,
                            s.period, s.clock_seconds, s.posteam_id)

    # Which drive is the snap in? The next play's, or (if there's none yet) a new
    # drive when the ball changed hands, otherwise the last play's.
    if j < len(plays) and not s.halftime:
        k = plays[j].drive_index
    else:
        last_team = game.drives[play.drive_index].team_id if play.drive_index >= 0 else ""
        k = play.drive_index + (1 if s.kickoff_next or s.posteam_id != last_team else 0)
    drives = [{"team": d.team_id, "result": drive_result_category(d.result),
               "home_start": d.home_start, "away_start": d.away_start} for d in game.drives]
    k = max(0, min(k, len(drives)))
    start = drives[k] if k < len(drives) else {"home_start": s.home_score, "away_start": s.away_score}

    late = {**situation_features(s.features, running),
            **momentum_features(drives[:k], start["home_start"], start["away_start"],
                                s.posteam_id, s.posteam_id == game.home.id)}
    return {name: late[name] for name in LATE_FEATURES + MOMENTUM_FEATURES}
