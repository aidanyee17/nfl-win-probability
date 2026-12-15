"""Download and read data from ESPN's public NFL API.

Field names come from real responses (checked December 2026):
  scoreboard: events[].competitions[0].competitors[] (homeAway, team.abbreviation, score)
  summary:    header.competitions[0]  -> teams, scores, status (period, displayClock)
              pickcenter[0].spread    -> home team's line, NEGATIVE = home favored
              drives.previous[].plays[] and drives.current.plays[] -> play-by-play
                (during a live game the current drive's plays ALSO appear in
                 drives.previous, so we remove duplicates by play id)

ESPN quirks we work around:
  - Scores come as text ("17"), not numbers.
  - A play's "yardsToEndzone" is often wrong (incomplete passes, punts), but
    "yardLine" is reliable. It's measured from the HOME team's goal line.
  - In older games a play's "end" can be wrong, while the NEXT play's "start" is
    right. live_features.py uses the next play's start whenever it exists.
"""

from dataclasses import dataclass, field

import requests

BASE_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/"
TIMEOUT_SECONDS = 15


@dataclass
class Team:
    id: str = ""     # ESPN team id, e.g. "30"
    abbr: str = ""   # e.g. "JAX"
    names: tuple = ()  # e.g. ("Jacksonville Jaguars", "Jacksonville", "Jaguars"), to read play text


@dataclass
class GameListing:
    """One game on the scoreboard (for the "pick a game" menu)."""
    id: str
    name: str
    state: str       # "pre" (not started), "in" (live), "post" (finished)
    detail: str      # "Halftime", "Final", "Q3 8:42", ...
    home: Team
    away: Team
    home_score: int
    away_score: int


@dataclass
class Play:
    """One entry in ESPN's play-by-play. Some entries aren't real plays
    (timeouts, end of quarter...), so `type` matters."""
    id: str
    sequence: int          # ESPN's ordering number
    type: str              # "Rush", "Pass Reception", "Timeout", "End of Half", ...
    text: str              # full description
    period: int            # 1-4, 5 = overtime
    clock_seconds: int     # game clock when the play STARTED
    home_score: int        # score AFTER the play
    away_score: int
    # The situation right BEFORE the play (reliable)
    start_team_id: str     # team with the ball (kicking team on kickoffs)
    start_down: int        # 1-4, or 0/-1 when it isn't a normal down
    start_distance: int
    start_yards_to_endzone: int   # = nflverse's yardline_100
    start_text: str        # "2nd & 6 at BUF 35"
    # The situation right AFTER the play (only used for the newest live play)
    end_team_id: str
    end_down: int
    end_distance: int
    end_yards_to_endzone: int
    end_text: str
    drive_index: int = -1  # position in GameData.drives (-1 = unknown)
    stat_yardage: int = 0  # yards gained on the play (ESPN "statYardage")


@dataclass
class Drive:
    """One drive (for the late-game momentum features)."""
    id: str
    team_id: str           # team with the ball
    result: str            # ESPN's result: "TD", "FG", "PUNT", "INT", "DOWNS", ... ("" if still going)
    home_start: int = 0    # score when the drive started
    away_start: int = 0


@dataclass
class GameData:
    """Everything we need from one game's summary."""
    id: str
    home: Team
    away: Team
    home_score: int
    away_score: int
    state: str             # "pre", "in", "post"
    status_name: str       # "STATUS_IN_PROGRESS", "STATUS_HALFTIME", "STATUS_FINAL", ...
    detail: str            # human-readable status
    period: int            # current period
    clock_seconds: int     # current game clock
    espn_spread: float | None    # ESPN's home spread (negative = home favored)
    plays: list[Play] = field(default_factory=list)  # sorted, no duplicates
    drives: list[Drive] = field(default_factory=list)  # in order, no duplicates


# ---------- Small helpers: ESPN sometimes leaves fields out or sends numbers as text ----------

def get(d, *keys):
    """Safely dig into nested dicts: get(play, "start", "team", "id"). Returns None if missing."""
    for key in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(key)
    return d


def to_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def to_str(value):
    return "" if value is None else str(value)


def parse_clock(text):
    """'8:42' -> 522 seconds. Also handles ':36' and missing values."""
    if not text or ":" not in text:
        return 0
    minutes, seconds = text.split(":", 1)
    return to_int(minutes) * 60 + to_int(seconds)


def get_json(url):
    """Download a URL and return its JSON. Raises an error on network or HTTP problems."""
    response = requests.get(url, timeout=TIMEOUT_SECONDS,
                            headers={"User-Agent": "nfl-wp-tracker/1.0"})
    response.raise_for_status()   # turns HTTP 404, 500, ... into an exception
    return response.json()


# ---------- Scoreboard ----------

def read_teams(competitors):
    """Returns (home Team, away Team, home score, away score)."""
    home, away, home_score, away_score = Team(), Team(), 0, 0
    for c in competitors or []:
        t = c.get("team") or {}
        names = tuple(n for n in (to_str(t.get("displayName")), to_str(t.get("location")),
                                  to_str(t.get("name"))) if n)
        team = Team(to_str(t.get("id")), to_str(t.get("abbreviation")), names)
        score = to_int(c.get("score"))
        if c.get("homeAway") == "home":
            home, home_score = team, score
        else:
            away, away_score = team, score
    return home, away, home_score, away_score


def fetch_scoreboard():
    """Today's games."""
    data = get_json(BASE_URL + "scoreboard")
    games = []
    for event in data.get("events", []):
        competitions = event.get("competitions") or []
        if not competitions:
            continue
        home, away, home_score, away_score = read_teams(competitions[0].get("competitors"))
        games.append(GameListing(
            id=to_str(event.get("id")),
            name=to_str(event.get("name")),
            state=to_str(get(event, "status", "type", "state")),
            detail=to_str(get(event, "status", "type", "shortDetail")),
            home=home, away=away, home_score=home_score, away_score=away_score,
        ))
    return games


# ---------- Game summary ----------

def yards_to_endzone(side, team_id, home_id):
    """How far the team with the ball is from scoring (nflverse's yardline_100).
    Uses "yardLine" (measured from the home goal line), because ESPN's own
    "yardsToEndzone" is often wrong."""
    yard_line = side.get("yardLine") if isinstance(side, dict) else None
    if isinstance(yard_line, (int, float)) and team_id:
        return 100 - int(yard_line) if team_id == home_id else int(yard_line)
    return to_int(get(side, "yardsToEndzone"))   # fallback


def parse_play(p, home_id):
    start, end = p.get("start") or {}, p.get("end") or {}
    start_team = to_str(get(start, "team", "id"))
    end_team = to_str(get(end, "team", "id"))
    return Play(
        id=to_str(p.get("id")),
        sequence=to_int(p.get("sequenceNumber")),
        type=to_str(get(p, "type", "text")),
        text=to_str(p.get("text")),
        period=to_int(get(p, "period", "number")),
        clock_seconds=parse_clock(get(p, "clock", "displayValue")),
        home_score=to_int(p.get("homeScore")),
        away_score=to_int(p.get("awayScore")),
        start_team_id=start_team,
        start_down=to_int(start.get("down"), -1),
        start_distance=to_int(start.get("distance")),
        start_yards_to_endzone=yards_to_endzone(start, start_team, home_id),
        start_text=to_str(start.get("downDistanceText")),
        end_team_id=end_team,
        end_down=to_int(end.get("down"), -1),
        end_distance=to_int(end.get("distance")),
        end_yards_to_endzone=yards_to_endzone(end, end_team, home_id),
        end_text=to_str(end.get("downDistanceText")),
        stat_yardage=to_int(p.get("statYardage")),
    )


def parse_summary(data):
    competitions = get(data, "header", "competitions") or []
    if not competitions:
        raise ValueError("summary has no game info (wrong game id?)")
    comp = competitions[0]
    home, away, home_score, away_score = read_teams(comp.get("competitors"))
    status = comp.get("status") or {}

    # Betting line: first provider in pickcenter that has a spread.
    # (ESPN removes these for old games, so it may be missing.)
    espn_spread = None
    for pick in data.get("pickcenter") or []:
        if isinstance(pick.get("spread"), (int, float)):
            espn_spread = float(pick["spread"])
            break

    # Collect plays from every drive, skipping ids we've already seen.
    drives = data.get("drives") or {}
    all_drives = list(drives.get("previous") or []) + [drives.get("current") or {}]
    plays, seen, drive_list, drive_ids = [], set(), [], set()
    for drive in all_drives:
        if not drive.get("plays"):
            continue
        drive_id = to_str(drive.get("id"))
        if drive_id and drive_id in drive_ids:
            continue   # live: the current drive is listed twice
        drive_ids.add(drive_id)
        index = len(drive_list)
        drive_list.append(Drive(id=drive_id, team_id=to_str(get(drive, "team", "id")),
                                result=to_str(drive.get("result"))))
        for p in drive.get("plays") or []:
            play = parse_play(p, home.id)
            if play.id and play.id not in seen:
                seen.add(play.id)
                play.drive_index = index
                plays.append(play)
    plays.sort(key=lambda play: play.sequence)

    # Score when each drive started = score after the entry before its first play
    started = set()
    for k, play in enumerate(plays):
        if play.drive_index >= 0 and play.drive_index not in started:
            started.add(play.drive_index)
            d = drive_list[play.drive_index]
            d.home_start = plays[k - 1].home_score if k else 0
            d.away_start = plays[k - 1].away_score if k else 0

    return GameData(
        id=to_str(comp.get("id")),
        home=home, away=away, home_score=home_score, away_score=away_score,
        state=to_str(get(status, "type", "state")),
        status_name=to_str(get(status, "type", "name")),
        detail=to_str(get(status, "type", "detail")),
        period=to_int(status.get("period")),
        clock_seconds=parse_clock(status.get("displayClock")),
        espn_spread=espn_spread,
        plays=plays,
        drives=drive_list,
    )


def fetch_game(event_id):
    """Download and read one game's summary (live or finished)."""
    return parse_summary(get_json(f"{BASE_URL}summary?event={event_id}"))
