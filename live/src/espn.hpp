// espn.hpp - download and read data from ESPN's public NFL API.
#pragma once

#include <optional>
#include <string>
#include <vector>

struct Team {
    std::string id;    // ESPN team id, e.g. "30"
    std::string abbr;  // e.g. "JAX"
};

// One game on the scoreboard (used for the "pick a game" menu).
struct GameListing {
    std::string id;      // ESPN event id, e.g. "401873123"
    std::string name;    // "Pittsburgh Steelers at Jacksonville Jaguars"
    std::string state;   // "pre" (not started), "in" (live), "post" (finished)
    std::string detail;  // "Halftime", "Final", "Q3 8:42", ...
    Team home, away;
    int home_score = 0, away_score = 0;
};

// One entry in ESPN's play-by-play list. ESPN also lists things that are
// not real plays (timeouts, end of quarter...), so `type` matters.
struct Play {
    std::string id;
    long sequence = 0;        // ESPN's ordering number
    std::string type;         // "Rush", "Pass Reception", "Timeout", "End of Half", ...
    std::string text;         // full description
    int period = 0;           // 1-4, 5 = overtime
    int clock_seconds = 0;    // game clock when the play STARTED
    int home_score = 0;       // score AFTER the play
    int away_score = 0;
    // The situation right BEFORE the play (always reliable)
    std::string start_team_id;    // team with the ball (kicking team on kickoffs)
    int start_down = -1;          // 1-4, or 0/-1 when it isn't a normal down
    int start_distance = 0;
    int start_yards_to_endzone = 0;
    std::string start_text;       // "2nd & 6 at BUF 35"

    // The situation right AFTER the play. Only used for the newest play of a
    // live game: in older games ESPN's "end" is sometimes wrong (e.g. it says
    // 3rd & 10 when the next play's start correctly says 3rd & 5).
    int end_down = -1;            // 1-4, or 0/-1 when it isn't a normal down
    int end_distance = 0;         // yards to go
    int end_yards_to_endzone = 0; // yards from scoring = nflverse's yardline_100
    std::string end_team_id;      // team with the ball after the play
    std::string end_text;         // "2nd & 6 at BUF 35"
};

// Everything we need from one game's "summary" endpoint.
struct GameData {
    std::string id;
    Team home, away;
    int home_score = 0, away_score = 0;
    std::string state;          // "pre", "in", "post"
    std::string status_name;    // "STATUS_IN_PROGRESS", "STATUS_HALFTIME", "STATUS_FINAL", ...
    std::string detail;         // human-readable status
    int period = 0;             // current period
    int clock_seconds = 0;      // current game clock
    std::optional<double> espn_spread;  // ESPN's home spread (negative = home favored)
    std::vector<Play> plays;    // sorted, no duplicates
};

// Download a URL and return the body. Throws std::runtime_error on failure.
std::string http_get(const std::string& url);

// Today's games from the scoreboard endpoint.
std::vector<GameListing> fetch_scoreboard();

// Download and read one game's summary (live or finished).
GameData fetch_game(const std::string& event_id);

// Read a summary from JSON text you already have (used by fetch_game).
GameData parse_summary(const std::string& json_text);

// "8:42" -> 522 seconds
int parse_clock(const std::string& text);
