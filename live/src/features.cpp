// features.cpp - turn ESPN plays into the exact inputs the model was trained on.
//
// Everything is from the view of the team with the ball ("posteam"), just like
// src/features.py. For each play we describe the situation right after it, which
// is the situation right before the NEXT real play. That's exactly what each
// nflverse training row describes (the moment before the snap).

#include "features.hpp"

#include <algorithm>
#include <map>

namespace {

// ESPN entries that are not real plays. We read them (timeouts) but don't print them.
bool is_non_play(const std::string& type) {
    return type == "Timeout" || type == "Official Timeout" || type == "Two-minute warning" ||
           type == "End Period" || type == "End of Regulation" || type == "End of Game" ||
           type == "Coin Toss";
}

bool is_kickoff(const Play& p) { return p.type.find("Kickoff") != std::string::npos; }

// A normal down: 1st-4th, somewhere on the field, with a team that has the ball
bool is_scrimmage_start(const Play& p) {
    return p.start_down >= 1 && p.start_down <= 4 && p.start_yards_to_endzone > 0 &&
           p.start_yards_to_endzone < 100 && !p.start_team_id.empty();
}
bool is_scrimmage_end(const Play& p) {
    return p.end_down >= 1 && p.end_down <= 4 && p.end_yards_to_endzone > 0 &&
           p.end_yards_to_endzone < 100 && !p.end_team_id.empty();
}

// Which "half" a period belongs to. Timeouts reset each half (and again in overtime).
int half_of(int period) { return period <= 2 ? 1 : (period <= 4 ? 2 : 3); }
int timeouts_per_half(int period) { return period >= 5 ? 2 : 3; }

// Same formulas as nflverse. In overtime both equal the overtime clock.
int game_seconds_remaining(int period, int clock) {
    return period <= 4 ? (4 - period) * 900 + clock : clock;
}
int half_seconds_remaining(int period, int clock) {
    if (period >= 5) return clock;
    return (period % 2 == 1 ? 900 : 0) + clock;  // Q1/Q3 still have a full quarter after
}

// "Timeout #2 by GB at 01:34." -> GB's team id.
// The play text uses the NFL's own team codes, which sometimes differ from
// ESPN's abbreviations (Houston is "HST" in the text but "HOU" everywhere else).
std::string timeout_team_id(const std::string& text, const GameData& g) {
    static const std::map<std::string, std::string> nfl_to_espn = {
        {"ARZ", "ARI"}, {"BLT", "BAL"}, {"CLV", "CLE"}, {"HST", "HOU"},
        {"JAC", "JAX"}, {"LA", "LAR"},  {"WAS", "WSH"},
    };
    auto by = text.find(" by ");
    if (by == std::string::npos) return "";
    auto start = by + 4;
    auto end = text.find(' ', start);
    std::string abbr = text.substr(start, end == std::string::npos ? std::string::npos : end - start);
    if (auto it = nfl_to_espn.find(abbr); it != nfl_to_espn.end()) abbr = it->second;

    if (abbr == g.home.abbr) return g.home.id;
    if (abbr == g.away.abbr) return g.away.id;
    // Unknown code: if only one team's abbreviation starts with the same letter, it's them
    bool home_like = !abbr.empty() && !g.home.abbr.empty() && abbr[0] == g.home.abbr[0];
    bool away_like = !abbr.empty() && !g.away.abbr.empty() && abbr[0] == g.away.abbr[0];
    if (home_like != away_like) return home_like ? g.home.id : g.away.id;
    return "";
}

bool contains_safety(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), ::toupper);
    return text.find("SAFETY") != std::string::npos;
}

// Timeouts each team has used, per half (index 1, 2, 3 = overtime)
struct TimeoutsUsed {
    std::array<int, 4> home{}, away{};
};

}  // namespace

std::vector<Snapshot> build_snapshots(const GameData& g, double spread_line_home,
                                      bool game_is_live) {
    std::vector<Snapshot> snapshots;
    const auto& plays = g.plays;
    const size_t n = plays.size();

    // Who kicked off to start the game? That team receives the 2nd-half kickoff.
    std::string opening_kicker_id;
    for (const Play& p : plays) {
        if (is_kickoff(p) && p.period == 1) {
            opening_kicker_id = p.start_team_id;  // on kickoffs, start.team = kicking team
            break;
        }
    }

    // used_before[k] = timeouts used by each team before entry k
    std::vector<TimeoutsUsed> used_before(n + 1);
    for (size_t k = 0; k < n; ++k) {
        used_before[k + 1] = used_before[k];
        if (plays[k].type != "Timeout") continue;
        std::string team = timeout_team_id(plays[k].text, g);
        int half = half_of(plays[k].period);
        if (team == g.home.id) used_before[k + 1].home[half]++;
        if (team == g.away.id) used_before[k + 1].away[half]++;
    }

    for (size_t i = 0; i < n; ++i) {
        const Play& p = plays[i];
        if (is_non_play(p.type)) continue;

        int prev_home = i > 0 ? plays[i - 1].home_score : 0;
        int prev_away = i > 0 ? plays[i - 1].away_score : 0;
        bool home_scored = p.home_score > prev_home;
        bool away_scored = p.away_score > prev_away;

        Snapshot s;
        s.play_id = p.id;
        s.home_score = p.home_score;
        s.away_score = p.away_score;
        int down = 0, ydstogo = 0, yardline_100 = 0;
        size_t timeouts_index = i + 1;  // count timeouts before this entry

        // The next entry that is a real play (skipping timeouts etc.), if any
        size_t j = i + 1;
        while (j < n && is_non_play(plays[j].type)) ++j;
        const Play* next = j < n ? &plays[j] : nullptr;

        if (p.type == "End of Half") {
            // Halftime: next up is the 2nd-half kickoff to the team that kicked first.
            if (opening_kicker_id.empty()) continue;
            s.halftime = true;
            s.kickoff_next = true;
            s.period = 3;
            s.clock_seconds = 900;
            s.posteam_id = opening_kicker_id;
        } else if (next && is_scrimmage_start(*next) && next->type != "End of Half") {
            // Best case: the next play's "start" tells us exactly where things stand
            s.posteam_id = next->start_team_id;
            down = next->start_down;
            ydstogo = next->start_distance;
            yardline_100 = next->start_yards_to_endzone;
            s.situation = next->start_text;
            s.period = next->period;
            s.clock_seconds = next->clock_seconds;
            timeouts_index = j;
        } else if (next && is_kickoff(*next)) {
            // A kickoff is next: the team NOT kicking will get the ball
            s.kickoff_next = true;
            s.posteam_id = next->start_team_id == g.home.id ? g.away.id : g.home.id;
            s.period = next->period;
            s.clock_seconds = next->clock_seconds;
            timeouts_index = j;
        } else if (!next && g.state == "post") {
            continue;  // the game's last play (e.g. a walk-off score): "FINAL" says it all
        } else {
            // No next play yet (newest play of a live game) or end of a half:
            // use ESPN's "end" of this play and the current clock.
            if (i + 1 < n) {
                s.period = plays[i + 1].period;
                s.clock_seconds = plays[i + 1].clock_seconds;
            } else if (game_is_live) {
                s.period = g.period;
                s.clock_seconds = g.clock_seconds;
            } else {
                s.period = p.period;
                s.clock_seconds = p.clock_seconds;
            }
            if (is_scrimmage_end(p)) {
                s.posteam_id = p.end_team_id;
                down = p.end_down;
                ydstogo = p.end_distance;
                yardline_100 = p.end_yards_to_endzone;
                s.situation = p.end_text;
            } else if (home_scored || away_scored) {
                // After a score there's a kickoff. The team that was scored on
                // receives, except after a safety.
                int points = (p.home_score - prev_home) + (p.away_score - prev_away);
                bool safety = points == 2 && contains_safety(p.text);
                bool home_receives = safety ? home_scored : away_scored;
                s.posteam_id = home_receives ? g.home.id : g.away.id;
                s.kickoff_next = true;
            } else {
                continue;  // nothing we can predict on (rare)
            }
        }

        if (s.kickoff_next) {
            // Estimate the receiving team will start at about its own 30
            down = 1;
            ydstogo = 10;
            yardline_100 = 70;
            s.situation = s.halftime ? "2nd-half kickoff next" : "kickoff next";
        }
        if (s.situation.empty()) s.situation = std::to_string(down) + " & " + std::to_string(ydstogo);

        // --- Build the features, from the posteam's point of view
        bool home = s.posteam_id == g.home.id;
        int pos_score = home ? s.home_score : s.away_score;
        int def_score = home ? s.away_score : s.home_score;

        int half = half_of(s.period);
        int max_to = timeouts_per_half(s.period);
        const TimeoutsUsed& used = used_before[std::min(timeouts_index, n)];
        int pos_to = std::max(0, max_to - (home ? used.home[half] : used.away[half]));
        int def_to = std::max(0, max_to - (home ? used.away[half] : used.home[half]));

        // receive_2h_ko only matters in the 1st half (0 after halftime, like training).
        // If ESPN didn't record the opening kickoff, we can't know, so we use 0.
        bool receives_2h = !opening_kicker_id.empty() && s.posteam_id == opening_kicker_id;
        bool first_half = s.period <= 2;

        s.features = {
            static_cast<float>(pos_score - def_score),
            static_cast<float>(game_seconds_remaining(s.period, s.clock_seconds)),
            static_cast<float>(half_seconds_remaining(s.period, s.clock_seconds)),
            static_cast<float>(down),
            static_cast<float>(ydstogo),
            static_cast<float>(yardline_100),
            static_cast<float>(pos_to),
            static_cast<float>(def_to),
            home ? 1.0f : 0.0f,
            (first_half && receives_2h) ? 1.0f : 0.0f,
            static_cast<float>(home ? spread_line_home : -spread_line_home),
        };
        snapshots.push_back(s);
    }
    return snapshots;
}
