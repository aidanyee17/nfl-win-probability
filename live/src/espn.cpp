// espn.cpp - download and read data from ESPN's public NFL API.
//
// Field names here come from real responses (checked December 2026):
//   scoreboard: events[].competitions[0].competitors[] (homeAway, team.abbreviation, score)
//   summary:    header.competitions[0]  -> teams, scores, status (period, displayClock)
//               pickcenter[0].spread    -> home team's line, NEGATIVE = home favored
//               drives.previous[].plays[] and drives.current.plays[] -> play-by-play
//                 (field position: use start/end.yardLine, NOT yardsToEndzone, which
//                  is often wrong; the play's start is more reliable than its end)
//                 (during a live game, the current drive's plays ALSO appear in
//                  drives.previous, so we remove duplicates by play id)

#include "espn.hpp"

#include <curl/curl.h>

#include <algorithm>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unordered_set>

using json = nlohmann::json;

namespace {

const std::string kBase = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/";

// libcurl calls this with each chunk of downloaded data; we append it to a string.
size_t write_to_string(char* data, size_t size, size_t count, void* out) {
    static_cast<std::string*>(out)->append(data, size * count);
    return size * count;
}

// --- Small helpers that never throw: ESPN sometimes leaves fields out, or sends
// --- numbers as text (scores are "17", not 17). These return a default instead.

const json& field(const json& j, const char* key) {
    static const json null_value;
    if (j.is_object()) {
        auto it = j.find(key);
        if (it != j.end()) return *it;
    }
    return null_value;
}

int as_int(const json& v, int fallback = 0) {
    if (v.is_number()) return v.get<int>();
    if (v.is_string()) {
        try { return std::stoi(v.get<std::string>()); } catch (...) {}
    }
    return fallback;
}

long as_long(const json& v, long fallback = 0) {
    if (v.is_number()) return v.get<long>();
    if (v.is_string()) {
        try { return std::stol(v.get<std::string>()); } catch (...) {}
    }
    return fallback;
}

std::string as_string(const json& v) {
    if (v.is_string()) return v.get<std::string>();
    if (v.is_number_integer()) return std::to_string(v.get<long>());
    return "";
}

// How far the team with the ball is from scoring (nflverse's yardline_100).
// ESPN's own "yardsToEndzone" field is often wrong (e.g. on incomplete passes
// and punts), but "yardLine" is reliable: it's measured from the HOME team's
// goal line, so for the home team we flip it.
int yards_to_endzone(const json& side, const std::string& team_id, const std::string& home_id) {
    const json& yard_line = field(side, "yardLine");
    if (yard_line.is_number() && !team_id.empty()) {
        int yl = yard_line.get<int>();
        return team_id == home_id ? 100 - yl : yl;
    }
    return as_int(field(side, "yardsToEndzone"));  // fallback
}

Play parse_play(const json& p, const std::string& home_id) {
    Play play;
    play.id = as_string(field(p, "id"));
    play.sequence = as_long(field(p, "sequenceNumber"));
    play.type = as_string(field(field(p, "type"), "text"));
    play.text = as_string(field(p, "text"));
    play.period = as_int(field(field(p, "period"), "number"));
    play.clock_seconds = parse_clock(as_string(field(field(p, "clock"), "displayValue")));
    play.home_score = as_int(field(p, "homeScore"));
    play.away_score = as_int(field(p, "awayScore"));

    const json& start = field(p, "start");
    play.start_team_id = as_string(field(field(start, "team"), "id"));
    play.start_down = as_int(field(start, "down"), -1);
    play.start_distance = as_int(field(start, "distance"));
    play.start_yards_to_endzone = yards_to_endzone(start, play.start_team_id, home_id);
    play.start_text = as_string(field(start, "downDistanceText"));

    const json& end = field(p, "end");
    play.end_down = as_int(field(end, "down"), -1);
    play.end_distance = as_int(field(end, "distance"));
    play.end_team_id = as_string(field(field(end, "team"), "id"));
    play.end_yards_to_endzone = yards_to_endzone(end, play.end_team_id, home_id);
    play.end_text = as_string(field(end, "downDistanceText"));
    return play;
}

}  // namespace

int parse_clock(const std::string& text) {
    // "8:42" -> 8*60 + 42. Also handles ":36" and "0:00".
    auto colon = text.find(':');
    if (colon == std::string::npos) return 0;
    int minutes = 0, seconds = 0;
    try {
        if (colon > 0) minutes = std::stoi(text.substr(0, colon));
        seconds = std::stoi(text.substr(colon + 1));
    } catch (...) {
        return 0;
    }
    return minutes * 60 + seconds;
}

std::string http_get(const std::string& url) {
    CURL* curl = curl_easy_init();
    if (!curl) throw std::runtime_error("could not start libcurl");

    std::string body;
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_to_string);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &body);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 15L);  // give up after 15 seconds
    curl_easy_setopt(curl, CURLOPT_USERAGENT, "nfl-wp-tracker/1.0");

    CURLcode result = curl_easy_perform(curl);
    long status = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
    curl_easy_cleanup(curl);  // always clean up, even on errors

    if (result != CURLE_OK)
        throw std::runtime_error(std::string("network error: ") + curl_easy_strerror(result));
    if (status != 200)
        throw std::runtime_error("ESPN returned HTTP " + std::to_string(status));
    return body;
}

std::vector<GameListing> fetch_scoreboard() {
    json j = json::parse(http_get(kBase + "scoreboard"));

    std::vector<GameListing> games;
    for (const json& event : field(j, "events")) {
        GameListing g;
        g.id = as_string(field(event, "id"));
        g.name = as_string(field(event, "name"));
        const json& type = field(field(event, "status"), "type");
        g.state = as_string(field(type, "state"));
        g.detail = as_string(field(type, "shortDetail"));

        const json& comps = field(event, "competitions");
        if (!comps.is_array() || comps.empty()) continue;
        for (const json& c : field(comps[0], "competitors")) {
            Team t{as_string(field(field(c, "team"), "id")),
                   as_string(field(field(c, "team"), "abbreviation"))};
            int score = as_int(field(c, "score"));
            if (as_string(field(c, "homeAway")) == "home") {
                g.home = t;
                g.home_score = score;
            } else {
                g.away = t;
                g.away_score = score;
            }
        }
        games.push_back(g);
    }
    return games;
}

GameData parse_summary(const std::string& json_text) {
    json j = json::parse(json_text);  // throws if the text isn't valid JSON
    GameData g;

    const json& comps = field(field(j, "header"), "competitions");
    if (!comps.is_array() || comps.empty())
        throw std::runtime_error("summary has no game info (wrong game id?)");
    const json& comp = comps[0];
    g.id = as_string(field(comp, "id"));

    for (const json& c : field(comp, "competitors")) {
        Team t{as_string(field(field(c, "team"), "id")),
               as_string(field(field(c, "team"), "abbreviation"))};
        int score = as_int(field(c, "score"));
        if (as_string(field(c, "homeAway")) == "home") {
            g.home = t;
            g.home_score = score;
        } else {
            g.away = t;
            g.away_score = score;
        }
    }

    const json& status = field(comp, "status");
    const json& type = field(status, "type");
    g.state = as_string(field(type, "state"));
    g.status_name = as_string(field(type, "name"));
    g.detail = as_string(field(type, "detail"));
    g.period = as_int(field(status, "period"));
    g.clock_seconds = parse_clock(as_string(field(status, "displayClock")));

    // Betting line: first provider in pickcenter that has a spread.
    // (ESPN removes these for old games, so it may be missing.)
    for (const json& pick : field(j, "pickcenter")) {
        const json& spread = field(pick, "spread");
        if (spread.is_number()) {
            g.espn_spread = spread.get<double>();
            break;
        }
    }

    // Collect plays from every drive, skipping ids we've already seen.
    std::unordered_set<std::string> seen;
    auto add_plays = [&](const json& drive) {
        for (const json& p : field(drive, "plays")) {
            Play play = parse_play(p, g.home.id);
            if (play.id.empty() || seen.count(play.id)) continue;
            seen.insert(play.id);
            g.plays.push_back(play);
        }
    };
    const json& drives = field(j, "drives");
    for (const json& drive : field(drives, "previous")) add_plays(drive);
    add_plays(field(drives, "current"));

    std::stable_sort(g.plays.begin(), g.plays.end(),
                     [](const Play& a, const Play& b) { return a.sequence < b.sequence; });
    return g;
}

GameData fetch_game(const std::string& event_id) {
    return parse_summary(http_get(kBase + "summary?event=" + event_id));
}
