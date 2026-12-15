// main.cpp - track an NFL game and print the win probability after every play.
//
//   wp_tracker                     pick one of today's games, then follow it live
//   wp_tracker --game 401873123    follow a specific game live
//   wp_tracker --replay 401873122  replay a finished game, play by play
//
// Run "wp_tracker --help" for all options.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>

#include <curl/curl.h>

#include "espn.hpp"
#include "features.hpp"
#include "model.hpp"

namespace {

constexpr int kPollSeconds = 10;

struct Options {
    std::string game_id;                 // --game or --replay
    bool replay = false;
    int delay_ms = 0;                    // pause between plays in replay mode
    std::optional<double> spread;        // --spread (home view, + = home favored)
    std::string csv_path;                // --csv: also save every row to a file
    std::string predict_csv_path;        // --predict-csv: test mode for the model only
    std::string models_dir = MODELS_DIR; // set by CMake; override with --model-dir
};

void print_help() {
    std::cout <<
        "Usage: wp_tracker [options]\n\n"
        "  (no options)          list today's games, pick one, follow it live\n"
        "  --game ID             follow ESPN game ID live\n"
        "  --replay ID           replay a finished game play by play\n"
        "  --delay MS            in replay, wait MS milliseconds between plays\n"
        "  --spread X            Vegas spread for the HOME team, + = home favored\n"
        "                        (default: ESPN's line; 0 if ESPN has none)\n"
        "  --csv FILE            also save each play's features and prediction to FILE\n"
        "  --predict-csv FILE    predict for each row of FILE (11 feature columns)\n"
        "  --model-dir DIR       folder with wp_model.json (default: repo's models/)\n";
}

Options parse_args(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(arg + " needs a value");
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") { print_help(); std::exit(0); }
        else if (arg == "--game") o.game_id = next();
        else if (arg == "--replay") { o.game_id = next(); o.replay = true; }
        else if (arg == "--delay") o.delay_ms = std::stoi(next());
        else if (arg == "--spread") o.spread = std::stod(next());
        else if (arg == "--csv") o.csv_path = next();
        else if (arg == "--predict-csv") o.predict_csv_path = next();
        else if (arg == "--model-dir") o.models_dir = next();
        else throw std::runtime_error("unknown option " + arg + " (try --help)");
    }
    return o;
}

// ---------- Formatting ----------

std::string clock_text(int seconds) {
    char buf[16];
    std::snprintf(buf, sizeof buf, "%d:%02d", seconds / 60, seconds % 60);
    return buf;
}

std::string period_text(int period) {
    if (period <= 4) return "Q" + std::to_string(period);
    return period == 5 ? "OT" : "OT" + std::to_string(period - 4);
}

std::string percent(float p) {
    char buf[16];
    std::snprintf(buf, sizeof buf, "%.1f%%", p * 100.0f);
    return buf;
}

// "Q3 8:42 | PIT 6 - JAX 17 | JAX ball, 2nd & 6 at PIT 35 | JAX win prob: 68.4% | JAX (home): 68.4%"
std::string format_line(const GameData& g, const Snapshot& s, float posteam_wp) {
    bool home_has_ball = s.posteam_id == g.home.id;
    const std::string& pos = home_has_ball ? g.home.abbr : g.away.abbr;
    float home_wp = home_has_ball ? posteam_wp : 1.0f - posteam_wp;

    std::ostringstream line;
    if (s.halftime) line << "HALFTIME";
    else line << period_text(s.period) << " " << clock_text(s.clock_seconds);
    line << " | " << g.away.abbr << " " << s.away_score << " - " << g.home.abbr << " "
         << s.home_score << " | " << pos << " ball, " << s.situation << " | " << pos
         << " win prob: " << percent(posteam_wp) << " | " << g.home.abbr
         << " (home): " << percent(home_wp);
    return line.str();
}

void print_final(const GameData& g) {
    std::cout << "FINAL | " << g.away.abbr << " " << g.away_score << " - " << g.home.abbr << " "
              << g.home_score << " | ";
    if (g.home_score == g.away_score) std::cout << "Tie game\n";
    else std::cout << (g.home_score > g.away_score ? g.home.abbr : g.away.abbr) << " wins\n";
}

// ---------- Spread ----------

// Our model uses nflverse's convention (+ = home favored). ESPN's is the
// opposite (JAX -6 means JAX, the home team, is favored), so we flip the sign.
double choose_spread(const Options& o, const GameData& g) {
    if (o.spread) return *o.spread;
    if (g.espn_spread) {
        std::cout << "Vegas line from ESPN: " << g.home.abbr << " "
                  << (*g.espn_spread > 0 ? "+" : "") << *g.espn_spread << "\n";
        return -*g.espn_spread;
    }
    std::cout << "[!] ESPN has no betting line for this game. Using 0 (an even matchup).\n"
                 "    Pass --spread X for better predictions (+X = home favored by X).\n";
    return 0.0;
}

// ---------- CSV output (for checking against Python) ----------

void write_csv_header(std::ofstream& csv) {
    csv << "play_id,period,clock_seconds,posteam,home_score,away_score,kickoff_next";
    for (const char* name : kFeatureOrder) csv << "," << name;
    csv << ",posteam_wp\n";
}

void write_csv_row(std::ofstream& csv, const GameData& g, const Snapshot& s, float wp) {
    csv << s.play_id << "," << s.period << "," << s.clock_seconds << ","
        << (s.posteam_id == g.home.id ? g.home.abbr : g.away.abbr) << "," << s.home_score
        << "," << s.away_score << "," << (s.kickoff_next ? 1 : 0);
    for (float f : s.features) csv << "," << f;
    char buf[32];
    std::snprintf(buf, sizeof buf, ",%.8f\n", wp);
    csv << buf;
}

// ---------- Modes ----------

// Print every snapshot we haven't printed yet. Returns how many were new.
int print_new_plays(const GameData& g, const std::vector<Snapshot>& snaps,
                    const WinProbModel& model, std::unordered_set<std::string>& printed,
                    std::ofstream* csv, int delay_ms) {
    int count = 0;
    for (const Snapshot& s : snaps) {
        if (!printed.insert(s.play_id).second) continue;  // already shown
        float wp = model.predict(s.features);
        std::cout << format_line(g, s, wp) << "\n" << std::flush;
        if (csv) write_csv_row(*csv, g, s, wp);
        ++count;
        if (delay_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
    }
    return count;
}

int run_replay(const Options& o, const WinProbModel& model) {
    std::cout << "Downloading game " << o.game_id << "...\n";
    GameData g = fetch_game(o.game_id);
    if (g.state != "post")
        std::cout << "[!] This game isn't finished. Replaying the plays so far.\n";
    std::cout << g.away.abbr << " at " << g.home.abbr << ", " << g.plays.size()
              << " ESPN entries\n";

    double spread = choose_spread(o, g);
    std::ofstream csv;
    if (!o.csv_path.empty()) {
        csv.open(o.csv_path);
        if (!csv) throw std::runtime_error("can't write " + o.csv_path);
        write_csv_header(csv);
    }

    std::unordered_set<std::string> printed;
    auto snaps = build_snapshots(g, spread, /*game_is_live=*/false);
    print_new_plays(g, snaps, model, printed, csv.is_open() ? &csv : nullptr, o.delay_ms);
    if (g.state == "post") print_final(g);
    if (csv.is_open()) std::cout << "Saved rows to " << o.csv_path << "\n";
    return 0;
}

int run_live(const Options& o, const WinProbModel& model) {
    std::unordered_set<std::string> printed;
    std::optional<double> spread;  // decided once, from the first good download
    std::string last_status;
    int failures = 0;

    std::cout << "Following game " << o.game_id << ". Checking every " << kPollSeconds
              << " seconds. Press Ctrl+C to stop.\n";

    while (true) {
        try {
            GameData g = fetch_game(o.game_id);
            failures = 0;
            if (!spread) {
                std::cout << g.away.abbr << " at " << g.home.abbr << "\n";
                spread = choose_spread(o, g);
            }

            // Tell the user when the game's status changes (halftime, delays, etc.)
            if (g.status_name != last_status) {
                if (g.state == "pre") std::cout << "Not started yet: " << g.detail << "\n";
                else if (g.status_name != "STATUS_IN_PROGRESS" && g.state != "post")
                    std::cout << "[" << g.detail << "]\n";
                last_status = g.status_name;
            }

            if (g.state != "pre") {
                auto snaps = build_snapshots(g, *spread, /*game_is_live=*/g.state == "in");
                print_new_plays(g, snaps, model, printed, nullptr, 0);
            }
            if (g.state == "post") {
                print_final(g);
                return 0;
            }
        } catch (const std::exception& e) {
            // Network hiccup or a strange response: report it and try again next time
            ++failures;
            std::cout << "[!] Couldn't update (" << e.what() << "). Retrying in "
                      << kPollSeconds << "s";
            if (failures > 1) std::cout << " (" << failures << " failures in a row)";
            std::cout << "\n";
        }
        std::this_thread::sleep_for(std::chrono::seconds(kPollSeconds));
    }
}

// Ask which of today's games to follow. Returns "" if the user quits.
std::string pick_game() {
    std::vector<GameListing> games = fetch_scoreboard();
    if (games.empty()) {
        std::cout << "No NFL games on ESPN's scoreboard right now.\n";
        return "";
    }
    std::cout << "NFL games:\n";
    for (size_t i = 0; i < games.size(); ++i) {
        const auto& g = games[i];
        char row[160];
        std::snprintf(row, sizeof row, "  %2zu) %-4s %2d @ %-4s %2d   %s%s\n", i + 1,
                      g.away.abbr.c_str(), g.away_score, g.home.abbr.c_str(), g.home_score,
                      g.detail.c_str(), g.state == "in" ? "   <- LIVE" : "");
        std::cout << row;
    }
    while (true) {
        std::cout << "Pick a game (1-" << games.size() << ", q to quit): " << std::flush;
        std::string answer;
        if (!std::getline(std::cin, answer) || answer == "q") return "";
        try {
            size_t n = std::stoul(answer);
            if (n >= 1 && n <= games.size()) {
                const auto& g = games[n - 1];
                if (g.state == "post")
                    std::cout << "That game is over, so here's a replay instead.\n";
                return g.id;
            }
        } catch (...) {}
        std::cout << "Please type a number from the list.\n";
    }
}

int run_predict_csv(const Options& o, const WinProbModel& model) {
    std::ifstream in(o.predict_csv_path);
    if (!in) throw std::runtime_error("can't open " + o.predict_csv_path);
    std::string line;
    std::getline(in, line);  // skip the header row
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        FeatureRow row{};
        std::stringstream cells(line);
        std::string cell;
        for (int i = 0; i < kNumFeatures; ++i) {
            if (!std::getline(cells, cell, ','))
                throw std::runtime_error("row has fewer than 11 columns: " + line);
            row[i] = std::stof(cell);
        }
        std::printf("%.8f\n", model.predict(row));
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    // Print every line immediately, even when output goes to a file or another program
    std::cout << std::unitbuf;
    curl_global_init(CURL_GLOBAL_DEFAULT);
    int exit_code = 0;
    try {
        Options o = parse_args(argc, argv);
        WinProbModel model(o.models_dir);

        if (!o.predict_csv_path.empty()) {
            exit_code = run_predict_csv(o, model);
        } else if (o.replay) {
            exit_code = run_replay(o, model);
        } else {
            if (o.game_id.empty()) o.game_id = pick_game();
            if (!o.game_id.empty()) exit_code = run_live(o, model);
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        exit_code = 1;
    }
    curl_global_cleanup();
    return exit_code;
}
