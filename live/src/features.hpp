// features.hpp - turn ESPN plays into the exact inputs the model was trained on.
#pragma once

#include <array>
#include <string>
#include <vector>

#include "espn.hpp"

constexpr int kNumFeatures = 11;

// MUST match src/features.py FEATURES and models/feature_order.txt.
// model.cpp checks this list against feature_order.txt when it starts.
constexpr std::array<const char*, kNumFeatures> kFeatureOrder = {
    "score_differential",
    "game_seconds_remaining",
    "half_seconds_remaining",
    "down",
    "ydstogo",
    "yardline_100",
    "posteam_timeouts_remaining",
    "defteam_timeouts_remaining",
    "home",
    "receive_2h_ko",
    "spread_line",
};

using FeatureRow = std::array<float, kNumFeatures>;

// The game situation right after one play: what we show and what we predict on.
struct Snapshot {
    std::string play_id;
    int period = 0;
    int clock_seconds = 0;
    int home_score = 0, away_score = 0;
    std::string posteam_id;     // team with the ball now
    std::string situation;      // "2nd & 6 at BUF 35" or "kickoff next"
    bool halftime = false;
    bool kickoff_next = false;  // after a score: we estimate "1st & 10 at own 30"
    FeatureRow features{};
};

// spread_line_home: Vegas spread from the HOME team's view, nflverse style
// (+3 means the home team is favored by 3).
// game_is_live: true while the game is in progress (affects the clock after the newest play).
std::vector<Snapshot> build_snapshots(const GameData& game, double spread_line_home,
                                      bool game_is_live);
