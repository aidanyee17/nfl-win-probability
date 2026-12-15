// model.hpp - load the trained XGBoost model and predict win probability.
#pragma once

#include <xgboost/c_api.h>

#include <string>

#include "features.hpp"

class WinProbModel {
public:
    // Loads models/wp_model.json and checks models/feature_order.txt matches
    // kFeatureOrder. Throws std::runtime_error if anything is wrong.
    explicit WinProbModel(const std::string& models_dir);
    ~WinProbModel();

    // Not copyable: the model handle must be freed exactly once.
    WinProbModel(const WinProbModel&) = delete;
    WinProbModel& operator=(const WinProbModel&) = delete;

    // Chance (0 to 1) that the team with the ball wins.
    float predict(const FeatureRow& row) const;

private:
    BoosterHandle booster_ = nullptr;
};
