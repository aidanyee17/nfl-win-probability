// model.cpp - load the trained XGBoost model and predict win probability.
//
// XGBoost's C API works with "handles" (pointers to objects inside the library).
// Every call returns 0 on success; on failure, XGBGetLastError() says why.

#include "model.hpp"

#include <cmath>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace {

// Turn an XGBoost error code into a C++ exception with a readable message.
void check(int code, const std::string& what) {
    if (code != 0) throw std::runtime_error(what + ": " + XGBGetLastError());
}

// The model only works if we send features in the order it was trained with.
void check_feature_order(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("can't open " + path + " (run python src/train.py)");

    std::vector<std::string> names;
    std::string line;
    while (std::getline(file, line))
        if (!line.empty()) names.push_back(line);

    bool same = names.size() == kFeatureOrder.size();
    for (size_t i = 0; same && i < names.size(); ++i) same = names[i] == kFeatureOrder[i];
    if (!same)
        throw std::runtime_error(path + " doesn't match kFeatureOrder in features.hpp. "
                                 "The model was trained on different features.");
}

}  // namespace

WinProbModel::WinProbModel(const std::string& models_dir) {
    check_feature_order(models_dir + "/feature_order.txt");

    std::string model_path = models_dir + "/wp_model.json";
    if (!std::ifstream(model_path))
        throw std::runtime_error("can't find " + model_path + " (run python src/train.py)");

    check(XGBoosterCreate(nullptr, 0, &booster_), "creating model");
    int code = XGBoosterLoadModel(booster_, model_path.c_str());
    if (code != 0) {
        XGBoosterFree(booster_);
        booster_ = nullptr;
        check(code, "loading " + model_path);
    }
}

WinProbModel::~WinProbModel() {
    if (booster_) XGBoosterFree(booster_);
}

float WinProbModel::predict(const FeatureRow& row) const {
    // Wrap our one row in an XGBoost "DMatrix" (1 row x 11 columns). NAN = missing.
    DMatrixHandle dmatrix = nullptr;
    check(XGDMatrixCreateFromMat(row.data(), 1, kNumFeatures, NAN, &dmatrix), "making input");

    // type 0 = normal prediction (a probability for a binary:logistic model)
    const char* config =
        R"({"type": 0, "training": false, "iteration_begin": 0,
            "iteration_end": 0, "strict_shape": false})";
    const bst_ulong* shape = nullptr;
    bst_ulong dims = 0;
    const float* result = nullptr;
    int code = XGBoosterPredictFromDMatrix(booster_, dmatrix, config, &shape, &dims, &result);

    float prob = (code == 0) ? result[0] : NAN;  // copy before freeing the DMatrix
    XGDMatrixFree(dmatrix);
    check(code, "predicting");
    return prob;
}
