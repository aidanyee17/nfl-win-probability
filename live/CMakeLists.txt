# CMake reads this file and writes the build instructions for your compiler.
cmake_minimum_required(VERSION 3.20)
project(nfl_live_wp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# The three libraries we use. "REQUIRED" = stop with an error if one is missing.
find_package(CURL REQUIRED)             # web requests (ships with macOS)
find_package(nlohmann_json 3.11 REQUIRED)  # JSON parsing (brew install nlohmann-json)
find_package(xgboost REQUIRED)          # the model (brew install xgboost)

add_executable(wp_tracker
  src/main.cpp
  src/espn.cpp
  src/features.cpp
  src/model.cpp
)

target_link_libraries(wp_tracker PRIVATE
  CURL::libcurl
  nlohmann_json::nlohmann_json
  xgboost::xgboost
)

# Bake in where the trained model lives (the repo's models/ folder),
# so you can run the program from anywhere. Override with --model-dir.
target_compile_definitions(wp_tracker PRIVATE
  MODELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../models"
)

target_compile_options(wp_tracker PRIVATE -Wall -Wextra)
