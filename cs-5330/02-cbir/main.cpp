/*
 * Project 2: Content-Based Image Retrieval
 * Author:  Mayank Goud Polagoni
 * File:    main.cpp
 *
 * Description:
 * Main driver for image retrieval. Supports classic features, ResNet CSV matching,
 * face-stats extension, and an interactive GUI mode (ResNet + histogram weights).
 */

#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <map>
#include <opencv2/opencv.hpp>
#include "feature.h"

namespace fs = std::filesystem;

// ================================================================
// Helper struct for sorting match results
// ================================================================
struct ImageMatch {
    std::string filename;
    float distance;
};

/*
 * compareMatches
 * Description: Sort helper: sorts by ascending distance.
 */
static bool compareMatches(const ImageMatch& a, const ImageMatch& b) {
    return a.distance < b.distance;
}

// ================================================================
// Load ResNet CSV: filename, f1, f2, ..., f512
// ================================================================

/*
 * load_resnet_csv
 * Description: Loads ResNet embeddings from a CSV file into a map keyed by filename.
 * Returns: map(filename -> embedding vector).
 */
static std::map<std::string, std::vector<float>> load_resnet_csv(const std::string& csvPath) {
    std::map<std::string, std::vector<float>> db;
    std::ifstream file(csvPath);
    if (!file.is_open()) return db;

    std::string line;
    while (std::getline(file, line)) {
        std::stringstream ss(line);
        std::string filename, seg;
        std::vector<float> feat;

        if (!std::getline(ss, filename, ',')) continue;
        while (std::getline(ss, seg, ',')) {
            try { feat.push_back(std::stof(seg)); }
            catch (...) { /* skip */ }
        }
        if (!feat.empty()) db[filename] = feat;
    }
    std::cout << "Loaded " << db.size() << " ResNet vectors from CSV.\n";
    return db;
}

/*
 * is_image_file
 * Description: Returns true if filename contains .jpg or .png (simple filter).
 */
static bool is_image_file(const std::string& path) {
    return (path.find(".jpg") != std::string::npos) || (path.find(".png") != std::string::npos);
}

// ================================================================
// GUI ADDITIONS 
// ================================================================
struct DBItem {
    std::string filename;
    std::string fullPath;
    std::vector<float> hist;
    std::vector<float> resnet;
    bool hasHist = false;
    bool hasResnet = false;
};

/*
 * resize_keep_aspect
 * Description: Simple resize helper used for GUI display.
 */
static cv::Mat resize_keep_aspect(const cv::Mat& src, int w, int h) {
    if (src.empty()) return cv::Mat();
    cv::Mat dst;
    cv::resize(src, dst, cv::Size(w, h));
    return dst;
}

/*
 * make_grid
 * Description: Creates a grid image showing target + top-N results with labels.
 */
static cv::Mat make_grid(const cv::Mat& target,
    const std::vector<std::string>& imgPaths,
    const std::vector<std::string>& labels,
    int cols = 4, int cellW = 320, int cellH = 220)
{
    const int N = (int)imgPaths.size();
    const int rows = (N + cols - 1) / cols;

    cv::Mat canvas(cellH * (rows + 1), cellW * cols, CV_8UC3, cv::Scalar(30, 30, 30));

    // Target cell at (0,0)
    {
        cv::Mat t = resize_keep_aspect(target, cellW, cellH);
        if (!t.empty()) t.copyTo(canvas(cv::Rect(0, 0, cellW, cellH)));
        cv::putText(canvas, "TARGET", cv::Point(10, 25), cv::FONT_HERSHEY_SIMPLEX, 0.8,
            cv::Scalar(0, 255, 0), 2);
    }

    for (int i = 0; i < N; i++) {
        const int r = (i / cols) + 1;
        const int c = (i % cols);

        cv::Mat img = cv::imread(imgPaths[i]);
        if (img.empty()) continue;

        cv::Mat resized = resize_keep_aspect(img, cellW, cellH);
        if (!resized.empty()) {
            resized.copyTo(canvas(cv::Rect(c * cellW, r * cellH, cellW, cellH)));
        }

        if (i < (int)labels.size()) {
            cv::putText(canvas, labels[i], cv::Point(c * cellW + 10, r * cellH + 25),
                cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(255, 255, 255), 2);
        }
    }
    return canvas;
}

/*
 * compute_gui_matches
 * Description: Computes combined distance (ResNet + histogram) for GUI mode.
 */
static void compute_gui_matches(const std::vector<DBItem>& db,
    const std::vector<float>& targetRes,
    const std::vector<float>& targetHist,
    int wRes, // 0..100
    std::vector<ImageMatch>& outMatches)
{
    outMatches.clear();
    const float a = wRes / 100.0f;
    const float b = 1.0f - a;

    for (const auto& item : db) {
        if (!item.hasResnet || !item.hasHist) continue;

        const float d_res = cosine_distance(targetRes, item.resnet);
        const float d_col = histogram_distance(targetHist, item.hist);

        const float d = a * d_res + b * d_col;
        outMatches.push_back({ item.filename, d });
    }
    std::sort(outMatches.begin(), outMatches.end(), compareMatches);
}

// Trackbar callback needs globals/static storage
static int g_wRes = 70;          // ResNet weight in %
static int g_lastWRes = -1;      // last value to avoid recompute spam

/*
 * main
 * Description: Runs image retrieval for the requested method and prints top-N matches.
 */
int main(int argc, char* argv[]) {
    if (argc < 5) {
        std::cout << "Usage: " << argv[0] << " <target_image> <directory> <N> <method>\n";
        std::cout << "Methods: baseline, histogram, multi, texture, resnet, custom, faces, gui\n";
        return -1;
    }

    const std::string targetFullPath = argv[1];
    const std::string dirPath = argv[2];
    const int N = std::stoi(argv[3]);
    const std::string method = argv[4];

    const std::string targetFilename = fs::path(targetFullPath).filename().string();

    // ------------------------------------------------------------
    // Load CSV embeddings only when needed
    // ------------------------------------------------------------
    std::map<std::string, std::vector<float>> resnetDB;
    const bool needsCSV = (method == "resnet" || method == "custom" || method == "faces" || method == "gui");
    if (needsCSV) {
        resnetDB = load_resnet_csv("ResNet18_olym.csv");
        if (resnetDB.empty()) {
            std::cerr << "Error: could not load ResNet18_olym.csv\n";
            return -1;
        }
    }

    // ------------------------------------------------------------
    // Load target image (resnet uses CSV only)
    // ------------------------------------------------------------
    cv::Mat targetImg;
    if (method != "resnet") {
        targetImg = cv::imread(targetFullPath);
        if (targetImg.empty()) {
            std::cerr << "Error: could not read target image.\n";
            return -1;
        }
    }

    // ------------------------------------------------------------
    // Compute target feature(s)
    // ------------------------------------------------------------
    std::vector<float> targetFeat;     // used for baseline/histogram and resnet
    std::vector<float> targetHist;     // used for custom/gui
    std::vector<float> targetMulti;    // used for multi
    std::vector<float> targetTexture;  // used for texture

    // Face extension target feature
    std::vector<float> targetFaceStats;

    // ============================================================
    // TASK 1 7: Existing methods 
    // ============================================================
    if (method == "baseline") {
        baseline_feature(targetImg, targetFeat);
    }
    else if (method == "histogram") {
        histogram_feature(targetImg, targetFeat);
    }
    else if (method == "multi") {
        multi_histogram_feature(targetImg, targetMulti);
    }
    else if (method == "texture") {
        texture_color_feature(targetImg, targetTexture);
    }
    else if (method == "resnet") {
        if (!resnetDB.count(targetFilename)) {
            std::cerr << "Error: target not in CSV: " << targetFilename << "\n";
            return -1;
        }
        targetFeat = resnetDB[targetFilename];
    }
    else if (method == "custom") {
        // Task 7: ResNet + color histogram
        if (!resnetDB.count(targetFilename)) {
            std::cerr << "Error: target not in CSV: " << targetFilename << "\n";
            return -1;
        }
        targetFeat = resnetDB[targetFilename];
        histogram_feature(targetImg, targetHist);
    }

    // ============================================================
    // EXTENSION 1: Face-based matching
    // - Requires a face in target, otherwise the metric is not meaningful
    // ============================================================
    else if (method == "faces") {
        if (!resnetDB.count(targetFilename)) {
            std::cerr << "Error: target not in CSV: " << targetFilename << "\n";
            return -1;
        }
        targetFeat = resnetDB[targetFilename];

        if (face_stats_feature(targetImg, targetFaceStats) != 0 || targetFaceStats.empty()) {
            std::cerr << "Error: face detection failed. Make sure Haar cascade is available.\n";
            return -1;
        }
        if (targetFaceStats[0] < 1.0f) {
            std::cerr << "Error: target image has no detected face; 'faces' requires a face in the target.\n";
            return -1;
        }
    }

    // ============================================================
    // GUI MODE: ResNet + color histogram with interactive weights
    // ============================================================
    else if (method == "gui") {
        if (!resnetDB.count(targetFilename)) {
            std::cerr << "Error: target not in CSV: " << targetFilename << "\n";
            return -1;
        }
        // targetFeat holds the target ResNet embedding in GUI mode too
        targetFeat = resnetDB[targetFilename];
        histogram_feature(targetImg, targetHist);

        // Build DB cache once
        std::vector<DBItem> db;
        db.reserve(5000);

        std::cout << "Building GUI cache...\n";
        for (const auto& entry : fs::directory_iterator(dirPath)) {
            const std::string filename = entry.path().filename().string();
            const std::string fullPath = entry.path().string();
            if (!is_image_file(fullPath)) continue;

            DBItem item;
            item.filename = filename;
            item.fullPath = fullPath;

            // ResNet from CSV
            if (resnetDB.count(filename)) {
                item.resnet = resnetDB[filename];
                item.hasResnet = true;
            }

            // Histogram from image (cached once)
            cv::Mat img = cv::imread(fullPath);
            if (!img.empty()) {
                if (histogram_feature(img, item.hist) == 0) {
                    item.hasHist = true;
                }
            }

            db.push_back(std::move(item));
        }
        std::cout << "GUI cache ready: " << db.size() << " items scanned.\n";

        // GUI Window + Trackbar
        cv::namedWindow("Image Retrieval GUI", cv::WINDOW_NORMAL);
        cv::resizeWindow("Image Retrieval GUI", 1280, 720);
        cv::createTrackbar("ResNet weight (%)", "Image Retrieval GUI", &g_wRes, 100);

        // Loop
        while (true) {
            if (g_wRes != g_lastWRes) {
                g_lastWRes = g_wRes;

                std::vector<ImageMatch> matches;
                compute_gui_matches(db, targetFeat, targetHist, g_wRes, matches);

                const int showN = std::min(N, (int)matches.size());
                std::vector<std::string> paths;
                std::vector<std::string> labels;
                paths.reserve(showN);
                labels.reserve(showN);

                for (int i = 0; i < showN; i++) {
                    const std::string p = (fs::path(dirPath) / matches[i].filename).string();
                    paths.push_back(p);
                    labels.push_back(matches[i].filename + "  d=" + cv::format("%.3f", matches[i].distance));
                }

                cv::Mat grid = make_grid(targetImg, paths, labels, 4, 320, 220);

                // Show weights info
                const int wCol = 100 - g_wRes;
                cv::putText(grid,
                    "Weights: ResNet=" + std::to_string(g_wRes) + "%  Color=" + std::to_string(wCol) + "%",
                    cv::Point(10, grid.rows - 10),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 255), 2);

                cv::imshow("Image Retrieval GUI", grid);
            }

            const int key = cv::waitKey(30);
            if (key == 27 || key == 'q') break; // ESC or q
        }

        return 0;
    }

    else {
        std::cerr << "Unknown method: " << method << "\n";
        return -1;
    }

    // ------------------------------------------------------------
    // Process database
    // ------------------------------------------------------------
    std::vector<ImageMatch> matches;
    std::cout << "Processing database (" << method << ")...\n";

    for (const auto& entry : fs::directory_iterator(dirPath)) {
        const std::string filename = entry.path().filename().string();
        const std::string fullPath = entry.path().string();

        if (!is_image_file(fullPath)) continue;

        float dist = 0.0f;
        bool valid = false;

        // ============================================================
        // TASK 5: ResNet-only matching (CSV only)
        // ============================================================
        if (method == "resnet") {
            if (resnetDB.count(filename)) {
                dist = cosine_distance(targetFeat, resnetDB[filename]);
                valid = true;
            }
        }

        // ============================================================
        // TASK 7: custom matching (ResNet + color histogram)
        // ============================================================
        else if (method == "custom") {
            if (resnetDB.count(filename)) {
                const float d_res = cosine_distance(targetFeat, resnetDB[filename]);

                cv::Mat dbImg = cv::imread(fullPath);
                if (!dbImg.empty()) {
                    std::vector<float> dbHist;
                    histogram_feature(dbImg, dbHist);
                    const float d_col = histogram_distance(targetHist, dbHist);

                    dist = 0.6f * d_res + 0.4f * d_col;
                    valid = true;
                }
            }
        }

        // ============================================================
        // EXTENSION 1: faces (ResNet + face-stats)
        // Gate: candidate must have at least 1 detected face
        // ============================================================
        else if (method == "faces") {
            if (resnetDB.count(filename)) {
                cv::Mat dbImg = cv::imread(fullPath);
                if (!dbImg.empty()) {
                    std::vector<float> dbFace;
                    if (face_stats_feature(dbImg, dbFace) != 0 || dbFace.empty()) {
                        valid = false;
                    }
                    else {
                        if (dbFace[0] < 1.0f) {
                            valid = false;
                        }
                        else {
                            const float d_res = cosine_distance(targetFeat, resnetDB[filename]);
                            const float d_fac = face_stats_distance(targetFaceStats, dbFace);

                            dist = 0.70f * d_res + 0.30f * d_fac;
                            valid = true;
                        }
                    }
                }
            }
        }

        // ============================================================
        // TASK 1 4: Classic feature matching (image-based)
        // ============================================================
        else {
            cv::Mat dbImg = cv::imread(fullPath);
            if (!dbImg.empty()) {
                std::vector<float> dbFeat;

                if (method == "baseline") {
                    if (baseline_feature(dbImg, dbFeat) == 0) {
                        dist = calculate_ssd(targetFeat, dbFeat);
                        valid = true;
                    }
                }
                else if (method == "histogram") {
                    if (histogram_feature(dbImg, dbFeat) == 0) {
                        dist = histogram_distance(targetFeat, dbFeat);
                        valid = true;
                    }
                }
                else if (method == "multi") {
                    if (multi_histogram_feature(dbImg, dbFeat) == 0) {
                        dist = multi_histogram_distance(targetMulti, dbFeat);
                        valid = true;
                    }
                }
                else if (method == "texture") {
                    if (texture_color_feature(dbImg, dbFeat) == 0) {
                        dist = texture_color_distance(targetTexture, dbFeat);
                        valid = true;
                    }
                }
            }
        }

        if (valid) matches.push_back({ filename, dist });
    }

    // ------------------------------------------------------------
    // Output
    // ------------------------------------------------------------
    std::sort(matches.begin(), matches.end(), compareMatches);

    std::cout << "\nTop " << N << " matches for " << targetFilename << " (" << method << "):\n";
    const int outN = std::min(N, (int)matches.size());
    for (int i = 0; i < outN; i++) {
        std::cout << (i + 1) << ". " << matches[i].filename
            << " (Distance: " << matches[i].distance << ")\n";
    }

    return 0;
}
