/*
 * Project 2: Content-Based Image Retrieval
 * Author:  Mayank Goud Polagoni
 * File:    feature.cpp
 *
 * Description:
 * Implementation of feature extraction and distance functions for CBIR.
 * Includes classic features (baseline SSD, histograms, texture+color),
 * ResNet cosine distance, and a face-stats extension.
 */

#include "feature.h"
#include <cmath>
#include <algorithm>
#include <iostream>

 // ================================================================
 // INTERNAL HELPERS
 // ================================================================

 /*
  * compute_histogram_for_region
  * Description: Builds a normalized 8x8x8 RGB histogram over a row range [startRow, endRow).
  * Returns: 0 on success, -1 on failure.
  */
static int compute_histogram_for_region(const cv::Mat& src,
    std::vector<float>& feature,
    int startRow, int endRow) {
    const int BINS = 8;
    const int HIST_SIZE = BINS * BINS * BINS;
    feature.assign(HIST_SIZE, 0.0f);

    if (src.empty()) return -1;
    startRow = std::max(0, startRow);
    endRow = std::min(src.rows, endRow);
    if (startRow >= endRow) return -1;

    for (int y = startRow; y < endRow; y++) {
        for (int x = 0; x < src.cols; x++) {
            const cv::Vec3b pixel = src.at<cv::Vec3b>(y, x);
            const int b = pixel[0] / 32;
            const int g = pixel[1] / 32;
            const int r = pixel[2] / 32;
            const int idx = (r * BINS * BINS) + (g * BINS) + b;
            feature[idx] += 1.0f;
        }
    }

    // Normalize
    const float total_pixels = (float)((endRow - startRow) * src.cols);
    if (total_pixels > 0) {
        for (float& v : feature) v /= total_pixels;
    }
    return 0;
}

/*
 * compute_texture_histogram
 * Description: Computes a normalized Sobel magnitude histogram (8 bins).
 * Returns: 0 on success, -1 on failure.
 */
static int compute_texture_histogram(const cv::Mat& src, std::vector<float>& feature) {
    if (src.empty()) return -1;

    cv::Mat gray;
    cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);

    cv::Mat sobelX, sobelY;
    cv::Sobel(gray, sobelX, CV_32F, 1, 0);
    cv::Sobel(gray, sobelY, CV_32F, 0, 1);

    cv::Mat mag;
    cv::magnitude(sobelX, sobelY, mag);

    const int BINS = 8;
    feature.assign(BINS, 0.0f);

    for (int y = 0; y < mag.rows; y++) {
        for (int x = 0; x < mag.cols; x++) {
            const float v = mag.at<float>(y, x);
            int bin = (int)(v / 32.0f);
            if (bin < 0) bin = 0;
            if (bin >= BINS) bin = BINS - 1;
            feature[bin] += 1.0f;
        }
    }

    const float total = (float)(src.rows * src.cols);
    if (total > 0) {
        for (float& v : feature) v /= total;
    }
    return 0;
}

// ================================================================
// TASK 1: BASELINE (SSD)
// ================================================================

/*
 * baseline_feature
 * Description: Extracts 7x7 center patch (BGR flattened).
 * Returns: 0 on success, -1 on failure.
 */
int baseline_feature(const cv::Mat& src, std::vector<float>& feature) {
    feature.clear();
    if (src.empty()) return -1;

    const int cx = src.cols / 2;
    const int cy = src.rows / 2;
    const int half = 3;  // 7x7 patch

    if (cx - half < 0 || cx + half >= src.cols || cy - half < 0 || cy + half >= src.rows) {
        return -1;
    }

    for (int y = cy - half; y <= cy + half; y++) {
        for (int x = cx - half; x <= cx + half; x++) {
            const cv::Vec3b p = src.at<cv::Vec3b>(y, x);
            feature.push_back((float)p[0]);
            feature.push_back((float)p[1]);
            feature.push_back((float)p[2]);
        }
    }
    return 0;
}

/*
 * calculate_ssd
 * Description: Computes SSD distance between two equal-length vectors.
 * Returns: SSD, or -1 if size mismatch.
 */
float calculate_ssd(const std::vector<float>& target, const std::vector<float>& candidate) {
    if (target.size() != candidate.size()) return -1.0f;
    float ssd = 0.0f;
    for (size_t i = 0; i < target.size(); i++) {
        const float d = target[i] - candidate[i];
        ssd += d * d;
    }
    return ssd;
}

// ================================================================
// TASK 2: HISTOGRAM MATCHING
// ================================================================

/*
 * histogram_feature
 * Description: Computes normalized RGB histogram for the full image.
 * Returns: 0 on success, -1 on failure.
 */
int histogram_feature(const cv::Mat& src, std::vector<float>& feature) {
    return compute_histogram_for_region(src, feature, 0, src.rows);
}

/*
 * histogram_distance
 * Description: Histogram intersection distance = 1 - sum(min(a[i], b[i])).
 * Returns: distance, or -1 if size mismatch.
 */
float histogram_distance(const std::vector<float>& target, const std::vector<float>& candidate) {
    if (target.size() != candidate.size()) return -1.0f;
    float inter = 0.0f;
    for (size_t i = 0; i < target.size(); i++) {
        inter += std::min(target[i], candidate[i]);
    }
    return 1.0f - inter;
}

// ================================================================
// TASK 3: MULTI-HISTOGRAM
// ================================================================

/*
 * multi_histogram_feature
 * Description: Computes top-half + bottom-half histograms and concatenates them.
 * Returns: 0 on success, -1 on failure.
 */
int multi_histogram_feature(const cv::Mat& src, std::vector<float>& feature) {
    feature.clear();
    if (src.empty()) return -1;

    std::vector<float> topHist, bottomHist;
    if (compute_histogram_for_region(src, topHist, 0, src.rows / 2) != 0) return -1;
    if (compute_histogram_for_region(src, bottomHist, src.rows / 2, src.rows) != 0) return -1;

    feature.insert(feature.end(), topHist.begin(), topHist.end());
    feature.insert(feature.end(), bottomHist.begin(), bottomHist.end());
    return 0;
}

/*
 * multi_histogram_distance
 * Description: Average of top and bottom intersection distances.
 * Returns: distance, or -1 if size mismatch.
 */
float multi_histogram_distance(const std::vector<float>& target, const std::vector<float>& candidate) {
    if (target.size() != candidate.size()) return -1.0f;
    const int half = (int)target.size() / 2;

    float interTop = 0.0f, interBot = 0.0f;
    for (int i = 0; i < half; i++) interTop += std::min(target[i], candidate[i]);
    for (int i = half; i < (int)target.size(); i++) interBot += std::min(target[i], candidate[i]);

    return 0.5f * (1.0f - interTop) + 0.5f * (1.0f - interBot);
}

// ================================================================
// TASK 4: TEXTURE + COLOR
// ================================================================

/*
 * texture_color_feature
 * Description: Concatenates whole-image RGB histogram and Sobel magnitude histogram.
 * Returns: 0 on success, -1 on failure.
 */
int texture_color_feature(const cv::Mat& src, std::vector<float>& feature) {
    feature.clear();
    if (src.empty()) return -1;

    std::vector<float> colorHist, textureHist;
    if (compute_histogram_for_region(src, colorHist, 0, src.rows) != 0) return -1;
    if (compute_texture_histogram(src, textureHist) != 0) return -1;

    feature.insert(feature.end(), colorHist.begin(), colorHist.end());
    feature.insert(feature.end(), textureHist.begin(), textureHist.end());
    return 0;
}

/*
 * texture_color_distance
 * Description: 50% color intersection distance + 50% texture intersection distance.
 * Returns: distance, or -1 if size mismatch.
 */
float texture_color_distance(const std::vector<float>& target, const std::vector<float>& candidate) {
    if (target.size() != candidate.size()) return -1.0f;

    const int colorBins = 512;
    float interColor = 0.0f, interTex = 0.0f;

    for (int i = 0; i < colorBins; i++) interColor += std::min(target[i], candidate[i]);
    for (int i = colorBins; i < (int)target.size(); i++) interTex += std::min(target[i], candidate[i]);

    return 0.5f * (1.0f - interColor) + 0.5f * (1.0f - interTex);
}

// ================================================================
// TASK 5: COSINE DISTANCE (ResNet CSV embeddings)
// ================================================================

/*
 * cosine_distance
 * Description: Cosine distance = 1 - (a·b / (||a|| ||b||)).
 * Returns: distance, or -1 if size mismatch.
 */
float cosine_distance(const std::vector<float>& target, const std::vector<float>& candidate) {
    if (target.size() != candidate.size()) return -1.0f;

    float dot = 0.0f;
    float na = 0.0f, nb = 0.0f;

    for (size_t i = 0; i < target.size(); i++) {
        dot += target[i] * candidate[i];
        na += target[i] * target[i];
        nb += candidate[i] * candidate[i];
    }

    if (na == 0.0f || nb == 0.0f) return 1.0f;
    return 1.0f - (dot / (std::sqrt(na) * std::sqrt(nb)));
}

// ================================================================
// EXTENSION 1: FACE DETECTION MATCHING
// ================================================================

/*
 * get_face_cascade
 * Description: Loads Haar cascade once and caches it.
 * Returns: true if cascade loaded successfully.
 */
static bool get_face_cascade(cv::CascadeClassifier& cascade) {
    static bool loaded = false;
    static cv::CascadeClassifier cached;

    if (loaded) {
        cascade = cached;
        return !cascade.empty();
    }

    cv::CascadeClassifier c;
    if (c.load("haarcascade_frontalface_alt2.xml")) {
        cached = c;
        loaded = true;
        cascade = cached;
        return true;
    }

    loaded = true;
    cascade = cached;
    return false;
}

/*
 * face_stats_feature
 * Description: Detects faces and computes [count, mean_area, mean_cx, mean_cy, var_cx, var_cy].
 * Returns: 0 on success, -1 on failure.
 */
int face_stats_feature(const cv::Mat& src, std::vector<float>& feature) {
    feature.assign(6, 0.0f);
    if (src.empty()) return -1;

    cv::CascadeClassifier faceCascade;
    if (!get_face_cascade(faceCascade)) {
        std::cerr << "Face cascade not found. Put haarcascade_frontalface_alt2.xml next to the exe.\n";
        return -1;
    }

    cv::Mat gray;
    cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    cv::equalizeHist(gray, gray);

    std::vector<cv::Rect> faces;
    faceCascade.detectMultiScale(gray, faces, 1.1, 3, 0, cv::Size(30, 30));

    const int W = src.cols;
    const int H = src.rows;
    const float imgArea = (float)(W * H);

    feature[0] = (float)faces.size(); // count

    if (faces.empty()) {
        return 0;
    }

    float meanArea = 0.0f;
    float meanCx = 0.0f, meanCy = 0.0f;

    for (const auto& r : faces) {
        const float a = (float)(r.width * r.height) / std::max(1.0f, imgArea);
        const float cx = ((float)r.x + 0.5f * (float)r.width) / (float)W;
        const float cy = ((float)r.y + 0.5f * (float)r.height) / (float)H;
        meanArea += a;
        meanCx += cx;
        meanCy += cy;
    }

    const float count = (float)faces.size();
    meanArea /= count;
    meanCx /= count;
    meanCy /= count;

    float varCx = 0.0f, varCy = 0.0f;
    for (const auto& r : faces) {
        const float cx = ((float)r.x + 0.5f * (float)r.width) / (float)W;
        const float cy = ((float)r.y + 0.5f * (float)r.height) / (float)H;
        const float dx = cx - meanCx;
        const float dy = cy - meanCy;
        varCx += dx * dx;
        varCy += dy * dy;
    }
    varCx /= count;
    varCy /= count;

    feature[1] = meanArea;
    feature[2] = meanCx;
    feature[3] = meanCy;
    feature[4] = varCx;
    feature[5] = varCy;

    return 0;
}

/*
 * face_stats_distance
 * Description: Weighted L1 with strong penalty on face-count mismatch.
 * Returns: distance, or -1 on invalid input.
 */
float face_stats_distance(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != 6 || b.size() != 6) return -1.0f;

    const float dc = std::fabs(a[0] - b[0]); // count mismatch
    float rest = 0.0f;
    for (int i = 1; i < 6; i++) rest += std::fabs(a[i] - b[i]);

    return 3.0f * dc + rest;
}
