/*
 * Project 3: Real-time 2-D Object Recognition
 * Author:  Mayank Goud Polagoni
 * File:    features.h
 *
 * Description:
 * Header file for region segmentation, geometric feature extraction,
 * deep learning CNN embeddings, and object classification functions.
 */

#ifndef FEATURES_H
#define FEATURES_H

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <vector>
#include <string>
#include "database.h"

// ==========================================
// TASK 3: Segment the image into regions
// ==========================================
int findAndColorComponents(const cv::Mat& clean_binary, cv::Mat& color_output, cv::Mat& stats, cv::Mat& centroids);

// ==========================================
// TASK 4 & 9 & EXTENSION 2: Compute Features
// ==========================================
void computeAndDrawFeatures(const cv::Mat& clean_binary, const cv::Mat& original_image, cv::Mat& feature_output,
    std::vector<double>& largest_object_features,
    const std::vector<ObjectRecord>& db = {},
    const std::vector<double>& std_devs = {},
    cv::dnn::Net* net = nullptr,
    bool use_cnn = false,
    bool use_hu_moments = false);

// ==========================================
// TASK 6: Classify new images (Baseline Math)
// ==========================================
void calculateStandardDeviations(const std::vector<ObjectRecord>& db, std::vector<double>& std_devs);
std::string classifyFeatureVector(const std::vector<double>& unknown_features,
    const std::vector<ObjectRecord>& db,
    const std::vector<double>& std_devs);

// ==========================================
// TASK 9: One-shot classification (CNN Math)
// ==========================================
std::string classifyFeatureVectorSSD(const std::vector<double>& unknown_features,
    const std::vector<ObjectRecord>& db);

#endif // FEATURES_H