/*
 * Project 2: Content-Based Image Retrieval
 * Author:  Mayank Goud Polagoni
 * File:    feature.h
 *
 * Description:
 * Header file containing feature extraction and distance function prototypes
 * used for image retrieval (classic features + ResNet embeddings + face stats extension).
 */

#ifndef FEATURE_H
#define FEATURE_H

#include <opencv2/opencv.hpp>
#include <vector>

 // ================================================================
 // TASK 1: BASELINE (SSD)
 // Feature: 7x7 center patch (BGR values flattened)
 // Distance: SSD
 // ================================================================

 /*
  * baseline_feature
  * Description: Extracts a 7x7 patch at the image center (BGR flattened).
  * Returns: 0 on success, -1 on failure.
  */
int baseline_feature(const cv::Mat& src, std::vector<float>& feature);

/*
 * calculate_ssd
 * Description: Computes SSD distance between two equal-length vectors.
 * Returns: SSD value, or -1 if size mismatch.
 */
float calculate_ssd(const std::vector<float>& target, const std::vector<float>& candidate);

// ================================================================
// TASK 2: HISTOGRAM MATCHING (Color)
// Feature: whole-image RGB histogram (8x8x8 bins, normalized)
// Distance: histogram intersection distance (1 - intersection)
// ================================================================

/*
 * histogram_feature
 * Description: Computes normalized 8x8x8 RGB histogram for whole image.
 * Returns: 0 on success, -1 on failure.
 */
int histogram_feature(const cv::Mat& src, std::vector<float>& feature);

/*
 * histogram_distance
 * Description: Computes histogram intersection distance (1 - intersection).
 * Returns: distance, or -1 if size mismatch.
 */
float histogram_distance(const std::vector<float>& target, const std::vector<float>& candidate);

// ================================================================
// TASK 3: MULTI-HISTOGRAM MATCHING (Spatial Color)
// Feature: top-half histogram + bottom-half histogram (concatenated)
// Distance: average of two intersection distances
// ================================================================

/*
 * multi_histogram_feature
 * Description: Computes concatenated top-half + bottom-half RGB histograms.
 * Returns: 0 on success, -1 on failure.
 */
int multi_histogram_feature(const cv::Mat& src, std::vector<float>& feature);

/*
 * multi_histogram_distance
 * Description: Computes average intersection distance of top and bottom halves.
 * Returns: distance, or -1 if size mismatch.
 */
float multi_histogram_distance(const std::vector<float>& target, const std::vector<float>& candidate);

// ================================================================
// TASK 4: TEXTURE + COLOR
// Feature: whole-image color histogram + Sobel magnitude histogram
// Distance: 50% color intersection + 50% texture intersection
// ================================================================

/*
 * texture_color_feature
 * Description: Concatenates color histogram + Sobel magnitude histogram.
 * Returns: 0 on success, -1 on failure.
 */
int texture_color_feature(const cv::Mat& src, std::vector<float>& feature);

/*
 * texture_color_distance
 * Description: 50% color intersection distance + 50% texture intersection distance.
 * Returns: distance, or -1 if size mismatch.
 */
float texture_color_distance(const std::vector<float>& target, const std::vector<float>& candidate);

// ================================================================
// TASK 5: DNN EMBEDDINGS (ResNet CSV)
// Distance: cosine distance
// ================================================================

/*
 * cosine_distance
 * Description: Computes cosine distance (1 - cosine similarity).
 * Returns: distance, or -1 if size mismatch.
 */
float cosine_distance(const std::vector<float>& target, const std::vector<float>& candidate);

// ================================================================
// EXTENSION 1: FACE DETECTION MATCHING
// Feature: [count, mean_area, mean_cx, mean_cy, var_cx, var_cy]
// Distance: weighted L1 (strong penalty for count mismatch)
// ================================================================

/*
 * face_stats_feature
 * Description: Detects faces and computes simple statistics of detected face boxes.
 * Returns: 0 on success, -1 on failure.
 */
int face_stats_feature(const cv::Mat& src, std::vector<float>& feature);

/*
 * face_stats_distance
 * Description: Weighted L1 distance between two face-stats vectors.
 * Returns: distance, or -1 if size mismatch.
 */
float face_stats_distance(const std::vector<float>& a, const std::vector<float>& b);

#endif // FEATURE_H
