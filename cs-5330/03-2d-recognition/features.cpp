/*
 * Project 3: Real-time 2-D Object Recognition
 * Author:  Mayank Goud Polagoni
 * File:    features.cpp
 *
 * Description:
 * Implementation of feature extraction (spatial/central moments, Hu Moments)
 * and classification logic (Scaled Euclidean Distance, Nearest-Neighbor).
 * Also includes deep learning CNN embedding extraction using ResNet18 and SSD.
 */

#define _USE_MATH_DEFINES
#include "features.h"
#include <iostream>
#include <algorithm>
#include <cmath>

using namespace cv;
using namespace std;

// ==========================================
// TASK 9: ONE-SHOT CLASSIFICATION UTILITIES
// ==========================================
// Pushes the pre-processed ROI through the ResNet18 CNN to extract a 512-dimensional embedding vector.
int getEmbedding(cv::Mat& src, cv::Mat& embedding, cv::dnn::Net& net, int debug) {
    const int ORNet_size = 224;
    cv::Mat blob;
    cv::Mat resized;

    // Resize to network's expected input size (224x224)
    cv::resize(src, resized, cv::Size(ORNet_size, ORNet_size));

    // Create a 4D blob from the image, scaling pixel values and subtracting mean values
    cv::dnn::blobFromImage(resized, blob, (1.0 / 255.0) * (1 / 0.226), cv::Size(ORNet_size, ORNet_size), cv::Scalar(124, 116, 104), true, false, CV_32F);

    // Pass the blob through the network and extract the layer just before the final classification
    net.setInput(blob);
    embedding = net.forward("onnx_node!resnetv22_flatten0_reshape0");
    if (debug) std::cout << embedding << std::endl;
    return(0);
}

// Prepares the region of interest (ROI) for the CNN by rotating the image so the object is axis-aligned,
// then crops the object using its oriented bounding box.
void prepEmbeddingImage(cv::Mat& frame, cv::Mat& embimage, int cx, int cy, float theta, float minE1, float maxE1, float minE2, float maxE2, int debug) {
    cv::Mat rotatedImage;

    // Create rotation matrix around the object's centroid by -theta
    cv::Mat M = cv::getRotationMatrix2D(cv::Point2f(cx, cy), -theta * 180 / M_PI, 1.0);

    // Pad the image bounds to ensure corners aren't clipped during rotation
    int largest = frame.cols > frame.rows ? frame.cols : frame.rows;
    largest = (int)(1.414 * largest);
    cv::warpAffine(frame, rotatedImage, M, cv::Size(largest, largest));

    // Calculate the crop boundaries based on the projected Oriented Bounding Box
    int left = cx + (int)minE1;
    int top = cy - (int)maxE2;
    int width = (int)maxE1 - (int)minE1;
    int height = (int)maxE2 - (int)minE2;

    // Safety checks to prevent out-of-bounds cropping
    if (left < 0) { width += left; left = 0; }
    if (top < 0) { height += top; top = 0; }
    if (left + width >= rotatedImage.cols) { width = (rotatedImage.cols - 1) - left; }
    if (top + height >= rotatedImage.rows) { height = (rotatedImage.rows - 1) - top; }

    // Extract the final ROI
    cv::Rect objroi(left, top, width, height);
    cv::rectangle(rotatedImage, cv::Point2d(objroi.x, objroi.y), cv::Point2d(objroi.x + objroi.width, objroi.y + objroi.height), 200, 4);

    cv::Mat extractedImage(rotatedImage, objroi);
    extractedImage.copyTo(embimage);
    return;
}

// ==========================================
// TASK 3: Segment the image into regions
// ==========================================
struct Region { int original_id; int area; };
// Custom comparator to sort regions descending by area (used for anti-flickering)
bool compareRegions(const Region& a, const Region& b) { return a.area > b.area; }

// Runs connected components analysis, filters out bad regions, and applies a stable color palette.
int findAndColorComponents(const Mat& clean_binary, Mat& color_output, Mat& stats, Mat& centroids) {
    Mat labels;
    int num_labels = connectedComponentsWithStats(clean_binary, labels, stats, centroids, 8, CV_32S);

    vector<Region> valid_regions;
    int min_area = 500;

    // Filter regions based on size and border-touching criteria
    for (int i = 1; i < num_labels; i++) {
        int area = stats.at<int>(i, CC_STAT_AREA);
        int x = stats.at<int>(i, CC_STAT_LEFT);
        int y = stats.at<int>(i, CC_STAT_TOP);
        int w = stats.at<int>(i, CC_STAT_WIDTH);
        int h = stats.at<int>(i, CC_STAT_HEIGHT);

        if (area < min_area) continue; // Ignore tiny noise regions

        // Ignore regions touching the image borders (incomplete objects)
        if (x <= 0 || y <= 0 || (x + w) >= clean_binary.cols - 1 || (y + h) >= clean_binary.rows - 1) continue;

        valid_regions.push_back({ i, area });
    }

    // Sort valid regions by size. This ensures the largest object always gets ID 1, 
    // preventing colors from flickering rapidly between frames.
    sort(valid_regions.begin(), valid_regions.end(), compareRegions);

    vector<Vec3b> palette = {
        Vec3b(0, 0, 0),       Vec3b(0, 255, 0),     Vec3b(255, 0, 0),
        Vec3b(0, 0, 255),     Vec3b(0, 255, 255),   Vec3b(255, 0, 255),
        Vec3b(255, 255, 0)
    };

    // Map original random IDs to our new size-sorted IDs
    vector<int> label_map(num_labels, 0);
    for (size_t i = 0; i < valid_regions.size(); i++) label_map[valid_regions[i].original_id] = i + 1;

    // Apply the fixed color palette to the output matrix
    color_output = Mat::zeros(clean_binary.size(), CV_8UC3);
    for (int y = 0; y < labels.rows; y++) {
        for (int x = 0; x < labels.cols; x++) {
            int old_label = labels.at<int>(y, x);
            int new_label = label_map[old_label];
            if (new_label > 0) {
                int color_index = (new_label - 1) % (palette.size() - 1) + 1;
                color_output.at<Vec3b>(y, x) = palette[color_index];
            }
        }
    }
    return valid_regions.size();
}

// ==========================================
// TASK 6: Classify new images (Baseline Math)
// ==========================================
// Calculates the standard deviation for each feature across the entire database to normalize distances.
void calculateStandardDeviations(const vector<ObjectRecord>& db, vector<double>& std_devs) {
    if (db.empty()) return;
    int num_features = db[0].features.size();
    std_devs.assign(num_features, 1.0);

    for (int i = 0; i < num_features; i++) {
        // Compute Mean
        double sum = 0.0;
        for (const auto& rec : db) sum += rec.features[i];
        double mean = sum / db.size();

        // Compute Variance (Sum of squared differences from the mean / N)
        double variance_sum = 0.0;
        for (const auto& rec : db) {
            variance_sum += pow(rec.features[i] - mean, 2);
        }
        double variance = variance_sum / db.size();

        // Protect against zero variance (divide by zero errors)
        if (variance > 0.000001) std_devs[i] = sqrt(variance);
    }
}

// Nearest-Neighbor classification using Scaled Euclidean Distance.
string classifyFeatureVector(const vector<double>& unknown_features, const vector<ObjectRecord>& db, const vector<double>& std_devs) {
    if (db.empty() || unknown_features.size() != std_devs.size()) return "Unknown";

    double min_dist = 1e9;
    string best_label = "Unknown";

    // Ext 2: Dynamic threshold. If it has 9 features (Hu Moments), scale the threshold up.
    double UNKNOWN_THRESHOLD = (unknown_features.size() > 2) ? 3.0 : 0.5;

    for (const auto& rec : db) {
        double dist_sq = 0.0;
        for (size_t i = 0; i < unknown_features.size(); i++) {
            double diff = unknown_features[i] - rec.features[i];

            // Scale the difference by the standard deviation of that specific feature column
            double scaled_diff = diff / std_devs[i];
            dist_sq += scaled_diff * scaled_diff; // Scaled Euclidean Distance
        }
        double dist = sqrt(dist_sq);

        if (dist < min_dist) {
            min_dist = dist;
            best_label = rec.label;
        }
    }

    // EXTENSION 1: If the closest match is still too far away, reject it as "Unknown"
    if (min_dist > UNKNOWN_THRESHOLD) return "Unknown";
    return best_label;
}

// ==========================================
// TASK 9: Classify new images (CNN Math)
// ==========================================
// Classifies high-dimensional CNN embeddings using Sum-Squared Difference (SSD).
// No standard deviation scaling is used here because it is a One-Shot classifier.
string classifyFeatureVectorSSD(const vector<double>& unknown_features, const vector<ObjectRecord>& db) {
    if (db.empty() || unknown_features.empty()) return "Unknown";

    double min_dist = 1e9;
    string best_label = "Unknown";

    for (const auto& rec : db) {
        if (unknown_features.size() != rec.features.size()) continue;

        double dist_sq = 0.0;
        for (size_t i = 0; i < unknown_features.size(); i++) {
            double diff = unknown_features[i] - rec.features[i];
            dist_sq += diff * diff; // Sum-Squared Difference (SSD)
        }

        if (dist_sq < min_dist) {
            min_dist = dist_sq;
            best_label = rec.label;
        }
    }
    return best_label;
}

// ==========================================
// FEATURE EXTRACTION (All Modes)
// ==========================================
// Master function that computes math features (Moments, Hu, CNN) and renders visual overlays.
void computeAndDrawFeatures(const Mat& clean_binary, const Mat& original_image, Mat& feature_output, vector<double>& largest_object_features, const vector<ObjectRecord>& db, const vector<double>& std_devs, cv::dnn::Net* net, bool use_cnn, bool use_hu_moments) {
    Mat labels, stats, centroids;
    int num_labels = connectedComponentsWithStats(clean_binary, labels, stats, centroids, 8, CV_32S);

    if (db.empty()) cvtColor(clean_binary, feature_output, COLOR_GRAY2BGR);
    else feature_output = original_image.clone();

    int min_area = 500;
    int max_area = 0;
    largest_object_features.clear();

    for (int i = 1; i < num_labels; i++) {
        int area = stats.at<int>(i, CC_STAT_AREA);
        int left = stats.at<int>(i, CC_STAT_LEFT), top = stats.at<int>(i, CC_STAT_TOP);
        int width = stats.at<int>(i, CC_STAT_WIDTH), height = stats.at<int>(i, CC_STAT_HEIGHT);

        if (area < min_area) continue;
        if (left <= 0 || top <= 0 || (left + width) >= clean_binary.cols - 1 || (top + height) >= clean_binary.rows - 1) continue;

        Mat region_mask = (labels == i);
        Moments m = moments(region_mask, true);

        // --- Calculate Spatial and Central Moments ---
        // m10/m00 and m01/m00 give the geometric centroid (center of mass)
        double xc = m.m10 / m.m00, yc = m.m01 / m.m00;

        // Normalize central moments by the area to become scale-independent
        double mu20 = m.mu20 / area, mu02 = m.mu02 / area, mu11 = m.mu11 / area;

        // Calculate the angle of the primary axis (axis of least central moment)
        double theta = 0.5 * atan2(2 * mu11, mu20 - mu02);


        // --- Calculate Oriented Bounding Box (OBB) ---
        // Initialize min/max projection boundaries
        double p1_min = 1e9, p1_max = -1e9, p2_min = 1e9, p2_max = -1e9;
        double cos_t = cos(theta), sin_t = sin(theta);


        // Project every pixel belonging to the object onto the primary (p1) 
        // and secondary (p2) axes to find the tightest fitting bounding box
        for (int y = top; y < top + height; y++) {
            for (int x = left; x < left + width; x++) {
                if (labels.at<int>(y, x) == i) {
                    double dx = x - xc, dy = y - yc;
                    double p1 = dx * cos_t + dy * sin_t, p2 = -dx * sin_t + dy * cos_t;
                    if (p1 < p1_min) p1_min = p1; if (p1 > p1_max) p1_max = p1;
                    if (p2 < p2_min) p2_min = p2; if (p2 > p2_max) p2_max = p2;
                }
            }
        }

        double obb_length = p1_max - p1_min;
        double obb_width = p2_max - p2_min;
        double obb_area = obb_length * obb_width;

        // Calculate rotation/translation/scale invariant features
        double percent_filled = area / obb_area;
        double aspect_ratio = obb_length / obb_width;
        if (aspect_ratio < 1.0) aspect_ratio = 1.0 / aspect_ratio; // Ensure ratio is always >= 1.0

        // --- EXTENSION 2: EXTRACT HU MOMENTS ---
        double hu[7];
        if (use_hu_moments) {
            HuMoments(m, hu);
            // Apply logarithmic transformation to normalize the extremely small Hu moment decimal values
            for (int k = 0; k < 7; k++) hu[k] = -1 * copysign(1.0, hu[k]) * log10(abs(hu[k]) + 1e-10);
        }

        // Branch features based on active mode
        if (area > max_area) {
            max_area = area;
            if (use_cnn && net != nullptr && !net->empty()) {
                Mat orig_clone = original_image.clone();
                Mat embimage;
                float e1_min = min(p1_min, p1_max), e1_max = max(p1_min, p1_max);
                float e2_min = min(p2_min, p2_max), e2_max = max(p2_min, p2_max);
                if (e2_min > 0) e2_min = -e2_min; if (e2_max < 0) e2_max = -e2_max;

                prepEmbeddingImage(orig_clone, embimage, xc, yc, theta, e1_min, e1_max, e2_min, e2_max, 0);

                Mat embedding;
                getEmbedding(embimage, embedding, *net, 0);
                if (!embedding.empty()) {
                    Mat flat = embedding.reshape(1, 1);
                    const float* p = flat.ptr<float>(0);
                    for (int j = 0; j < flat.cols; j++) largest_object_features.push_back((double)p[j]);
                }
            }
            else if (use_hu_moments) {
                // Extension 2: 9 Features
                largest_object_features = { percent_filled, aspect_ratio, hu[0], hu[1], hu[2], hu[3], hu[4], hu[5], hu[6] };
            }
            else {
                // Baseline Task 4: 2 Features
                largest_object_features = { percent_filled, aspect_ratio };
            }
        }

        // --- Draw Overlays ---
        // Draw Centroid
        circle(feature_output, Point(xc, yc), 4, Scalar(0, 0, 255), -1);

        // Draw Primary Axis (Axis of least central moment)
        Point pt1(xc + cos_t * (obb_length / 2), yc + sin_t * (obb_length / 2));
        Point pt2(xc - cos_t * (obb_length / 2), yc - sin_t * (obb_length / 2));
        line(feature_output, pt1, pt2, Scalar(0, 255, 0), 2);

        // Calculate and Draw Oriented Bounding Box Corners
        Point2f corners[4];
        corners[0] = Point2f(xc + p1_min * cos_t - p2_min * sin_t, yc + p1_min * sin_t + p2_min * cos_t);
        corners[1] = Point2f(xc + p1_max * cos_t - p2_min * sin_t, yc + p1_max * sin_t + p2_min * cos_t);
        corners[2] = Point2f(xc + p1_max * cos_t - p2_max * sin_t, yc + p1_max * sin_t + p2_max * cos_t);
        corners[3] = Point2f(xc + p1_min * cos_t - p2_max * sin_t, yc + p1_min * sin_t + p2_max * cos_t);
        for (int j = 0; j < 4; j++) line(feature_output, corners[j], corners[(j + 1) % 4], Scalar(255, 0, 0), 2);

        // --- UI Text ---
        // Display training values if in Train Mode, else display classification prediction
        if (db.empty()) {
            if (use_cnn) putText(feature_output, "Ready to Train CNN", Point(left, top - 10), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 255, 255), 1, LINE_AA);
            else if (use_hu_moments) putText(feature_output, "Ext 2: 9 Features", Point(left, top - 10), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 255, 255), 1, LINE_AA);
            else {
                putText(feature_output, "Fill: " + to_string(percent_filled).substr(0, 4), Point(left, top - 20), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 255, 255), 1, LINE_AA);
                putText(feature_output, "Ratio: " + to_string(aspect_ratio).substr(0, 4), Point(left, top - 5), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 255, 255), 1, LINE_AA);
            }
        }
        else if (area == max_area && !largest_object_features.empty()) {
            string label;
            if (use_cnn) label = classifyFeatureVectorSSD(largest_object_features, db);
            else label = classifyFeatureVector(largest_object_features, db, std_devs);

            // Draw a black background rectangle for the text to improve readability
            int baseline = 0;
            Size textSize = getTextSize(label, FONT_HERSHEY_SIMPLEX, 0.8, 2, &baseline);
            rectangle(feature_output, Point(left, top - 25), Point(left + textSize.width, top - 25 + textSize.height + baseline), Scalar(0, 0, 0), FILLED);
            putText(feature_output, label, Point(left, top - 5), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 255, 0), 2, LINE_AA);
        }
    }
}