/*
 * Project 3: Real-time 2-D Object Recognition
 * Author:  Mayank Goud Polagoni
 * File:    filters.cpp
 *
 * Description:
 * Implementation of image preprocessing filters, including a custom
 * ISODATA dynamic thresholding algorithm and morphological cleanup (Close/Open).
 */

#include "filters.h"
#include <iostream>

using namespace cv;
using namespace std;

// ==========================================
// TASK 1: Threshold the input video
// ==========================================
// Implemented the ISODATA algorithm from scratch to dynamically 
// separate the object (dark) from the background (light).
void customIsodataThreshold(const Mat& src, Mat& dst) {
    if (src.empty() || src.channels() != 1) return;

    int threshold = 128;
    int new_threshold = 128;
    int iterations = 0;

    // ISODATA Loop: Find the midpoint between background and foreground means
    while (iterations < 20) {
        long sum_bg = 0, sum_obj = 0;
        int count_bg = 0, count_obj = 0;

        // --- Real-Time Optimization ---
        // Subsample the image by checking only every 4th pixel (x += 4, y += 4). 
        // This drastically reduces computational load while providing a statistically 
        // significant sample to calculate accurate color means.
        for (int y = 0; y < src.rows; y += 4) {
            for (int x = 0; x < src.cols; x += 4) {
                int pixel_val = src.at<uchar>(y, x);

                if (pixel_val > threshold) {
                    sum_bg += pixel_val;
                    count_bg++;
                }
                else {
                    sum_obj += pixel_val;
                    count_obj++;
                }
            }
        }

        int mean_bg = (count_bg > 0) ? (sum_bg / count_bg) : 0;
        int mean_obj = (count_obj > 0) ? (sum_obj / count_obj) : 0;

        new_threshold = (mean_bg + mean_obj) / 2;

        if (abs(threshold - new_threshold) <= 1) break;

        threshold = new_threshold;
        iterations++;
    }

    // Apply the final threshold to create the binary mask
    dst = Mat::zeros(src.size(), CV_8UC1);
    for (int y = 0; y < src.rows; y++) {
        for (int x = 0; x < src.cols; x++) {
            if (src.at<uchar>(y, x) <= threshold) {
                dst.at<uchar>(y, x) = 255; // Foreground objects become white
            }
        }
    }
}

// ==========================================
// TASK 2: Clean up the binary image
// ==========================================
// Use Morphological Filtering to remove noise and holes.
void cleanUpBinary(const Mat& src, Mat& dst) {
    Mat kernel = getStructuringElement(MORPH_RECT, Size(5, 5));
    // Close: Fills small black holes inside the white objects
    morphologyEx(src, dst, MORPH_CLOSE, kernel);
    // Open: Removes small stray white pixels in the black background
    morphologyEx(dst, dst, MORPH_OPEN, kernel);
}