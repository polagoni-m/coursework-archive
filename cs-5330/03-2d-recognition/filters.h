/*
 * Project 3: Real-time 2-D Object Recognition
 * Author:  Mayank Goud Polagoni
 * File:    filters.h
 *
 * Description:
 * Header file for video preprocessing functions (thresholding and
 * morphological filtering) used to isolate objects from the background.
 */

#ifndef FILTERS_H
#define FILTERS_H

#include <opencv2/opencv.hpp>

// ==========================================
// TASK 1: Threshold the input video
// ==========================================
// Computes a dynamic threshold using the ISODATA algorithm
void customIsodataThreshold(const cv::Mat& src, cv::Mat& dst);

// ==========================================
// TASK 2: Clean up the binary image
// ==========================================
// Cleans up noise in a binary image using morphological closing and opening
void cleanUpBinary(const cv::Mat& src, cv::Mat& dst);

#endif // FILTERS_H