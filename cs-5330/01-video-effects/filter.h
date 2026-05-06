/*
 * Project 1: Video-special effects
 * Author:  Mayank Goud Polagoni
 * File:    filter.h
 *
 * Description:
 * Header file containing function prototypes for image processing filters.
 */

#ifndef FILTER_H
#define FILTER_H

#include <opencv2/opencv.hpp>
#include <vector>

 // --- TASK 4: Alternative Greyscale ---
int greyscale(cv::Mat& src, cv::Mat& dst);

// --- TASK 5: Sepia Tone ---
int sepia(cv::Mat& src, cv::Mat& dst);

// --- TASK 6: 5x5 Blur Filter ---
int blur5x5_1(cv::Mat& src, cv::Mat& dst); // Naive (Slow)
int blur5x5_2(cv::Mat& src, cv::Mat& dst); // Separable (Fast)

// --- TASK 7: Sobel Edge Detection ---
int sobelX3x3(cv::Mat& src, cv::Mat& dst);
int sobelY3x3(cv::Mat& src, cv::Mat& dst);

// --- TASK 8: Gradient Magnitude ---
int magnitude(cv::Mat& sx, cv::Mat& sy, cv::Mat& dst);

// --- TASK 9: Blur & Quantize ---
int blurQuantize(cv::Mat& src, cv::Mat& dst, int levels);

// --- TASK 12a: Negative Image (Custom Effect 1) ---
int negativeImage(cv::Mat& src, cv::Mat& dst);

// --- TASK 12b: Virtual Background (Custom Effect 2) ---
int replaceBackground(cv::Mat& src, cv::Mat& dst, cv::Mat& depthMap, cv::Mat& bgImage);

// --- TASK 12c: Pencil Sketch (Custom Effect 3) ---
int pencilSketch(cv::Mat& src, cv::Mat& dst);

// --- EXTENSION: Interactive Glasses ---
bool detectHandGesture(cv::Mat& src, cv::Rect faceRect);
int overlayGlasses(cv::Mat& src, cv::Mat& glasses, cv::Rect faceRect);

#endif // FILTER_H