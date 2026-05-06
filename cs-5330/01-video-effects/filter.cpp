/*
 * Project 1: Video-special effects
 * Author:  Mayank Goud Polagoni
 * File:    filter.cpp
 *
 * Description:
 * Implementation of custom image processing algorithms.
 */

#include "filter.h"
#include <cmath>
#include <vector>

 // TASK 4: Alternative Greyscale
 // Description: Converts RGB to Greyscale using inverted Red channel.
int greyscale(cv::Mat& src, cv::Mat& dst) {
    dst = cv::Mat::zeros(src.size(), CV_8UC3);
    for (int i = 0; i < src.rows; i++) {
        for (int j = 0; j < src.cols; j++) {
            cv::Vec3b pixel = src.at<cv::Vec3b>(i, j);
            unsigned char val = 255 - pixel[2];
            dst.at<cv::Vec3b>(i, j) = cv::Vec3b(val, val, val);
        }
    }
    return 0;
}

// TASK 5: Sepia Tone
// Description: Applies a color matrix to simulate old photography.
int sepia(cv::Mat& src, cv::Mat& dst) {
    dst = src.clone();
    for (int i = 0; i < src.rows; i++) {
        for (int j = 0; j < src.cols; j++) {
            float B = (float)src.at<cv::Vec3b>(i, j)[0];
            float G = (float)src.at<cv::Vec3b>(i, j)[1];
            float R = (float)src.at<cv::Vec3b>(i, j)[2];

            float newB = 0.272f * R + 0.534f * G + 0.131f * B;
            float newG = 0.349f * R + 0.686f * G + 0.168f * B;
            float newR = 0.393f * R + 0.769f * G + 0.189f * B;

            dst.at<cv::Vec3b>(i, j)[0] = cv::saturate_cast<uchar>(newB);
            dst.at<cv::Vec3b>(i, j)[1] = cv::saturate_cast<uchar>(newG);
            dst.at<cv::Vec3b>(i, j)[2] = cv::saturate_cast<uchar>(newR);
        }
    }
    return 0;
}

// TASK 6 (Part A): Naive 5x5 Blur
// Description: Slow 2D convolution.
int blur5x5_1(cv::Mat& src, cv::Mat& dst) {
    dst = src.clone();
    int kernel[5][5] = { {1,2,4,2,1}, {2,4,8,4,2}, {4,8,16,8,4}, {2,4,8,4,2}, {1,2,4,2,1} };
    int K = 100;

    for (int i = 2; i < src.rows - 2; i++) {
        for (int j = 2; j < src.cols - 2; j++) {
            for (int c = 0; c < 3; c++) {
                int sum = 0;
                for (int ki = -2; ki <= 2; ki++) {
                    for (int kj = -2; kj <= 2; kj++) {
                        sum += src.at<cv::Vec3b>(i + ki, j + kj)[c] * kernel[ki + 2][kj + 2];
                    }
                }
                dst.at<cv::Vec3b>(i, j)[c] = sum / K;
            }
        }
    }
    return 0;
}

// TASK 6 (Part B): Separable 5x5 Blur
// Description: Optimized 1D horizontal + 1D vertical passes.
int blur5x5_2(cv::Mat& src, cv::Mat& dst) {
    cv::Mat temp = src.clone();
    dst = src.clone();

    // Horizontal Pass
    for (int i = 0; i < src.rows; i++) {
        const cv::Vec3b* s = src.ptr<cv::Vec3b>(i);
        cv::Vec3b* t = temp.ptr<cv::Vec3b>(i);
        for (int j = 2; j < src.cols - 2; j++) {
            for (int c = 0; c < 3; c++) {
                int sum = s[j - 2][c] + 2 * s[j - 1][c] + 4 * s[j][c] + 2 * s[j + 1][c] + s[j + 2][c];
                t[j][c] = sum / 10;
            }
        }
    }
    // Vertical Pass
    for (int i = 2; i < src.rows - 2; i++) {
        cv::Vec3b* d = dst.ptr<cv::Vec3b>(i);
        for (int j = 2; j < src.cols - 2; j++) {
            for (int c = 0; c < 3; c++) {
                int sum = temp.ptr<cv::Vec3b>(i - 2)[j][c] + 2 * temp.ptr<cv::Vec3b>(i - 1)[j][c] +
                    4 * temp.ptr<cv::Vec3b>(i)[j][c] + 2 * temp.ptr<cv::Vec3b>(i + 1)[j][c] +
                    temp.ptr<cv::Vec3b>(i + 2)[j][c];
                d[j][c] = sum / 10;
            }
        }
    }
    return 0;
}

// TASK 7a: Sobel X
// Description: Detects vertical edges.
int sobelX3x3(cv::Mat& src, cv::Mat& dst) {
    dst.create(src.size(), CV_16SC3);
    for (int i = 1; i < src.rows - 1; i++) {
        for (int j = 1; j < src.cols - 1; j++) {
            for (int c = 0; c < 3; c++) {
                int sum = -1 * src.at<cv::Vec3b>(i - 1, j - 1)[c] + 1 * src.at<cv::Vec3b>(i - 1, j + 1)[c] +
                    -2 * src.at<cv::Vec3b>(i, j - 1)[c] + 2 * src.at<cv::Vec3b>(i, j + 1)[c] +
                    -1 * src.at<cv::Vec3b>(i + 1, j - 1)[c] + 1 * src.at<cv::Vec3b>(i + 1, j + 1)[c];
                dst.at<cv::Vec3s>(i, j)[c] = (short)sum;
            }
        }
    }
    return 0;
}

// TASK 7b: Sobel Y
// Description: Detects horizontal edges.
int sobelY3x3(cv::Mat& src, cv::Mat& dst) {
    dst.create(src.size(), CV_16SC3);
    for (int i = 1; i < src.rows - 1; i++) {
        for (int j = 1; j < src.cols - 1; j++) {
            for (int c = 0; c < 3; c++) {
                int sum = 1 * src.at<cv::Vec3b>(i - 1, j - 1)[c] + 2 * src.at<cv::Vec3b>(i - 1, j)[c] + 1 * src.at<cv::Vec3b>(i - 1, j + 1)[c] -
                    (1 * src.at<cv::Vec3b>(i + 1, j - 1)[c] + 2 * src.at<cv::Vec3b>(i + 1, j)[c] + 1 * src.at<cv::Vec3b>(i + 1, j + 1)[c]);
                dst.at<cv::Vec3s>(i, j)[c] = (short)sum;
            }
        }
    }
    return 0;
}

// TASK 8: Gradient Magnitude
// Description: Combines Sobel X and Y (Euclidean distance).
int magnitude(cv::Mat& sx, cv::Mat& sy, cv::Mat& dst) {
    dst = cv::Mat::zeros(sx.size(), CV_8UC3);
    for (int i = 0; i < sx.rows; i++) {
        for (int j = 0; j < sx.cols; j++) {
            for (int c = 0; c < 3; c++) {
                short valX = sx.at<cv::Vec3s>(i, j)[c];
                short valY = sy.at<cv::Vec3s>(i, j)[c];
                int mag = (int)std::sqrt(valX * valX + valY * valY);
                dst.at<cv::Vec3b>(i, j)[c] = cv::saturate_cast<uchar>(mag);
            }
        }
    }
    return 0;
}

// TASK 9: Blur & Quantize
// Description: Cartoon effect using blur + color bucketing.
int blurQuantize(cv::Mat& src, cv::Mat& dst, int levels) {
    cv::Mat blurred;
    blur5x5_2(src, blurred);
    dst = blurred.clone();
    float bucket = 255.0f / levels;
    for (int i = 0; i < dst.rows; i++) {
        for (int j = 0; j < dst.cols; j++) {
            for (int c = 0; c < 3; c++) {
                float val = (float)dst.at<cv::Vec3b>(i, j)[c];
                float q = std::floor(val / bucket) * bucket;
                dst.at<cv::Vec3b>(i, j)[c] = cv::saturate_cast<uchar>(q);
            }
        }
    }
    return 0;
}

// TASK 12a: Negative Image (Custom Effect 1)
// Description: Inverts pixel colors.
int negativeImage(cv::Mat& src, cv::Mat& dst) {
    dst = cv::Mat::zeros(src.size(), CV_8UC3);
    for (int i = 0; i < src.rows; i++) {
        for (int j = 0; j < src.cols; j++) {
            for (int c = 0; c < 3; c++) {
                dst.at<cv::Vec3b>(i, j)[c] = 255 - src.at<cv::Vec3b>(i, j)[c];
            }
        }
    }
    return 0;
}

// TASK 12b: Virtual Background (Custom Effect 2)
// Description: Uses AI Depth Map to replace background with image.
int replaceBackground(cv::Mat& src, cv::Mat& dst, cv::Mat& depthMap, cv::Mat& bgImage) {
    if (bgImage.size() != src.size()) {
        cv::resize(bgImage, bgImage, src.size());
    }

    dst = src.clone();

    // Alignment Offsets
    int x_offset = -13; // Negative shifts depth map LEFT
    int y_offset = 0;   // Positive shifts depth map DOWN

    for (int i = 0; i < src.rows; i++) {
        cv::Vec3b* destPtr = dst.ptr<cv::Vec3b>(i);
        cv::Vec3b* bgPtr = bgImage.ptr<cv::Vec3b>(i);

        int depthI = i - y_offset;

        if (depthI >= 0 && depthI < src.rows) {
            unsigned char* depthPtr = depthMap.ptr<unsigned char>(depthI);

            for (int j = 0; j < src.cols; j++) {
                int depthJ = j - x_offset;

                // Bounds checking
                if (depthJ >= 0 && depthJ < src.cols) {
                    // Depth Threshold: <100 means background
                    if (depthPtr[depthJ] < 100) {
                        destPtr[j] = bgPtr[j];
                    }
                }
                else {
                    destPtr[j] = bgPtr[j]; // Out of bounds -> Background
                }
            }
        }
        else {
            // Out of bounds row -> Background
            for (int j = 0; j < src.cols; j++) {
                destPtr[j] = bgPtr[j];
            }
        }
    }
    return 0;
}

// TASK 12c: Pencil Sketch (Custom Effect 3)
// Description: Uses Laplacian edges + Thresholding to create a drawing effect.
int pencilSketch(cv::Mat& src, cv::Mat& dst) {
    cv::Mat gray, edges;

    // 1. Convert to grayscale
    cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);

    // 2. Remove noise using Gaussian (Smooths out gradients nicely for sketches)
    cv::GaussianBlur(gray, gray, cv::Size(9, 9), 0);

    // 3. Detect edges using Laplacian.
    cv::Laplacian(gray, edges, CV_8U, 5);

    // 4. Invert the image (Black lines on White).
    cv::Mat inverted = 255 - edges;

    // 5. Threshold to binarize the image.
    // 150 helps keep strong lines while removing speckle noise.
    cv::threshold(inverted, gray, 150, 255, cv::THRESH_BINARY);

    // 6. Convert back to 3 channels (BGR)
    cv::cvtColor(gray, dst, cv::COLOR_GRAY2BGR);

    return 0;
}

// === EXTENSION: Simple Skin-Based Hand Gesture Detector ===
// Description: Detects if a large skin-colored object (like a palm) is present.
bool detectHandGesture(cv::Mat& src, cv::Rect faceRect) {
    cv::Mat hsv, mask;

    // 1. Convert to HSV color space
    cv::cvtColor(src, hsv, cv::COLOR_BGR2HSV);

    // 2. Define skin color thresholds (Generic)
    // Hue: 0-25 (warm tones), Saturation: 40-170, Value: >70
    cv::Scalar lower_skin(0, 40, 70);
    cv::Scalar upper_skin(25, 170, 255);

    cv::inRange(hsv, lower_skin, upper_skin, mask);

    // 3. Clean up noise
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
    cv::erode(mask, mask, kernel, cv::Point(-1, -1), 1);
    cv::dilate(mask, mask, kernel, cv::Point(-1, -1), 2);

    // 4. Mask out the Face to prevent false positives
    cv::Rect safetyFace = faceRect + cv::Size(30, 40);
    safetyFace -= cv::Point(15, 20); // Re-center
    safetyFace = safetyFace & cv::Rect(0, 0, src.cols, src.rows); // Bounds check
    cv::rectangle(mask, safetyFace, cv::Scalar(0), -1);

    // 5. Find contours
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    // 6. Find the largest contour area
    double maxArea = 0;
    for (size_t i = 0; i < contours.size(); i++) {
        double area = cv::contourArea(contours[i]);
        if (area > maxArea) {
            maxArea = area;
        }
    }

    // 7. Trigger Threshold
    double faceArea = faceRect.width * faceRect.height;
    bool handDetected = maxArea > (faceArea * 0.40f);

    return handDetected;
}

// === EXTENSION: Glasses Overlay ===
// Description: Overlays transparent glasses with offset correction.
int overlayGlasses(cv::Mat& src, cv::Mat& glasses, cv::Rect faceRect) {
    if (glasses.empty()) return -1;

    // 1. Resize glasses to fit face width.
    float scale = (faceRect.width * 1.1f) / (float)glasses.cols;
    cv::Mat resizedGlasses;
    cv::resize(glasses, resizedGlasses, cv::Size(), scale, scale);

    // 2. Calculate Position
    // x_offset: Center horizontally
    int x_offset = faceRect.x + (faceRect.width - resizedGlasses.cols) / 2;

    // y_offset: Move UP by 5% of face height to sit on eyes
    int y_offset = faceRect.y + (int)(faceRect.height * -0.05f);

    // 3. Overlay loop (Alpha Blending)
    for (int i = 0; i < resizedGlasses.rows; i++) {
        for (int j = 0; j < resizedGlasses.cols; j++) {
            int global_y = y_offset + i;
            int global_x = x_offset + j;

            // Bounds check
            if (global_y >= 0 && global_y < src.rows && global_x >= 0 && global_x < src.cols) {
                cv::Vec4b glassPixel = resizedGlasses.at<cv::Vec4b>(i, j);
                float alpha = glassPixel[3] / 255.0f;

                if (alpha > 0.0f) {
                    cv::Vec3b& srcPixel = src.at<cv::Vec3b>(global_y, global_x);
                    for (int c = 0; c < 3; c++) {
                        srcPixel[c] = cv::saturate_cast<uchar>(
                            glassPixel[c] * alpha + srcPixel[c] * (1.0f - alpha)
                        );
                    }
                }
            }
        }
    }
    return 0;
}