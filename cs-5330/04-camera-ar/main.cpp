/*
 * Project 4: Calibration and Augmented Reality
 * Author:  Mayank Goud Polagoni
 * File:    main.cpp
 *
 * Description:
 * Main application for camera calibration and augmented reality using OpenCV.
 * The system detects a 9x6 chessboard target, calibrates the camera intrinsics,
 * estimates the board's real-time pose via solvePnP, and projects virtual 3D
 * objects (coordinate axes, a floating house, an animated castle) onto the live
 * video feed. Includes extensions for checkerboard texture replacement with
 * shadow casting, multi-target detection, a creative animated scene, and an
 * interactive object that the user can move/rotate with keyboard controls.
 */

#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <sstream>
#include <iomanip>
#include <cmath>

 // ==========================================
 // APPLICATION MODES ENUMERATION
 // Maps the user's current UI state to the
 // specific task being rendered on screen.
 // ==========================================
enum AppMode {
    MODE_RAW_FEED = 0,   // No processing, raw camera output
    MODE_CALIBRATE = 1,   // Tasks 1 & 2: Corner detection + calibration data collection
    MODE_POSE_ESTIMATION = 4,   // Task 4: Live pose estimation (solvePnP)
    MODE_3D_AXES = 5,   // Task 5: Project 3D coordinate axes onto the target
    MODE_VIRTUAL_OBJECT = 6,   // Task 6: Project a complex virtual object (house)
    MODE_ROBUST_FEATURES = 7,   // Task 7: Detect and display ORB robust features
    MODE_HIDE_TARGET = 8,   // Extension 1: Hide checkerboard + house with shadow
    MODE_MULTI_TARGET = 9,   // Extension 2: Detect and render on multiple targets
    MODE_CREATIVE_SCENE = 10,  // Extension 3: Creative animated castle scene
    MODE_INTERACTIVE = 11   // Extension 4: Interactive object (keyboard controlled)
};

// ==========================================
// HELPER: Load Calibration from File
// ------------------------------------------
// Reads the camera matrix and distortion
// coefficients saved during Task 3.
// Returns true if the file exists and loads.
// ==========================================
bool loadCalibration(cv::Mat& cameraMatrix, cv::Mat& distCoeffs) {
    cv::FileStorage fs("droidcam_calibration.yml", cv::FileStorage::READ);
    if (!fs.isOpened()) return false;
    fs["camera_matrix"] >> cameraMatrix;
    fs["distortion_coefficients"] >> distCoeffs;
    fs.release();
    return true;
}

// ==========================================
// HELPER: Draw a 3D Wireframe Box
// ------------------------------------------
// Draws a wireframe rectangular prism given
// projected 2D points. baseStart is the index
// of the first of 8 consecutive points
// (0-3 = bottom face, 4-7 = top face).
// ==========================================
void drawWireBox(cv::Mat& img, const std::vector<cv::Point2f>& pts,
    int baseStart, cv::Scalar color, int thickness) {
    // Bottom face
    for (int i = 0; i < 4; i++)
        cv::line(img, pts[baseStart + i], pts[baseStart + (i + 1) % 4], color, thickness);
    // Top face
    for (int i = 0; i < 4; i++)
        cv::line(img, pts[baseStart + 4 + i], pts[baseStart + 4 + (i + 1) % 4], color, thickness);
    // Vertical edges
    for (int i = 0; i < 4; i++)
        cv::line(img, pts[baseStart + i], pts[baseStart + 4 + i], color, thickness);
}

// ==========================================
// HELPER: Draw House Wireframe
// ------------------------------------------
// Draws the standard house wireframe from 9
// projected 2D points (0-3 base, 4-7 top,
// 8 roof peak). Used by multiple modes.
// ==========================================
void drawHouse(cv::Mat& img, const std::vector<cv::Point2f>& pts, int offset = 0) {
    cv::Scalar wallColor(0, 255, 255);  // Yellow walls
    cv::Scalar roofColor(255, 0, 255);  // Magenta roof

    // Base face
    for (int i = 0; i < 4; i++)
        cv::line(img, pts[offset + i], pts[offset + (i + 1) % 4], wallColor, 3);
    // Top face
    for (int i = 4; i < 8; i++)
        cv::line(img, pts[offset + i], pts[offset + 4 + ((i - 3) % 4)], wallColor, 3);
    // Vertical walls
    for (int i = 0; i < 4; i++)
        cv::line(img, pts[offset + i], pts[offset + i + 4], wallColor, 3);
    // Roof edges to peak
    for (int i = 4; i < 8; i++)
        cv::line(img, pts[offset + i], pts[offset + 8], roofColor, 3);
}

// ==========================================
// EXTENSION 1: Generate Replacement Texture
// ------------------------------------------
// Creates a simple grass-like ground texture
// to warp over the detected checkerboard.
// Uses a green base with subtle random noise
// and a faint grid pattern for visual depth.
// ==========================================
cv::Mat generateGroundTexture(int width, int height) {
    cv::Mat texture(height, width, CV_8UC3);
    cv::RNG rng(42);
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int g = 100 + rng.uniform(-15, 15);
            int r = 50 + rng.uniform(-10, 10);
            int b = 30 + rng.uniform(-10, 10);
            texture.at<cv::Vec3b>(y, x) = cv::Vec3b((uchar)b, (uchar)g, (uchar)r);
        }
    }
    for (int y = 0; y < height; y += height / 6)
        cv::line(texture, cv::Point(0, y), cv::Point(width, y), cv::Scalar(20, 70, 30), 1);
    for (int x = 0; x < width; x += width / 9)
        cv::line(texture, cv::Point(x, 0), cv::Point(x, height), cv::Scalar(20, 70, 30), 1);
    return texture;
}

// ==========================================
// MAIN EVENT LOOP & USER INTERFACE
// ==========================================
int main() {
    // --- Camera Initialization (DroidCam on index 1) ---
    cv::VideoCapture cap(1);
    if (!cap.isOpened()) {
        std::cerr << "Error: Unable to open the camera." << std::endl;
        return -1;
    }

    // --- Global State ---
    AppMode currentMode = MODE_RAW_FEED;
    cv::Size patternSize(9, 6); // 9 columns x 6 rows of internal corners
    int frameCounter = 0;       // Global frame counter for animations

    // ==========================================
    // TASK 2: 3D World Point Setup
    // ------------------------------------------
    // Defines the 3D coordinates of each chessboard
    // corner in world space. Each square is 1x1 unit.
    // Origin is at the top-left corner, with Y going
    // downward (negative) and Z toward the viewer.
    // ==========================================
    std::vector<cv::Vec3f> point_set;
    for (int i = 0; i < patternSize.height; i++) {
        for (int j = 0; j < patternSize.width; j++) {
            point_set.push_back(cv::Vec3f((float)j, -(float)i, 0.0f));
        }
    }

    // ==========================================
    // TASK 5: 3D Axes Definition
    // ------------------------------------------
    // Four points defining the origin and the tips
    // of the X (red), Y (green), and Z (blue) axes.
    // Each axis extends 3 units from the origin.
    // ==========================================
    std::vector<cv::Point3f> axis3D = {
        cv::Point3f(0.0f,  0.0f, 0.0f),  // Origin
        cv::Point3f(3.0f,  0.0f, 0.0f),  // X-axis tip
        cv::Point3f(0.0f, -3.0f, 0.0f),  // Y-axis tip
        cv::Point3f(0.0f,  0.0f, 3.0f)   // Z-axis tip
    };

    // ==========================================
    // TASK 6: Virtual Object Definition (Floating House)
    // ------------------------------------------
    // A 3D wireframe house defined in world space.
    // Base (0-3), top (4-7), roof peak (8).
    // ==========================================
    std::vector<cv::Point3f> house3D = {
        cv::Point3f(2.0f, -2.0f, 1.0f),  // 0: Base Front-Left
        cv::Point3f(5.0f, -2.0f, 1.0f),  // 1: Base Front-Right
        cv::Point3f(5.0f, -4.0f, 1.0f),  // 2: Base Back-Right
        cv::Point3f(2.0f, -4.0f, 1.0f),  // 3: Base Back-Left
        cv::Point3f(2.0f, -2.0f, 3.0f),  // 4: Top Front-Left
        cv::Point3f(5.0f, -2.0f, 3.0f),  // 5: Top Front-Right
        cv::Point3f(5.0f, -4.0f, 3.0f),  // 6: Top Back-Right
        cv::Point3f(2.0f, -4.0f, 3.0f),  // 7: Top Back-Left
        cv::Point3f(3.5f, -3.0f, 4.5f)   // 8: Roof Peak
    };

    // ==========================================
    // TASK 7: Robust Feature Detector (ORB)
    // ==========================================
    cv::Ptr<cv::FeatureDetector> orbDetector = cv::ORB::create(500);

    // ==========================================
    // EXTENSION 1: Texture Replacement Setup
    // ==========================================
    cv::Mat groundTexture = generateGroundTexture(450, 300);

    // ==========================================
    // EXTENSION 4: Interactive Object State
    // ------------------------------------------
    // The user controls a virtual object's position
    // and rotation on the board using keyboard keys.
    // WASD moves along X/Y, R/F moves along Z,
    // and arrow keys rotate the object.
    // ==========================================
    float interX = 4.0f, interY = -3.0f, interZ = 1.0f; // Object position
    float interRotZ = 0.0f;  // Object rotation around Z-axis (degrees)
    float moveStep = 0.3f;   // Translation step size
    float rotStep = 10.0f;  // Rotation step size (degrees)

    // ==========================================
    // CALIBRATION DATA STORAGE
    // ==========================================
    std::vector<std::vector<cv::Point2f>> corner_list;
    std::vector<std::vector<cv::Vec3f>> point_list;
    int framesSaved = 0;

    int screenshotCount = 0; // Counter for screenshot filenames

    cv::Mat cameraMatrix, distCoeffs;
    bool isCalibrated = loadCalibration(cameraMatrix, distCoeffs);

    // ==========================================
    // --- CLEAN, TASK-WISE UI MENU ---
    // ==========================================
    std::cout << "\n=========================================================" << std::endl;
    std::cout << "      AUGMENTED REALITY SYSTEM - TASK MENU               " << std::endl;
    std::cout << "=========================================================" << std::endl;
    std::cout << " PREPROCESSING:" << std::endl;
    std::cout << "  [0] Raw Video Feed" << std::endl;
    std::cout << "---------------------------------------------------------" << std::endl;
    std::cout << " CALIBRATION (TASKS 1, 2, 3):" << std::endl;
    std::cout << "  [1] Detect Corners & Collect Calibration Frames" << std::endl;
    std::cout << "  [s] Save current frame for calibration (in Mode 1)" << std::endl;
    std::cout << "  [k] Run calibration math (requires 5+ saved frames)" << std::endl;
    std::cout << "---------------------------------------------------------" << std::endl;
    std::cout << " AUGMENTED REALITY (TASKS 4, 5, 6):" << std::endl;
    std::cout << "  [4] TASK 4: Live Pose Estimation (solvePnP)" << std::endl;
    std::cout << "  [5] TASK 5: Project 3D Coordinate Axes" << std::endl;
    std::cout << "  [6] TASK 6: Project Virtual Object (Floating House)" << std::endl;
    std::cout << "---------------------------------------------------------" << std::endl;
    std::cout << " ROBUST FEATURES (TASK 7):" << std::endl;
    std::cout << "  [7] Detect & Display ORB Features" << std::endl;
    std::cout << "---------------------------------------------------------" << std::endl;
    std::cout << " EXTENSIONS:" << std::endl;
    std::cout << "  [8] EXT 1: Hide Board + House with Shadow" << std::endl;
    std::cout << "  [9] EXT 2: Multiple Targets (Dual Checkerboard)" << std::endl;
    std::cout << "  [c] EXT 3: Creative Animated Scene (Castle + Orbit)" << std::endl;
    std::cout << "  [i] EXT 4: Interactive Object (WASD/RF/Arrows)" << std::endl;
    std::cout << "---------------------------------------------------------" << std::endl;
    std::cout << " GLOBAL ACTIONS:" << std::endl;
    std::cout << "  [s] Save Frame / Screenshot" << std::endl;
    std::cout << "  [q] Quit Program" << std::endl;
    std::cout << "=========================================================\n" << std::endl;

    cv::Mat frame, gray;
    std::vector<cv::Point2f> corner_set;

    // ==========================================
    // MAIN PROCESSING LOOP
    // ==========================================
    while (true) {
        cap >> frame;
        if (frame.empty()) break;
        frameCounter++;

        // --- DroidCam Black Bar Removal ---
        if (frame.cols == 640 && frame.rows == 480) {
            cv::Rect center_crop(80, 60, 480, 360);
            frame = frame(center_crop);
            cv::resize(frame, frame, cv::Size(640, 480));
        }

        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);

        // ==========================================
        // TASK 1: Detect and Extract Target Corners
        // ------------------------------------------
        // Runs findChessboardCorners for all modes
        // that need the chessboard target detected.
        // ==========================================
        bool patternFound = false;
        if ((currentMode >= MODE_CALIBRATE && currentMode <= MODE_VIRTUAL_OBJECT)
            || currentMode == MODE_HIDE_TARGET
            || currentMode == MODE_CREATIVE_SCENE
            || currentMode == MODE_INTERACTIVE) {

            int flags = cv::CALIB_CB_ADAPTIVE_THRESH
                | cv::CALIB_CB_NORMALIZE_IMAGE
                | cv::CALIB_CB_FAST_CHECK;

            patternFound = cv::findChessboardCorners(gray, patternSize, corner_set, flags);

            if (patternFound) {
                cv::TermCriteria criteria(cv::TermCriteria::EPS | cv::TermCriteria::MAX_ITER, 30, 0.001);
                cv::cornerSubPix(gray, corner_set, cv::Size(11, 11), cv::Size(-1, -1), criteria);
            }
        }

        // ==========================================
        // STATE MACHINE: RENDER CURRENT MODE
        // ==========================================

        // --- Mode 0: Raw Video Feed ---
        if (currentMode == MODE_RAW_FEED) {
            cv::putText(frame, "MODE 0: Raw Feed", cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 2);
        }

        // ==========================================
        // TASKS 1 & 2: Calibration Data Collection
        // ==========================================
        else if (currentMode == MODE_CALIBRATE && patternFound) {
            cv::drawChessboardCorners(frame, patternSize, corner_set, patternFound);
            cv::putText(frame, "MODE 1: Calibrate | 's' to save | 'k' to calibrate", cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 255), 2);
            std::string frameInfo = "Saved Frames: " + std::to_string(framesSaved);
            cv::putText(frame, frameInfo, cv::Point(10, 60),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 255), 2);
        }

        // ==========================================
        // TASK 4: Live Pose Estimation (solvePnP)
        // ==========================================
        else if (currentMode == MODE_POSE_ESTIMATION && patternFound && isCalibrated) {
            cv::Mat rvec, tvec;
            cv::solvePnP(point_set, corner_set, cameraMatrix, distCoeffs, rvec, tvec);
            cv::drawChessboardCorners(frame, patternSize, corner_set, patternFound);

            std::cout << "\r[TASK 4] Rot: ["
                << std::fixed << std::setprecision(2)
                << rvec.at<double>(0) << ", "
                << rvec.at<double>(1) << ", "
                << rvec.at<double>(2) << "]  Trans: ["
                << tvec.at<double>(0) << ", "
                << tvec.at<double>(1) << ", "
                << tvec.at<double>(2) << "]  " << std::flush;

            std::stringstream ss;
            ss << "T: [" << std::fixed << std::setprecision(1)
                << tvec.at<double>(0) << ", "
                << tvec.at<double>(1) << ", "
                << tvec.at<double>(2) << "]";
            cv::putText(frame, "MODE 4: Pose Estimation", cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);
            cv::putText(frame, ss.str(), cv::Point(10, 60),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
        }

        // ==========================================
        // TASK 5: Project 3D Coordinate Axes
        // ==========================================
        else if (currentMode == MODE_3D_AXES && patternFound && isCalibrated) {
            cv::Mat rvec, tvec;
            cv::solvePnP(point_set, corner_set, cameraMatrix, distCoeffs, rvec, tvec);

            std::vector<cv::Point2f> axis2D;
            cv::projectPoints(axis3D, rvec, tvec, cameraMatrix, distCoeffs, axis2D);

            cv::arrowedLine(frame, axis2D[0], axis2D[1], cv::Scalar(0, 0, 255), 4);
            cv::arrowedLine(frame, axis2D[0], axis2D[2], cv::Scalar(0, 255, 0), 4);
            cv::arrowedLine(frame, axis2D[0], axis2D[3], cv::Scalar(255, 0, 0), 4);

            cv::putText(frame, "MODE 5: 3D Axes (R=X, G=Y, B=Z)", cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 0, 0), 2);
        }

        // ==========================================
        // TASK 6: Virtual Object (Floating House)
        // ==========================================
        else if (currentMode == MODE_VIRTUAL_OBJECT && patternFound && isCalibrated) {
            cv::Mat rvec, tvec;
            cv::solvePnP(point_set, corner_set, cameraMatrix, distCoeffs, rvec, tvec);

            std::vector<cv::Point2f> house2D;
            cv::projectPoints(house3D, rvec, tvec, cameraMatrix, distCoeffs, house2D);
            drawHouse(frame, house2D);

            cv::putText(frame, "MODE 6: Virtual Object (House)", cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 255), 2);
        }

        // ==========================================
        // TASK 7: Detect Robust Features (ORB)
        // ==========================================
        else if (currentMode == MODE_ROBUST_FEATURES) {
            std::vector<cv::KeyPoint> keypoints;
            orbDetector->detect(gray, keypoints);
            cv::drawKeypoints(frame, keypoints, frame, cv::Scalar(0, 255, 0),
                cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS);

            std::string kpInfo = "Keypoints: " + std::to_string(keypoints.size());
            cv::putText(frame, "MODE 7: ORB Features", cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);
            cv::putText(frame, kpInfo, cv::Point(10, 60),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
        }

        // ==========================================
        // EXTENSION 1: Hide Checkerboard + House
        //              with Shadow Casting
        // ------------------------------------------
        // 1. Warps a grass texture over the board to
        //    hide the checkerboard pattern.
        // 2. Projects the house's base footprint onto
        //    the ground plane (Z=0) as a dark semi-
        //    transparent shadow polygon.
        // 3. Draws the house wireframe on top.
        // The shadow is computed by taking each house
        // vertex and projecting it straight down to
        // Z=0, offset slightly in X/Y to simulate a
        // light source above and to the side.
        // ==========================================
        else if (currentMode == MODE_HIDE_TARGET && patternFound && isCalibrated) {
            // --- Step 1: Warp texture over checkerboard ---
            cv::Point2f topLeft = corner_set[0];
            cv::Point2f topRight = corner_set[patternSize.width - 1];
            cv::Point2f bottomRight = corner_set[patternSize.width * patternSize.height - 1];
            cv::Point2f bottomLeft = corner_set[patternSize.width * (patternSize.height - 1)];

            // Expand outward by ~1 square to cover the full board
            cv::Point2f expandTL = topLeft + (topLeft - corner_set[patternSize.width + 1]) * 0.5f;
            cv::Point2f expandTR = topRight + (topRight - corner_set[patternSize.width + (patternSize.width - 2)]) * 0.5f;
            cv::Point2f expandBR = bottomRight + (bottomRight - corner_set[(patternSize.height - 2) * patternSize.width + (patternSize.width - 2)]) * 0.5f;
            cv::Point2f expandBL = bottomLeft + (bottomLeft - corner_set[(patternSize.height - 2) * patternSize.width + 1]) * 0.5f;

            std::vector<cv::Point2f> texCorners = {
                cv::Point2f(0, 0),
                cv::Point2f((float)groundTexture.cols, 0),
                cv::Point2f((float)groundTexture.cols, (float)groundTexture.rows),
                cv::Point2f(0, (float)groundTexture.rows)
            };
            std::vector<cv::Point2f> dstCorners = { expandTL, expandTR, expandBR, expandBL };

            cv::Mat H = cv::findHomography(texCorners, dstCorners);
            cv::Mat warpedTexture;
            cv::warpPerspective(groundTexture, warpedTexture, H, frame.size());

            cv::Mat mask = cv::Mat::zeros(frame.size(), CV_8UC1);
            std::vector<cv::Point> boardPoly = {
                cv::Point((int)expandTL.x, (int)expandTL.y),
                cv::Point((int)expandTR.x, (int)expandTR.y),
                cv::Point((int)expandBR.x, (int)expandBR.y),
                cv::Point((int)expandBL.x, (int)expandBL.y)
            };
            cv::fillConvexPoly(mask, boardPoly, cv::Scalar(255));
            warpedTexture.copyTo(frame, mask);

            // --- Step 2: Compute pose ---
            cv::Mat rvec, tvec;
            cv::solvePnP(point_set, corner_set, cameraMatrix, distCoeffs, rvec, tvec);

            // --- Step 3: Project shadow onto the ground plane (Z=0) ---
            // The shadow is the house footprint projected down to Z=0,
            // with an offset simulating a light source at upper-left.
            float lightOffsetX = 0.8f;  // Light comes from the left
            float lightOffsetY = -0.5f; // Light comes from the front

            // Shadow points: for each house vertex, project to Z=0 with light offset
            std::vector<cv::Point3f> shadow3D;
            for (const auto& pt : house3D) {
                // Project to ground: flatten Z to 0, shift by light direction scaled by height
                float shadowX = pt.x + lightOffsetX * pt.z;
                float shadowY = pt.y + lightOffsetY * pt.z;
                shadow3D.push_back(cv::Point3f(shadowX, shadowY, 0.0f));
            }

            std::vector<cv::Point2f> shadow2D;
            cv::projectPoints(shadow3D, rvec, tvec, cameraMatrix, distCoeffs, shadow2D);

            // Draw shadow as a dark semi-transparent filled polygon
            // Use the base footprint (shadow of points 0-3) as the main shadow body
            // and the roof peak shadow (point 8) for the roof shadow
            cv::Mat overlay = frame.clone();

            // Shadow of the base (quadrilateral from shadow points 0-3)
            std::vector<cv::Point> shadowBase;
            for (int i = 0; i < 4; i++)
                shadowBase.push_back(cv::Point((int)shadow2D[i].x, (int)shadow2D[i].y));
            cv::fillConvexPoly(overlay, shadowBase, cv::Scalar(30, 30, 30));

            // Shadow of the top face (quadrilateral from shadow points 4-7)
            std::vector<cv::Point> shadowTop;
            for (int i = 4; i < 8; i++)
                shadowTop.push_back(cv::Point((int)shadow2D[i].x, (int)shadow2D[i].y));
            cv::fillConvexPoly(overlay, shadowTop, cv::Scalar(30, 30, 30));

            // Shadow of the roof (triangle from shadow points 4,5,8 and 6,7,8 etc.)
            // Simplified: draw a filled polygon connecting the top shadow + peak shadow
            std::vector<cv::Point> shadowRoof;
            for (int i = 4; i < 8; i++)
                shadowRoof.push_back(cv::Point((int)shadow2D[i].x, (int)shadow2D[i].y));
            shadowRoof.push_back(cv::Point((int)shadow2D[8].x, (int)shadow2D[8].y));
            cv::fillConvexPoly(overlay, shadowRoof, cv::Scalar(20, 20, 20));

            // Blend the shadow overlay with transparency (alpha = 0.5)
            double alpha = 0.5;
            cv::addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame);

            // --- Step 4: Draw the house wireframe on top ---
            std::vector<cv::Point2f> house2D;
            cv::projectPoints(house3D, rvec, tvec, cameraMatrix, distCoeffs, house2D);
            drawHouse(frame, house2D);

            cv::putText(frame, "EXT 1: Hidden Board + House + Shadow", cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);
        }

        // ==========================================
        // EXTENSION 2: Multiple Targets
        // ------------------------------------------
        // Detects two checkerboard targets by running
        // findChessboardCorners twice (masking out the
        // first detection). Each target gets a different
        // virtual object: house on #1, pyramid on #2.
        // ==========================================
        else if (currentMode == MODE_MULTI_TARGET && isCalibrated) {
            int flags = cv::CALIB_CB_ADAPTIVE_THRESH
                | cv::CALIB_CB_NORMALIZE_IMAGE
                | cv::CALIB_CB_FAST_CHECK;

            // --- Detect First Target ---
            std::vector<cv::Point2f> corners1;
            bool found1 = cv::findChessboardCorners(gray, patternSize, corners1, flags);

            if (found1) {
                cv::TermCriteria criteria(cv::TermCriteria::EPS | cv::TermCriteria::MAX_ITER, 30, 0.001);
                cv::cornerSubPix(gray, corners1, cv::Size(11, 11), cv::Size(-1, -1), criteria);

                // Draw house on first target
                cv::Mat rvec1, tvec1;
                cv::solvePnP(point_set, corners1, cameraMatrix, distCoeffs, rvec1, tvec1);

                std::vector<cv::Point2f> house2D;
                cv::projectPoints(house3D, rvec1, tvec1, cameraMatrix, distCoeffs, house2D);
                drawHouse(frame, house2D);
                cv::putText(frame, "Target 1: House", house2D[8],
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 255), 2);

                // --- Mask out first target and search for second ---
                cv::Mat grayMasked = gray.clone();
                cv::Rect boundingBox = cv::boundingRect(corners1);
                boundingBox.x = std::max(0, boundingBox.x - 20);
                boundingBox.y = std::max(0, boundingBox.y - 20);
                boundingBox.width = std::min(grayMasked.cols - boundingBox.x, boundingBox.width + 40);
                boundingBox.height = std::min(grayMasked.rows - boundingBox.y, boundingBox.height + 40);
                grayMasked(boundingBox) = 128;

                std::vector<cv::Point2f> corners2;
                bool found2 = cv::findChessboardCorners(grayMasked, patternSize, corners2, flags);

                if (found2) {
                    cv::cornerSubPix(gray, corners2, cv::Size(11, 11), cv::Size(-1, -1), criteria);

                    cv::Mat rvec2, tvec2;
                    cv::solvePnP(point_set, corners2, cameraMatrix, distCoeffs, rvec2, tvec2);

                    // Cyan pyramid on second target
                    std::vector<cv::Point3f> pyramid3D = {
                        cv::Point3f(2.0f, -1.0f, 0.0f),
                        cv::Point3f(6.0f, -1.0f, 0.0f),
                        cv::Point3f(6.0f, -4.0f, 0.0f),
                        cv::Point3f(2.0f, -4.0f, 0.0f),
                        cv::Point3f(4.0f, -2.5f, 3.5f)
                    };

                    std::vector<cv::Point2f> pyr2D;
                    cv::projectPoints(pyramid3D, rvec2, tvec2, cameraMatrix, distCoeffs, pyr2D);

                    cv::Scalar pyrColor(255, 255, 0);
                    for (int i = 0; i < 4; i++)
                        cv::line(frame, pyr2D[i], pyr2D[(i + 1) % 4], pyrColor, 3);
                    for (int i = 0; i < 4; i++)
                        cv::line(frame, pyr2D[i], pyr2D[4], pyrColor, 3);

                    cv::putText(frame, "Target 2: Pyramid", pyr2D[4],
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 0), 2);
                }
            }

            std::string targetInfo = found1 ? "Target(s) Detected" : "No Target Found";
            cv::putText(frame, "EXT 2: Multi-Target | " + targetInfo, cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 0), 2);
        }

        // ==========================================
        // EXTENSION 3: Creative Animated Scene
        // ------------------------------------------
        // A medieval castle with three towers, connecting
        // walls, a flag pole with red flag, and an
        // orbiting diamond animated via the frame counter.
        // ==========================================
        else if (currentMode == MODE_CREATIVE_SCENE && patternFound && isCalibrated) {
            cv::Mat rvec, tvec;
            cv::solvePnP(point_set, corner_set, cameraMatrix, distCoeffs, rvec, tvec);

            float t = frameCounter * 0.05f;
            float orbitRadius = 3.0f;
            float orbitHeight = 4.0f + 1.0f * sin(t * 0.5f);
            float orbitX = 4.0f + orbitRadius * cos(t);
            float orbitY = -3.0f + orbitRadius * sin(t);

            std::vector<cv::Point3f> scene3D;

            // Main Tower (0-7) + Roof Peak (8)
            scene3D.push_back(cv::Point3f(2.5f, -1.5f, 0.0f));
            scene3D.push_back(cv::Point3f(5.5f, -1.5f, 0.0f));
            scene3D.push_back(cv::Point3f(5.5f, -4.5f, 0.0f));
            scene3D.push_back(cv::Point3f(2.5f, -4.5f, 0.0f));
            scene3D.push_back(cv::Point3f(2.5f, -1.5f, 5.0f));
            scene3D.push_back(cv::Point3f(5.5f, -1.5f, 5.0f));
            scene3D.push_back(cv::Point3f(5.5f, -4.5f, 5.0f));
            scene3D.push_back(cv::Point3f(2.5f, -4.5f, 5.0f));
            scene3D.push_back(cv::Point3f(4.0f, -3.0f, 7.0f));

            // Left Tower (9-16)
            scene3D.push_back(cv::Point3f(0.0f, -1.5f, 0.0f));
            scene3D.push_back(cv::Point3f(2.0f, -1.5f, 0.0f));
            scene3D.push_back(cv::Point3f(2.0f, -3.5f, 0.0f));
            scene3D.push_back(cv::Point3f(0.0f, -3.5f, 0.0f));
            scene3D.push_back(cv::Point3f(0.0f, -1.5f, 3.5f));
            scene3D.push_back(cv::Point3f(2.0f, -1.5f, 3.5f));
            scene3D.push_back(cv::Point3f(2.0f, -3.5f, 3.5f));
            scene3D.push_back(cv::Point3f(0.0f, -3.5f, 3.5f));

            // Right Tower (17-24)
            scene3D.push_back(cv::Point3f(6.0f, -1.5f, 0.0f));
            scene3D.push_back(cv::Point3f(8.0f, -1.5f, 0.0f));
            scene3D.push_back(cv::Point3f(8.0f, -3.5f, 0.0f));
            scene3D.push_back(cv::Point3f(6.0f, -3.5f, 0.0f));
            scene3D.push_back(cv::Point3f(6.0f, -1.5f, 3.5f));
            scene3D.push_back(cv::Point3f(8.0f, -1.5f, 3.5f));
            scene3D.push_back(cv::Point3f(8.0f, -3.5f, 3.5f));
            scene3D.push_back(cv::Point3f(6.0f, -3.5f, 3.5f));

            // Flag Pole (25-26) + Flag Triangle (27-29)
            scene3D.push_back(cv::Point3f(4.0f, -3.0f, 7.0f));
            scene3D.push_back(cv::Point3f(4.0f, -3.0f, 8.5f));
            scene3D.push_back(cv::Point3f(4.0f, -3.0f, 8.5f));
            scene3D.push_back(cv::Point3f(5.0f, -3.0f, 8.0f));
            scene3D.push_back(cv::Point3f(4.0f, -3.0f, 7.5f));

            // Orbiting Diamond (30-36)
            float oZ = orbitHeight;
            scene3D.push_back(cv::Point3f(orbitX, orbitY, oZ));
            scene3D.push_back(cv::Point3f(orbitX + 0.3f, orbitY, oZ));
            scene3D.push_back(cv::Point3f(orbitX - 0.3f, orbitY, oZ));
            scene3D.push_back(cv::Point3f(orbitX, orbitY - 0.3f, oZ));
            scene3D.push_back(cv::Point3f(orbitX, orbitY + 0.3f, oZ));
            scene3D.push_back(cv::Point3f(orbitX, orbitY, oZ + 0.4f));
            scene3D.push_back(cv::Point3f(orbitX, orbitY, oZ - 0.4f));

            std::vector<cv::Point2f> scene2D;
            cv::projectPoints(scene3D, rvec, tvec, cameraMatrix, distCoeffs, scene2D);

            // Main Tower
            cv::Scalar stoneColor(180, 180, 180);
            drawWireBox(frame, scene2D, 0, stoneColor, 2);
            for (int i = 4; i < 8; i++)
                cv::line(frame, scene2D[i], scene2D[8], cv::Scalar(0, 100, 200), 2);

            // Left & Right Towers
            cv::Scalar darkStone(140, 140, 140);
            drawWireBox(frame, scene2D, 9, darkStone, 2);
            drawWireBox(frame, scene2D, 17, darkStone, 2);

            // Connecting Walls
            cv::Scalar wallColor(160, 160, 160);
            cv::line(frame, scene2D[14], scene2D[4], wallColor, 2);
            cv::line(frame, scene2D[15], scene2D[7], wallColor, 2);
            cv::line(frame, scene2D[5], scene2D[21], wallColor, 2);
            cv::line(frame, scene2D[6], scene2D[24], wallColor, 2);

            // Flag
            cv::line(frame, scene2D[25], scene2D[26], cv::Scalar(100, 100, 100), 2);
            cv::line(frame, scene2D[27], scene2D[28], cv::Scalar(0, 0, 255), 2);
            cv::line(frame, scene2D[28], scene2D[29], cv::Scalar(0, 0, 255), 2);
            cv::line(frame, scene2D[29], scene2D[27], cv::Scalar(0, 0, 255), 2);

            // Orbiting Diamond
            cv::Scalar orbitColor(0, 255, 100);
            cv::line(frame, scene2D[31], scene2D[32], orbitColor, 2);
            cv::line(frame, scene2D[33], scene2D[34], orbitColor, 2);
            for (int i = 31; i <= 34; i++) {
                cv::line(frame, scene2D[i], scene2D[35], orbitColor, 2);
                cv::line(frame, scene2D[i], scene2D[36], orbitColor, 2);
            }

            cv::putText(frame, "EXT 3: Animated Castle Scene", cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(180, 180, 180), 2);
        }

        // ==========================================
        // EXTENSION 4: Interactive Object
        // ------------------------------------------
        // A virtual object whose position and rotation
        // are controlled in real time via keyboard:
        //   W/S: Move along Y axis (forward/backward)
        //   A/D: Move along X axis (left/right)
        //   R/F: Move along Z axis (up/down)
        //   Left/Right arrows: Rotate around Z axis
        //
        // The object is a diamond/gem shape that the
        // user can freely position anywhere on or above
        // the board. Position and rotation are shown
        // on-screen as a HUD overlay.
        // ==========================================
        else if (currentMode == MODE_INTERACTIVE && patternFound && isCalibrated) {
            cv::Mat rvec, tvec;
            cv::solvePnP(point_set, corner_set, cameraMatrix, distCoeffs, rvec, tvec);

            // Convert rotation angle to radians
            float rad = interRotZ * (float)CV_PI / 180.0f;
            float cosR = cos(rad);
            float sinR = sin(rad);

            // Define a gem/diamond shape centered at (0,0,0) then transform
            // The gem has a square middle ring, top point, and bottom point
            float s = 0.8f; // Half-size of the middle ring
            std::vector<cv::Point3f> localPts = {
                // Middle ring (Z = 0 relative to center)
                cv::Point3f(s,  0,  0),   // 0: Right
                cv::Point3f(0, -s,  0),   // 1: Front
                cv::Point3f(-s,  0,  0),   // 2: Left
                cv::Point3f(0,  s,  0),   // 3: Back
                // Top and bottom points
                cv::Point3f(0,  0,  1.2f), // 4: Top apex
                cv::Point3f(0,  0, -0.8f)  // 5: Bottom apex
            };

            // Apply rotation around Z and translate to interactive position
            std::vector<cv::Point3f> gem3D;
            for (const auto& p : localPts) {
                float rx = p.x * cosR - p.y * sinR;
                float ry = p.x * sinR + p.y * cosR;
                gem3D.push_back(cv::Point3f(rx + interX, ry + interY, p.z + interZ));
            }

            // Also create a shadow on the ground plane (Z=0)
            std::vector<cv::Point3f> gemShadow3D;
            for (const auto& p : gem3D) {
                gemShadow3D.push_back(cv::Point3f(p.x + 0.3f * p.z, p.y - 0.2f * p.z, 0.0f));
            }

            // Project gem and shadow
            std::vector<cv::Point2f> gem2D, shadow2D;
            cv::projectPoints(gem3D, rvec, tvec, cameraMatrix, distCoeffs, gem2D);
            cv::projectPoints(gemShadow3D, rvec, tvec, cameraMatrix, distCoeffs, shadow2D);

            // Draw shadow (dark, semi-transparent ring on ground)
            cv::Mat overlay = frame.clone();
            std::vector<cv::Point> shadowPoly;
            for (int i = 0; i < 4; i++)
                shadowPoly.push_back(cv::Point((int)shadow2D[i].x, (int)shadow2D[i].y));
            cv::fillConvexPoly(overlay, shadowPoly, cv::Scalar(40, 40, 40));
            cv::addWeighted(overlay, 0.4, frame, 0.6, 0, frame);

            // Draw gem wireframe
            cv::Scalar gemColor(255, 100, 255);   // Purple/pink
            cv::Scalar edgeColor(200, 200, 255);   // Light blue edges

            // Middle ring edges
            for (int i = 0; i < 4; i++)
                cv::line(frame, gem2D[i], gem2D[(i + 1) % 4], edgeColor, 2);

            // Top pyramid edges (ring to top apex)
            for (int i = 0; i < 4; i++)
                cv::line(frame, gem2D[i], gem2D[4], gemColor, 2);

            // Bottom pyramid edges (ring to bottom apex)
            for (int i = 0; i < 4; i++)
                cv::line(frame, gem2D[i], gem2D[5], cv::Scalar(150, 50, 150), 2);

            // HUD: Display current position and rotation
            cv::putText(frame, "EXT 4: Interactive Object", cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 100, 255), 2);

            std::stringstream hud;
            hud << std::fixed << std::setprecision(1)
                << "Pos: (" << interX << ", " << interY << ", " << interZ
                << ")  Rot: " << (int)interRotZ << " deg";
            cv::putText(frame, hud.str(), cv::Point(10, 60),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);

            cv::putText(frame, "WASD=Move  R/F=Up/Down  Arrows=Rotate", cv::Point(10, frame.rows - 15),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(200, 200, 200), 1);
        }

        // --- Error Message: Calibration Required ---
        if ((currentMode == MODE_POSE_ESTIMATION ||
            currentMode == MODE_3D_AXES ||
            currentMode == MODE_VIRTUAL_OBJECT ||
            currentMode == MODE_HIDE_TARGET ||
            currentMode == MODE_MULTI_TARGET ||
            currentMode == MODE_CREATIVE_SCENE ||
            currentMode == MODE_INTERACTIVE) && !isCalibrated) {
            cv::putText(frame, "ERROR: No calibration found! Run Mode 1 first.",
                cv::Point(10, 60), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 255), 2);
        }

        cv::imshow("Augmented Reality System", frame);

        // ==========================================
        // USER INPUT HANDLING
        // ------------------------------------------
        // Routes keypresses to Tasks, Modes, and
        // Extension 4 interactive controls.
        // ==========================================
        // Use waitKeyEx to capture arrow keys (full int key codes)
        int rawKey = cv::waitKeyEx(30);
        char key = (char)(rawKey & 0xFF);

        // --- Arrow Key Rotation (Extension 4, processed first) ---
        if (currentMode == MODE_INTERACTIVE) {
            if (rawKey == 2424832) interRotZ -= rotStep;  // Left arrow  -> rotate left
            if (rawKey == 2555904) interRotZ += rotStep;  // Right arrow -> rotate right
        }

        if (key == 'q' || key == 27) break;

        // --- Mode Switching ---
        else if (key == '0') {
            currentMode = MODE_RAW_FEED;
            std::cout << "\nSwitched to Mode 0: Raw Feed" << std::endl;
        }
        else if (key == '1') {
            currentMode = MODE_CALIBRATE;
            std::cout << "\nSwitched to Mode 1: Calibration" << std::endl;
        }
        else if (key == '4') {
            currentMode = MODE_POSE_ESTIMATION;
            isCalibrated = loadCalibration(cameraMatrix, distCoeffs);
            std::cout << "\nSwitched to Mode 4: Pose Estimation" << std::endl;
        }
        else if (key == '5') {
            currentMode = MODE_3D_AXES;
            isCalibrated = loadCalibration(cameraMatrix, distCoeffs);
            std::cout << "\nSwitched to Mode 5: 3D Axes" << std::endl;
        }
        else if (key == '6') {
            currentMode = MODE_VIRTUAL_OBJECT;
            isCalibrated = loadCalibration(cameraMatrix, distCoeffs);
            std::cout << "\nSwitched to Mode 6: Virtual Object" << std::endl;
        }
        else if (key == '7') {
            currentMode = MODE_ROBUST_FEATURES;
            std::cout << "\nSwitched to Mode 7: ORB Features" << std::endl;
        }
        else if (key == '8') {
            currentMode = MODE_HIDE_TARGET;
            isCalibrated = loadCalibration(cameraMatrix, distCoeffs);
            std::cout << "\nSwitched to Mode 8: Hide Board + Shadow (Extension 1)" << std::endl;
        }
        else if (key == '9') {
            currentMode = MODE_MULTI_TARGET;
            isCalibrated = loadCalibration(cameraMatrix, distCoeffs);
            std::cout << "\nSwitched to Mode 9: Multi-Target (Extension 2)" << std::endl;
        }
        else if (key == 'c' || key == 'C') {
            currentMode = MODE_CREATIVE_SCENE;
            isCalibrated = loadCalibration(cameraMatrix, distCoeffs);
            std::cout << "\nSwitched to Mode C: Animated Castle (Extension 3)" << std::endl;
        }
        else if (key == 'i' || key == 'I') {
            currentMode = MODE_INTERACTIVE;
            isCalibrated = loadCalibration(cameraMatrix, distCoeffs);
            std::cout << "\nSwitched to Mode I: Interactive Object (Extension 4)" << std::endl;
            std::cout << "  Controls: W/S=Forward/Back, A/D=Left/Right, R/F=Up/Down, Arrows=Rotate\n" << std::endl;
        }

        // ==========================================
        // EXTENSION 4: Interactive Object Controls
        // ------------------------------------------
        // Only processed when in interactive mode.
        // Uses WASD for XY movement, R/F for Z,
        // and arrow keys for rotation around Z.
        // ==========================================
        if (currentMode == MODE_INTERACTIVE) {
            if (key == 'w' || key == 'W')  interY += moveStep;  // Backward (positive Y)
            if (key == 's' && currentMode == MODE_INTERACTIVE) { interY -= moveStep; } // Forward (negative Y)
            if (key == 'a' || key == 'A')  interX -= moveStep;  // Left
            if (key == 'd' || key == 'D')  interX += moveStep;  // Right
            if (key == 'r' || key == 'R')  interZ += moveStep;  // Up
            if (key == 'f' || key == 'F')  interZ = std::max(0.0f, interZ - moveStep); // Down (clamped to ground)

            // Arrow keys: OpenCV waitKey returns special keys as full int
            // Use waitKeyEx instead to capture arrow keys reliably on Windows
            // Left=2424832, Right=2555904, Up=2490368, Down=2621440
            // These are handled separately below
        }

        // ==========================================
        // TASK 2: Save Calibration Frame ('s')
        // ------------------------------------------
        // In calibration mode, saves corners + world
        // points. In other modes, saves a screenshot.
        // Note: In interactive mode, 's' moves the
        // object backward instead of saving.
        // ==========================================
        if (key == 's' || key == 'S') {
            if (currentMode == MODE_INTERACTIVE) {
                // 's' is used for movement in interactive mode — do nothing here
            }
            else if (currentMode == MODE_CALIBRATE && patternFound) {
                corner_list.push_back(corner_set);
                point_list.push_back(point_set);
                framesSaved++;
                std::string filename = "calib_" + std::to_string(framesSaved) + ".jpg";
                cv::imwrite(filename, frame);
                std::cout << "Saved calibration frame " << framesSaved
                    << " (" << filename << ")" << std::endl;
            }
            else {
                screenshotCount++;
                std::string filename = "screenshot_" + std::to_string(screenshotCount) + ".jpg";
                cv::imwrite(filename, frame);
                std::cout << "\nSaved screenshot to '" << filename << "'" << std::endl;
            }
        }

        // ==========================================
        // TASK 3: Run Calibration Math ('k')
        // ==========================================
        if (key == 'k' || key == 'K') {
            if (currentMode == MODE_CALIBRATE && framesSaved >= 5) {
                std::cout << "\n--- Running Camera Calibration ---" << std::endl;

                cv::Mat tempCamMat = cv::Mat::eye(3, 3, CV_64FC1);
                tempCamMat.at<double>(0, 2) = 640.0 / 2.0;
                tempCamMat.at<double>(1, 2) = 480.0 / 2.0;

                cv::Mat tempDist = cv::Mat::zeros(5, 1, CV_64FC1);
                std::vector<cv::Mat> rvecs, tvecs;

                double reprojError = cv::calibrateCamera(
                    point_list, corner_list, cv::Size(640, 480),
                    tempCamMat, tempDist, rvecs, tvecs,
                    cv::CALIB_FIX_ASPECT_RATIO
                );

                std::cout << "\nCamera Matrix:\n" << tempCamMat << std::endl;
                std::cout << "\nDistortion Coefficients:\n" << tempDist << std::endl;
                std::cout << "\nRe-projection Error: " << reprojError << " pixels" << std::endl;

                cv::FileStorage fs("droidcam_calibration.yml", cv::FileStorage::WRITE);
                fs << "camera_matrix" << tempCamMat;
                fs << "distortion_coefficients" << tempDist;
                fs.release();

                std::cout << "Calibration saved to 'droidcam_calibration.yml'" << std::endl;
                std::cout << "--- Calibration Complete ---\n" << std::endl;

                isCalibrated = loadCalibration(cameraMatrix, distCoeffs);
            }
            else if (currentMode == MODE_CALIBRATE && framesSaved < 5) {
                std::cout << "\n[ERROR] Need at least 5 calibration frames. Currently have: "
                    << framesSaved << std::endl;
            }
        }
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}