/*
 * Project 1: Video-special effects
 * Author:  Mayank Goud Polagoni
 * Date:    01/26/2026
 * File:    vidDisplay.cpp
 *
 * Description:
 * Main entry point for the video processing application. Includes
 * filters, face detection, AI depth effects, and the interactive
 * glasses extension using hand gestures.
 */

#include <iostream>
#include <fstream> 
#include <string>  
#include <vector>
#include <opencv2/opencv.hpp>
#include "filter.h"
#include "faceDetect.h"
#include "DA2Network.hpp"

 // Helper function to find a unique filename
std::string getUniqueFilename(std::string baseName, std::string extension) {
    std::string filename = baseName + extension;
    std::ifstream f(filename.c_str());

    // If file exists, try image1, image2, etc.
    int i = 1;
    while (f.good()) {
        f.close();
        filename = baseName + std::to_string(i) + extension;
        f.open(filename.c_str());
        i++;
    }
    f.close();
    return filename;
}

int main(int argc, char* argv[]) {
    // Task 2: Live Video Initialization
    cv::VideoCapture* capdev = new cv::VideoCapture(0);
    if (!capdev->isOpened()) {
        printf("Error: Unable to open video device\n");
        return -1;
    }

    cv::Size refS((int)capdev->get(cv::CAP_PROP_FRAME_WIDTH),
        (int)capdev->get(cv::CAP_PROP_FRAME_HEIGHT));
    printf("Video resolution: %d x %d\n", refS.width, refS.height);

    cv::namedWindow("Video", 1);
    cv::Mat frame, dest;

    // --- SETUP: Load Assets ---

    // 1. Load Background Image (For Task 12)
    cv::Mat bgImage = cv::imread("background.jpg");
    if (bgImage.empty()) {
        printf("Warning: 'background.jpg' not found. Virtual background will be black.\n");
        bgImage = cv::Mat::zeros(refS, CV_8UC3);
    }
    else {
        printf("Background image loaded successfully.\n");
    }

    // 2. Load Glasses Image (For Extension)
    cv::Mat glassesImg = cv::imread("glasses.png", cv::IMREAD_UNCHANGED);
    if (glassesImg.empty()) {
        printf("Warning: 'glasses.png' not found. Glasses effect will not work.\n");
    }
    else {
        // Prevent crash if image lacks alpha channel
        if (glassesImg.channels() == 3) {
            cv::cvtColor(glassesImg, glassesImg, cv::COLOR_BGR2BGRA);
            printf("Notice: Converted glasses.png to 4 channels (BGRA).\n");
        }
    }

    // 3. Initialize Depth Anything Network (For Task 11)
    DA2Network* daNet = nullptr;
    try {
        daNet = new DA2Network("model_fp16.onnx");
        printf("AI Model loaded successfully.\n");
    }
    catch (const std::exception& e) {
        printf("Warning: Failed to load AI model. Depth effects will be disabled.\nError: %s\n", e.what());
    }

    // --- STATE VARIABLES ---

    // Recording State
    cv::VideoWriter videoWriter;
    bool isRecording = false;

    // Glasses Extension State (Hand Gesture)
    bool glassesEnabled = false;   // Are glasses currently ON?
    bool handWasPresent = false;   // Previous frame state of hand detection
    int cooldownTimer = 0;         // Debounce timer

    // UI Controls
    char key = 'n';
    bool faceDetectOn = false;

    printf("\n--- COMMANDS ---\n");
    printf(" [n] Task 2: Normal Video\n");
    printf(" [g] Task 3: Gray (OpenCV)\n");
    printf(" [h] Task 4: Gray (Custom)\n");
    printf(" [p] Task 5: Sepia Tone\n");
    printf(" [b] Task 6: 5x5 Blur\n");
    printf(" [x] Task 7a: Sobel X\n");
    printf(" [y] Task 7b: Sobel Y\n");
    printf(" [m] Task 8: Magnitude\n");
    printf(" [l] Task 9: Quantize\n");
    printf(" [f] Task 10: Toggle Faces\n");
    printf(" [d] Task 11a: Depth Heatmap\n");
    printf(" [k] Task 11b: Bokeh Effect\n");
    printf(" [1] Task 12a: Negative\n");
    printf(" [2] Task 12b: Virtual BG\n");
    printf(" [3] Task 12c: Pencil Sketch\n");
    printf(" [o] Extension: Interactive Glasses (Show Hand to toggle)\n");
    printf(" [s] Save Image\n");
    printf(" [v] Start Recording (.mp4)\n");
    printf(" [0] Stop Recording\n");
    printf(" [q] Quit\n\n");

    // --- MAIN PROCESSING LOOP ---
    for (;;) {
        *capdev >> frame;
        if (frame.empty()) {
            printf("Stream ended.\n");
            break;
        }

        // Task 2: Normal Video
        if (key == 'n') {
            frame.copyTo(dest);
        }
        // Task 3: OpenCV Greyscale
        else if (key == 'g') {
            cv::Mat gray;
            cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
            cv::cvtColor(gray, dest, cv::COLOR_GRAY2BGR);
        }
        // Task 4: Custom Greyscale
        else if (key == 'h') {
            greyscale(frame, dest);
        }
        // Task 5: Sepia Tone
        else if (key == 'p') {
            sepia(frame, dest);
        }
        // Task 6: 5x5 Blur (With Timing)
        else if (key == 'b') {
            double t = (double)cv::getTickCount();
            //blur5x5_1(frame, dest);
            blur5x5_2(frame, dest);
            t = ((double)cv::getTickCount() - t) / cv::getTickFrequency();
            printf("Blur Time: %.4f sec\n", t);
        }
        // Task 7: Sobel X
        else if (key == 'x') {
            cv::Mat sobelX;
            sobelX3x3(frame, sobelX);
            cv::convertScaleAbs(sobelX, dest);
        }
        // Task 7: Sobel Y
        else if (key == 'y') {
            cv::Mat sobelY;
            sobelY3x3(frame, sobelY);
            cv::convertScaleAbs(sobelY, dest);
        }
        // Task 8: Gradient Magnitude
        else if (key == 'm') {
            cv::Mat sx, sy;
            sobelX3x3(frame, sx);
            sobelY3x3(frame, sy);
            magnitude(sx, sy, dest);
        }
        // Task 9: Blur & Quantize
        else if (key == 'l') {
            blurQuantize(frame, dest, 10);
        }
        // Task 11a: Depth Heatmap
        else if (key == 'd' && daNet) {
            daNet->set_input(frame, 0.5f);
            cv::Mat depthMap;
            daNet->run_network(depthMap, frame.size());
            cv::applyColorMap(depthMap, dest, cv::COLORMAP_INFERNO);
        }
        // Task 11b: Bokeh Effect
        else if (key == 'k' && daNet) {
            daNet->set_input(frame, 0.5f);
            cv::Mat depthMap;
            daNet->run_network(depthMap, frame.size());
            cv::Mat blurredFrame;
            blur5x5_2(frame, blurredFrame);
            dest = frame.clone();
            for (int i = 0; i < frame.rows; i++) {
                unsigned char* dPtr = depthMap.ptr<unsigned char>(i);
                cv::Vec3b* dstPtr = dest.ptr<cv::Vec3b>(i);
                cv::Vec3b* blurPtr = blurredFrame.ptr<cv::Vec3b>(i);
                for (int j = 0; j < frame.cols; j++) {
                    if (dPtr[j] < 100) dstPtr[j] = blurPtr[j];
                }
            }
        }
        // Task 12a: Negative Image
        else if (key == '1') {
            negativeImage(frame, dest);
        }
        // Task 12b: Virtual Background
        else if (key == '2' && daNet) {
            daNet->set_input(frame, 0.5f);
            cv::Mat depthMap;
            daNet->run_network(depthMap, frame.size());
            cv::normalize(depthMap, depthMap, 0, 255, cv::NORM_MINMAX, CV_8U);
            replaceBackground(frame, dest, depthMap, bgImage);
        }
        // Task 12c: Pencil Sketch
        else if (key == '3') {
            pencilSketch(frame, dest);
        }
        // EXTENSION: Interactive Glasses (Toggle with Hand Gesture)
        else if (key == 'o') {
            frame.copyTo(dest); // Start with clean frame

            // 1. Detect Faces
            cv::Mat gray;
            cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
            std::vector<cv::Rect> faces;
            detectFaces(gray, faces);

            if (faces.size() > 0) {
                // Clamp face rect to screen bounds
                cv::Rect face = faces[0] & cv::Rect(0, 0, frame.cols, frame.rows);

                // Only proceed if the face is still valid after clamping
                if (face.width > 0 && face.height > 0) {

                    // 2. Check for Hand Gesture
                    bool handNowPresent = detectHandGesture(frame, face);

                    // 3. State Machine: Toggle only on "Rising Edge"
                    if (handNowPresent && !handWasPresent && cooldownTimer == 0) {
                        glassesEnabled = !glassesEnabled;
                        cooldownTimer = 30; // Lock for ~1.5 sec
                        printf("Hand Gesture Detected! Glasses: %s\n", glassesEnabled ? "ON" : "OFF");
                    }

                    // Update History
                    handWasPresent = handNowPresent;
                    if (cooldownTimer > 0) cooldownTimer--;

                    // 4. Draw Glasses if Enabled
                    if (glassesEnabled && !glassesImg.empty()) {
                        overlayGlasses(dest, glassesImg, face);
                    }

                    // Draw debugging box (Blue = Normal, Green = Hand Detected)
                    cv::Scalar boxColor = handNowPresent ? cv::Scalar(0, 255, 0) : cv::Scalar(255, 0, 0);
                    cv::rectangle(dest, face, boxColor, 2);

                    if (handNowPresent && cooldownTimer > 0) {
                        cv::putText(dest, "Toggle Locked...", cv::Point(10, 60), cv::FONT_HERSHEY_PLAIN, 1.0, cv::Scalar(0, 255, 255), 1);
                    }
                }
            }
        }

        // Task 10: Face Detection Overlay (General Toggle)
        if (faceDetectOn && key != 'o') {
            cv::Mat gray;
            cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
            std::vector<cv::Rect> faces;
            detectFaces(gray, faces);
            drawBoxes(dest, faces);
            cv::putText(dest, "Face Detect ON", cv::Point(10, 30),
                cv::FONT_HERSHEY_PLAIN, 1.2, cv::Scalar(0, 255, 0), 2);
        }

        // EXTENSION: Recording Logic
        if (isRecording) {
            cv::circle(dest, cv::Point(30, 30), 10, cv::Scalar(0, 0, 255), -1);
            cv::putText(dest, "REC", cv::Point(50, 40),
                cv::FONT_HERSHEY_PLAIN, 1.5, cv::Scalar(0, 0, 255), 2);

            if (videoWriter.isOpened()) {
                videoWriter.write(dest);
            }
        }

        // Display
        cv::imshow("Video", dest);

        // Input Handling
        char c = cv::waitKey(10);
        if (c == 'q') break;
        // CHANGE 1: SAVE IMAGE LOGIC (Doesn't replace existing files)
        else if (c == 's') {
            std::string filename = getUniqueFilename("image", ".jpg");
            cv::imwrite(filename, dest);
            printf("Image saved as: %s\n", filename.c_str());
        }
        else if (c == 'f') { faceDetectOn = !faceDetectOn; printf("Face Detection: %s\n", faceDetectOn ? "ON" : "OFF"); }
        // CHANGE 2: SAVE VIDEO LOGIC (Uses .mp4 and mp4v codec)
        else if (c == 'v') {
            if (!isRecording) {
                isRecording = true;
                // Changed extension to .mp4 and codec to mp4v
                videoWriter.open("my_extension_video.mp4",
                    cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                    15.0, frame.size(), true);
                printf(">>> Recording STARTED (my_extension_video.mp4)\n");
            }
        }
        else if (c == '0') {
            if (isRecording) {
                isRecording = false;
                videoWriter.release();
                printf(">>> Recording STOPPED\n");
            }
        }
        else if (c != -1) { key = c; printf("Filter changed: %c\n", key); }
    }

    if (daNet) delete daNet;
    delete capdev;
    return 0;
}