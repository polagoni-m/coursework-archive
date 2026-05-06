/*
 * Project 3: Real-time 2-D Object Recognition
 * Author:  Mayank Goud Polagoni
 * File:    main.cpp
 *
 * Description:
 * Main application loop for real-time video processing, feature extraction,
 * and classification. Handles the user interface, keyboard controls,
 * batch evaluations, and the auto-learn extension for unknown objects.
 */

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include <string>
#include <vector>
#include <map>
#include <iomanip>
#include <algorithm>

#include "filters.h"
#include "features.h"
#include "database.h"

using namespace cv;
using namespace std;

// ==========================================
// DISPLAY MODES ENUMERATION
// Maps the user's current UI state to the 
// specific processing tasks being rendered.
// ==========================================
enum DisplayMode {
    MODE_ORIGINAL = 0,
    MODE_THRESHOLD = 1,
    MODE_CLEANED = 2,
    MODE_REGIONS = 3,
    MODE_BASELINE_FEATURES = 4,
    MODE_BASELINE_CLASSIFY = 5,
    MODE_CNN_FEATURES = 6,
    MODE_CNN_CLASSIFY = 7,
    MODE_HU_FEATURES = 10,
    MODE_HU_CLASSIFY = 11
};

// ==========================================
// TASK 7: Evaluate the performance of your system (Batch Mode)
// ------------------------------------------
// Automated batch evaluation function. It reads all images in a directory,
// processes them through the active pipeline (Baseline, CNN, or Hu Moments),
// and builds a confusion matrix of true vs. predicted labels.
// ==========================================
void runBatchTask(vector<ObjectRecord>& db, vector<double>& std_devs, cv::dnn::Net* net, bool use_cnn, bool use_hu_moments, string title) {
    vector<String> file_paths;
    glob("test_images/*.jpeg", file_paths, false);
    if (file_paths.empty()) { cout << "\n[ERROR] No images found in 'test_images' folder." << endl; return; }

    cout << "\n=== Running " << title << " Batch Evaluation ===" << endl;
    map<string, map<string, int>> confusion_matrix;
    vector<string> unique_labels;
    int success_count = 0;

    for (const auto& filepath : file_paths) {
        // Extract true label from the filename (e.g., "Coin_1.jpeg" -> "Coin")
        size_t last_slash = filepath.find_last_of("/\\");
        string filename = (last_slash == string::npos) ? filepath : filepath.substr(last_slash + 1);
        size_t last_underscore = filename.find_last_of('_');
        string true_label = (last_underscore == string::npos) ? "Unknown" : filename.substr(0, last_underscore);

        if (find(unique_labels.begin(), unique_labels.end(), true_label) == unique_labels.end()) unique_labels.push_back(true_label);

        Mat img = imread(filepath);
        if (img.empty()) continue;

        // Standardize image size and add a white border to handle edge-touching regions
        resize(img, img, Size(640, 480));
        copyMakeBorder(img, img, 10, 10, 10, 10, BORDER_CONSTANT, Scalar(255, 255, 255));

        Mat gray, blurred, binary, cleaned_binary, dummy_features_output;
        vector<double> features;

        // --- Execute Preprocessing Pipeline (Tasks 1 & 2) ---
        cvtColor(img, gray, COLOR_BGR2GRAY);
        GaussianBlur(gray, blurred, Size(5, 5), 0);
        customIsodataThreshold(blurred, binary);
        cleanUpBinary(binary, cleaned_binary);

        // --- Extract Features (Tasks 4, 9, or Ext 2) ---
        computeAndDrawFeatures(cleaned_binary, img, dummy_features_output, features, {}, {}, net, use_cnn, use_hu_moments);

        if (features.empty()) { cout << "[Warning] No object detected in " << filename << endl; continue; }

        // --- Classify (Task 6 or 9) ---
        string predicted;
        if (use_cnn) predicted = classifyFeatureVectorSSD(features, db);
        else predicted = classifyFeatureVector(features, db, std_devs);

        cout << "Image: " << filename << " -> Detected: " << predicted << endl;

        if (predicted != "Unknown" && find(unique_labels.begin(), unique_labels.end(), predicted) == unique_labels.end()) unique_labels.push_back(predicted);

        // Record the result for the confusion matrix
        confusion_matrix[true_label][predicted]++;
        if (predicted == true_label) success_count++;
    }

    // --- Render Confusion Matrix ---
    cout << "\n================= CONFUSION MATRIX =================" << endl;
    cout << setw(12) << "True \\ Pred" << " |";
    for (const string& lbl : unique_labels) cout << setw(10) << lbl;
    cout << "\n" << string(15 + (unique_labels.size() * 10), '-') << "\n";

    for (const string& true_lbl : unique_labels) {
        cout << setw(12) << true_lbl << " |";
        for (const string& pred_lbl : unique_labels) cout << setw(10) << confusion_matrix[true_lbl][pred_lbl];
        cout << "\n";
    }
    cout << "====================================================\n";
    cout << "Accuracy: " << success_count << " / " << file_paths.size() << " images correctly classified.\n" << endl;
}

// ==========================================
// MAIN EVENT LOOP & USER INTERFACE
// ==========================================
int main() {
    // TASK 9 (Deep Learning Setup): Load the pre-trained ResNet18 ONNX model
    cv::dnn::Net net = cv::dnn::readNetFromONNX("resnet18-v2-7.onnx");
    if (net.empty()) cout << "\n[ERROR] Could not load 'resnet18-v2-7.onnx'!" << endl;

    VideoCapture cap(1);
    if (!cap.isOpened()) { cout << "Error: Could not open camera." << endl; return -1; }

    Mat frame, gray, blurred, binary, cleaned_binary, components_colored, features_output;
    Mat stats, centroids, currentDisplayFrame;

    int saved_image_count = 0;
    DisplayMode currentMode = MODE_ORIGINAL;
    string modeLabel = "0 - Original Video";

    vector<double> live_features;

    // Separate databases for Baseline, CNN, and Extensions
    vector<ObjectRecord> baseline_db; vector<double> standard_deviations;
    vector<ObjectRecord> cnn_db;
    vector<ObjectRecord> hu_db; vector<double> hu_std_devs;

    bool auto_learn_enabled = false;

    // --- CLEAN, TASK-WISE UI MENU ---
    cout << "\n=================================================================" << endl;
    cout << "           OBJECT RECOGNITION SYSTEM - TASK MENU                 " << endl;
    cout << "=================================================================" << endl;
    cout << " PREPROCESSING TASKS:" << endl;
    cout << "  [0] Original Video" << endl;
    cout << "  [1] TASK 1: Threshold the input video" << endl;
    cout << "  [2] TASK 2: Clean up the binary image (Morphological Filter)" << endl;
    cout << "  [3] TASK 3: Segment the image into regions (Connected Comps)" << endl;
    cout << "-----------------------------------------------------------------" << endl;
    cout << " BASELINE SYSTEM (TASKS 4 - 7):" << endl;
    cout << "  [4] TASK 4 & 5: Compute Features (Fill/Ratio) & Train Mode" << endl;
    cout << "  [5] TASK 6: Live Classification (Scaled Euclidean Distance)" << endl;
    cout << "  [8] TASK 7: Batch Evaluation (Confusion Matrix)" << endl;
    cout << "-----------------------------------------------------------------" << endl;
    cout << " DEEP LEARNING SYSTEM (TASK 9):" << endl;
    cout << "  [6] TASK 9 (Part 1): CNN ResNet18 Embeddings & Train Mode" << endl;
    cout << "  [7] TASK 9 (Part 2): Live CNN One-Shot Classification" << endl;
    cout << "  [9] TASK 9 (Part 3): Batch Evaluation (CNN Confusion Matrix)" << endl;
    cout << "-----------------------------------------------------------------" << endl;
    cout << " EXTENSIONS:" << endl;
    cout << "  [a] EXTENSION 1: Toggle AUTO-LEARN ON/OFF (For Unknown objects)" << endl;
    cout << "  [h] EXTENSION 2 (Part 1): Hu Moments Features (9-feat) & Train" << endl;
    cout << "  [j] EXTENSION 2 (Part 2): Live Hu Moments Classification" << endl;
    cout << "  [k] EXTENSION 2 (Part 3): Batch Evaluation (Hu Moments Matrix)" << endl;
    cout << "-----------------------------------------------------------------" << endl;
    cout << " GLOBAL ACTIONS:" << endl;
    cout << "  [n] Train Object: Press 'n' in any Training Mode (4, 6, or h)" << endl;
    cout << "  [s] Save Screenshot of current view" << endl;
    cout << "  [q] Quit Program" << endl;
    cout << "=================================================================\n" << endl;

    namedWindow("Live Video Feed", WINDOW_AUTOSIZE);

    while (true) {
        cap >> frame;
        if (frame.empty()) break;

        // Ensure consistent 640x480 crop for proper feature scaling
        if (frame.cols == 640 && frame.rows == 480) {
            Rect center_crop(80, 60, 480, 360);
            frame = frame(center_crop);
            resize(frame, frame, Size(640, 480));
        }

        // ==========================================
        // TASKS 1, 2, 3: PREPROCESSING PIPELINE
        // ==========================================
        cvtColor(frame, gray, COLOR_BGR2GRAY);
        GaussianBlur(gray, blurred, Size(5, 5), 0);

        // TASK 1: Dynamic ISODATA Thresholding
        customIsodataThreshold(blurred, binary);

        // TASK 2: Morphological Filtering (Close + Open)
        cleanUpBinary(binary, cleaned_binary);

        // TASK 3: Segmentation & Region Coloring
        findAndColorComponents(cleaned_binary, components_colored, stats, centroids);

        // ==========================================
        // TASKS 4, 6, 9: FEATURE EXTRACTION ROUTER
        // Routes the region math based on active mode
        // ==========================================
        if (currentMode == MODE_BASELINE_CLASSIFY) {
            // TASK 6: Live Baseline Classification
            computeAndDrawFeatures(cleaned_binary, frame, features_output, live_features, baseline_db, standard_deviations, nullptr, false, false);
        }
        else if (currentMode == MODE_CNN_FEATURES) {
            // TASK 9: CNN Feature Extraction (Training view)
            computeAndDrawFeatures(cleaned_binary, frame, features_output, live_features, {}, {}, &net, true, false);
        }
        else if (currentMode == MODE_CNN_CLASSIFY) {
            // TASK 9: Live CNN Classification
            computeAndDrawFeatures(cleaned_binary, frame, features_output, live_features, cnn_db, {}, &net, true, false);
        }
        else if (currentMode == MODE_HU_FEATURES) {
            // EXTENSION 2: Hu Moments Extraction (Training view)
            computeAndDrawFeatures(cleaned_binary, frame, features_output, live_features, {}, {}, nullptr, false, true);
        }
        else if (currentMode == MODE_HU_CLASSIFY) {
            // EXTENSION 2: Live Hu Moments Classification
            computeAndDrawFeatures(cleaned_binary, frame, features_output, live_features, hu_db, hu_std_devs, nullptr, false, true);
        }
        else {
            // Default Baseline extraction (TASK 4) for visualization modes 0-4
            computeAndDrawFeatures(cleaned_binary, frame, features_output, live_features, {}, {}, nullptr, false, false);
        }

        // ==========================================
        // STATE MACHINE: RENDER CURRENT MODE
        // Updates the currentDisplayFrame and UI label based on the active task
        // ==========================================
        switch (currentMode) {
        case MODE_ORIGINAL: currentDisplayFrame = frame.clone(); modeLabel = "0 - Original Video"; break;
        case MODE_THRESHOLD: cvtColor(binary, currentDisplayFrame, COLOR_GRAY2BGR); modeLabel = "1 - Task 1: Threshold"; break;
        case MODE_CLEANED: cvtColor(cleaned_binary, currentDisplayFrame, COLOR_GRAY2BGR); modeLabel = "2 - Task 2: Cleaned Mask"; break;
        case MODE_REGIONS: currentDisplayFrame = components_colored.clone(); modeLabel = "3 - Task 3: Colored Regions"; break;
        case MODE_BASELINE_FEATURES: currentDisplayFrame = features_output.clone(); modeLabel = "4 - Task 4: Baseline Features"; break;
        case MODE_BASELINE_CLASSIFY: currentDisplayFrame = features_output.clone(); modeLabel = "5 - Task 6: Live Baseline Classify"; break;
        case MODE_CNN_FEATURES: currentDisplayFrame = features_output.clone(); modeLabel = "6 - Task 9: CNN Features"; break;
        case MODE_CNN_CLASSIFY: currentDisplayFrame = features_output.clone(); modeLabel = "7 - Task 9: Live CNN Classify"; break;
        case MODE_HU_FEATURES: currentDisplayFrame = features_output.clone(); modeLabel = "Ext 2 - Hu Moments Features"; break;
        case MODE_HU_CLASSIFY: currentDisplayFrame = features_output.clone(); modeLabel = "Ext 2 - Live Hu Classify"; break;
        }

        // ==========================================
        // --- EXTENSION 1: AUTO-LEARN UNKNOWN OBJECTS ---
        // Automatically freezes the feed and prompts for a label if a detected
        // object exceeds the standard deviation/SSD threshold for the active classifier.
        // ==========================================
        if (auto_learn_enabled && !live_features.empty()) {
            string predicted = "Unknown";
            string target_db_file = "";
            bool valid_classification = false;

            // Determine which classifier is currently running
            if (currentMode == MODE_BASELINE_CLASSIFY && !baseline_db.empty()) {
                predicted = classifyFeatureVector(live_features, baseline_db, standard_deviations);
                target_db_file = "object_db.csv"; valid_classification = true;
            }
            else if (currentMode == MODE_CNN_CLASSIFY && !cnn_db.empty()) {
                predicted = classifyFeatureVectorSSD(live_features, cnn_db);
                target_db_file = "cnn_db.csv"; valid_classification = true;
            }
            else if (currentMode == MODE_HU_CLASSIFY && !hu_db.empty()) {
                predicted = classifyFeatureVector(live_features, hu_db, hu_std_devs);
                target_db_file = "hu_db.csv"; valid_classification = true;
            }

            // Trigger the auto-learn prompt if the item is classified as "Unknown"
            if (valid_classification && predicted == "Unknown") {
                putText(currentDisplayFrame, "AUTO-LEARN TRIGGERED: SEE CONSOLE", Point(30, 90), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0, 0, 255), 2, LINE_AA);
                imshow("Live Video Feed", currentDisplayFrame);
                waitKey(1); // Force frame update

                cout << "\n[AUTO-LEARN] Unknown object detected!" << endl;
                cout << "Please enter a label for this new object: ";
                string new_label; cin >> new_label;

                if (saveObjectToDB(new_label, live_features, target_db_file)) {
                    // Instantly reload active DB without restarting program
                    if (currentMode == MODE_BASELINE_CLASSIFY) { loadObjectDB(target_db_file, baseline_db); calculateStandardDeviations(baseline_db, standard_deviations); }
                    else if (currentMode == MODE_CNN_CLASSIFY) { loadObjectDB(target_db_file, cnn_db); }
                    else if (currentMode == MODE_HU_CLASSIFY) { loadObjectDB(target_db_file, hu_db); calculateStandardDeviations(hu_db, hu_std_devs); }
                    cout << "[SUCCESS] Automatically learned '" << new_label << "' and reloaded database!" << endl;
                }
            }
        }
        // -----------------------------------------------

        // Add Auto-Learn UI indicator
        if (auto_learn_enabled) {
            putText(currentDisplayFrame, "[AUTO-LEARN ON]", Point(currentDisplayFrame.cols - 200, 30), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0, 255, 0), 2, LINE_AA);
        }

        putText(currentDisplayFrame, modeLabel, Point(30, 50), FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 255, 255), 2, LINE_AA);
        imshow("Live Video Feed", currentDisplayFrame);

        // ==========================================
        // USER INPUT HANDLING
        // Routes keypresses to specific Tasks and Modes
        // ==========================================
        char key = (char)waitKey(1);
        if (key == 'q' || key == 27) break; // Quit

        // --- Extension Controls ---
        else if (key == 'a' || key == 'A') { // EXTENSION 1: Toggle Auto-Learn
            auto_learn_enabled = !auto_learn_enabled;
            cout << "Auto-Learn is now " << (auto_learn_enabled ? "ON" : "OFF") << endl;
        }

        // --- Preprocessing Tasks ---
        else if (key == '0') currentMode = MODE_ORIGINAL;
        else if (key == '1') currentMode = MODE_THRESHOLD; // TASK 1
        else if (key == '2') currentMode = MODE_CLEANED;   // TASK 2
        else if (key == '3') currentMode = MODE_REGIONS;   // TASK 3
        else if (key == '4') currentMode = MODE_BASELINE_FEATURES; // TASK 4

        // --- Baseline Classification Tasks ---
        else if (key == '5') { // TASK 6
            if (loadObjectDB("object_db.csv", baseline_db)) {
                calculateStandardDeviations(baseline_db, standard_deviations);
                currentMode = MODE_BASELINE_CLASSIFY;
                cout << "SUCCESS: Loaded " << baseline_db.size() << " objects into BASELINE classifier." << endl;
            }
            else { cout << "ERROR: Could not load object_db.csv. Press 'n' in mode 4 to train first." << endl; }
        }

        // --- Deep Learning Tasks ---
        else if (key == '6') currentMode = MODE_CNN_FEATURES; // TASK 9 Train View
        else if (key == '7') { // TASK 9 Classify View
            if (loadObjectDB("cnn_db.csv", cnn_db)) {
                currentMode = MODE_CNN_CLASSIFY;
                cout << "SUCCESS: Loaded " << cnn_db.size() << " objects into CNN classifier." << endl;
            }
            else { cout << "ERROR: Could not load cnn_db.csv. Press 'n' in mode 6 to train first." << endl; }
        }

        // --- Hu Moments Extension ---
        else if (key == 'h' || key == 'H') currentMode = MODE_HU_FEATURES; // Ext 2 Train View
        else if (key == 'j' || key == 'J') { // Ext 2 Classify View
            if (loadObjectDB("hu_db.csv", hu_db)) {
                calculateStandardDeviations(hu_db, hu_std_devs);
                currentMode = MODE_HU_CLASSIFY;
                cout << "SUCCESS: Loaded " << hu_db.size() << " objects into HU MOMENTS classifier." << endl;
            }
            else { cout << "ERROR: Could not load hu_db.csv. Press 'n' in mode 'h' to train first." << endl; }
        }

        // --- Batch Evaluation Tasks ---
        else if (key == '8') { // TASK 7 Baseline Batch
            if (loadObjectDB("object_db.csv", baseline_db)) calculateStandardDeviations(baseline_db, standard_deviations);
            runBatchTask(baseline_db, standard_deviations, nullptr, false, false, "Task 7 (Baseline)");
        }
        else if (key == '9') { // TASK 9 CNN Batch
            if (loadObjectDB("cnn_db.csv", cnn_db)) runBatchTask(cnn_db, standard_deviations, &net, true, false, "Task 9 (CNN)");
        }
        else if (key == 'k' || key == 'K') { // Ext 2 Batch
            if (loadObjectDB("hu_db.csv", hu_db)) calculateStandardDeviations(hu_db, hu_std_devs);
            runBatchTask(hu_db, hu_std_devs, nullptr, false, true, "Extension 2 (Hu Moments)");
        }

        // --- TASK 5: Train Object System ---
        else if (key == 'n' || key == 'N') {
            if (live_features.empty()) { cout << "Error: No valid object found to train!" << endl; }
            else {
                // Pause feed and prompt user via console
                cout << "\n=== TRAINING MODE PAUSED ===" << endl;
                cout << "Enter a label for this object: ";
                string label; cin >> label;

                // Route to correct CSV based on active mode
                string target_db = "object_db.csv";
                if (currentMode == MODE_CNN_FEATURES || currentMode == MODE_CNN_CLASSIFY) target_db = "cnn_db.csv";
                else if (currentMode == MODE_HU_FEATURES || currentMode == MODE_HU_CLASSIFY) target_db = "hu_db.csv";

                if (saveObjectToDB(label, live_features, target_db)) {
                    cout << "SUCCESS: Saved to " << target_db << "\n" << endl;
                }
            }
        }
        else if (key == 's') { // Save Screenshot
            saved_image_count++;
            imwrite("screenshot_" + to_string(saved_image_count) + ".jpg", currentDisplayFrame);
            cout << "SUCCESS: Saved screenshot." << endl;
        }
    }
    cap.release(); destroyAllWindows(); return 0;
}