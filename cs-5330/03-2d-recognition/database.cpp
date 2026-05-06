/*
 * Project 3: Real-time 2-D Object Recognition
 * Author:  Mayank Goud Polagoni
 * File:    database.cpp
 *
 * Description:
 * Implementation of functions to save training data and load the object
 * database from CSV files for real-time classification.
 */

#include "database.h"
#include <fstream>
#include <iostream>
#include <sstream>

using namespace std;

// ==========================================
// TASK 5: Collect training data
// ==========================================
bool saveObjectToDB(const string& label, const vector<double>& features, const string& filename) {
    ofstream file(filename, ios::app);
    if (!file.is_open()) return false;

    file << label;
    for (double feature : features) {
        file << "," << feature;
    }
    file << "\n";
    file.close();
    return true;
}

// ==========================================
// TASK 6 & 9: Load Object Database
// ==========================================
bool loadObjectDB(const string& filename, vector<ObjectRecord>& db) {
    db.clear();
    ifstream file(filename);
    if (!file.is_open()) return false;

    string line;
    while (getline(file, line)) {
        if (line.empty()) continue;

        stringstream ss(line);
        string item;
        ObjectRecord record;

        // --- Parse CSV Row ---
        // The first token before the first comma is always the text label.
        if (getline(ss, item, ',')) {
            record.label = item;

            // Iterate through the remaining comma-separated tokens
            // and cast them from strings to doubles to rebuild the feature vector.
            while (getline(ss, item, ',')) {
                record.features.push_back(stod(item)); // convert string to double
            }
            db.push_back(record);
        }
    }
    return true;
}