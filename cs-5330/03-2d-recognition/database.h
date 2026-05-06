/*
 * Project 3: Real-time 2-D Object Recognition
 * Author:  Mayank Goud Polagoni
 * File:    database.h
 *
 * Description:
 * Header file defining the ObjectRecord structure and database I/O functions
 * for saving and loading training feature vectors.
 */

#ifndef DATABASE_H
#define DATABASE_H

#include <string>
#include <vector>

// Struct to hold records loaded from the CSV database
struct ObjectRecord {
    std::string label;
    std::vector<double> features;
};

// ==========================================
// TASK 5: Collect training data
// ==========================================
// Appends a new object label and its feature vector to a CSV file.
// Works for both Task 4 (2 baseline features) and Task 9 (512 CNN features).
bool saveObjectToDB(const std::string& label, const std::vector<double>& features, const std::string& filename = "object_db.csv");

// ==========================================
// TASK 6: Classify new images (Database Loading)
// ==========================================
// Loads the entire CSV database into memory for classification.
bool loadObjectDB(const std::string& filename, std::vector<ObjectRecord>& db);

#endif // DATABASE_H