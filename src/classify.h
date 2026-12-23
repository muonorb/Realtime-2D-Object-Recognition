/*
  CS 5330 Project 3 - Real-time 2-D Object Recognition
  classify.h

  Task 6: nearest-neighbor classification with a scaled Euclidean distance.
*/

#ifndef CLASSIFY_H
#define CLASSIFY_H

#include <string>
#include <vector>
#include "objectdb.h"

// Standard deviation of each feature over all entries of the database.
int featureStdevs(const std::vector<DBEntry> &db, std::vector<float> &stdevs);

// Scaled Euclidean distance: sum over features of ((a - b) / stdev)^2.
float scaledDistance(const std::vector<float> &a, const std::vector<float> &b,
                     const std::vector<float> &stdevs);

// Returns the label of the closest database entry, and its distance in dist.
// Returns "" if the database is empty.
std::string classifyNN(const std::vector<float> &feat, const std::vector<DBEntry> &db,
                       const std::vector<float> &stdevs, float &dist);

// Extension: the same nearest-neighbor rule with OpenCV's cv::ml::KNearest
// (k = 1) on features divided by their standard deviations.  dist is the
// squared distance, so it matches classifyNN.
std::string classifyKNearest(const std::vector<float> &feat, const std::vector<DBEntry> &db,
                             const std::vector<float> &stdevs, float &dist);

// Extension: distance above which an object is called "unknown".
// Set from the training data only: 2 x the largest distance between two
// entries of the same object.  Returns -1 if no object has two entries.
float unknownThreshold(const std::vector<DBEntry> &db, const std::vector<float> &stdevs);

#endif
