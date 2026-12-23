/*
  CS 5330 Project 3 - Real-time 2-D Object Recognition
  features.h

  Task 4: shape features for one region of the region map.
  The moments are computed from scratch (no cv::moments), using every pixel
  of the region (region-based, not boundary-based).
*/

#ifndef FEATURES_H
#define FEATURES_H

#include <vector>
#include "opencv2/opencv.hpp"

struct RegionFeatures {
    // position and orientation
    double cx, cy;        // centroid
    double theta;         // angle of the primary axis (axis of least central moment), radians,
                          // measured in image coordinates (x right, y down)
    // extent of the region along the primary (e1) and secondary (e2) axes,
    // relative to the centroid: min values are negative, max values positive
    double minE1, maxE1, minE2, maxE2;

    // the feature vector: translation, scale, and rotation invariant
    double percentFilled; // region area / oriented bounding box area
    double hwRatio;       // box height (along e2) / box width (along e1)
    double hu1;           // Hu moment 1: eta20 + eta02
    double hu2;           // Hu moment 2: (eta20 - eta02)^2 + 4 eta11^2

    std::vector<float> vec() const {
        return {(float)percentFilled, (float)hwRatio, (float)hu1, (float)hu2};
    }
};

// Computes the features of region `id` in a CV_32S region map (from segmentRegions).
// Returns 0 on success, -1 if the region has no pixels.
int computeFeatures(cv::Mat &regionMap, int id, RegionFeatures &f);

// Extension: the same features from OpenCV's built-in functions
// (cv::moments, cv::HuMoments, cv::minAreaRect).  The box is the minimum-area
// rectangle, so its direction is not necessarily the axis of least central moment.
int computeFeaturesOpenCV(cv::Mat &regionMap, int id, RegionFeatures &f);

// Draws the primary axis, the oriented bounding box, and the feature values
// for one region on top of a BGR image.
int drawFeatures(cv::Mat &img, const RegionFeatures &f, const cv::Scalar &color);

#endif
