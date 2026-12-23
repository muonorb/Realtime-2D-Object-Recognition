/*
  CS 5330 Project 3 - Real-time 2-D Object Recognition
  pipeline.h

  Runs Tasks 1-4 on one frame in a single call, so the training,
  classification, and live modes all process images the same way.
*/

#ifndef PIPELINE_H
#define PIPELINE_H

#include <vector>
#include "opencv2/opencv.hpp"
#include "segment.h"
#include "features.h"

// Shrinks the image so its long side is at most maxSide pixels (never enlarges).
// The filter sizes and the minimum region area are in pixels, so every image
// is brought to about the same size as the 640x480 development images.
int resizeForProcessing(cv::Mat &src, cv::Mat &dst, int maxSide = 640);

// Extension: when on, Tasks 1, 2, 4, and 6 use OpenCV's built-in functions
// (Otsu threshold on grayscale, morphologyEx, moments / HuMoments / minAreaRect,
// ml::KNearest) instead of the custom implementation.
void setUseOpenCV(bool on);
bool useOpenCV();

// Tasks 1-4: threshold, clean up, find regions, compute features.
// feats[i] belongs to regions[i] (biggest region first).
// thresh < 0 picks the cutoff automatically.  If binaryOut / cleanedOut are
// given they receive the Task 1 and Task 2 images (for display).
// Returns the number of regions found.
int analyzeFrame(cv::Mat &frame, cv::Mat &regionMap, std::vector<Region> &regions,
                 std::vector<RegionFeatures> &feats, int thresh = -1,
                 cv::Mat *binaryOut = nullptr, cv::Mat *cleanedOut = nullptr);

#endif
