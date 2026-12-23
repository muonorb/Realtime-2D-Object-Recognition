/*
  CS 5330 Project 3 - Real-time 2-D Object Recognition
  segment.h

  Task 3: split the cleaned binary image into regions (connected components),
  drop the ones we don't want, and draw the rest in different colors.
*/

#ifndef SEGMENT_H
#define SEGMENT_H

#include <vector>
#include "opencv2/opencv.hpp"

// one region that survived the filtering
struct Region {
    int id;               // label in the region map (1, 2, 3, ... biggest first)
    int area;             // number of pixels
    cv::Rect box;         // axis-aligned bounding box
    cv::Point2d centroid; // center of mass (x, y)
};

// Runs connected components on an 8UC1 binary image (object = 255).
// Drops regions smaller than minArea and (if dropBorder) regions that touch
// the image border, then keeps the largest maxRegions and renumbers them
// 1..k (biggest first).  regionMap is CV_32S: 0 = background, 1..k = region id.
int segmentRegions(cv::Mat &binary, cv::Mat &regionMap, std::vector<Region> &regions,
                   int minArea = 500, int maxRegions = 3, bool dropBorder = true);

// Colors a region map for display: background black, region i gets the
// i-th color of a fixed palette (so the biggest region is always the same color).
int colorRegions(cv::Mat &regionMap, int numRegions, cv::Mat &dst);

#endif
