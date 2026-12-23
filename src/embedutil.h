/*
  CS 5330 Project 3 - Real-time 2-D Object Recognition
  embedutil.h

  Declarations for Prof. Bruce A. Maxwell's utility functions from the
  course file utilities.cpp (used with attribution, see embedutil.cpp).
*/

#ifndef EMBEDUTIL_H
#define EMBEDUTIL_H

#include "opencv2/opencv.hpp"
#include "opencv2/dnn.hpp"

// Computes the ResNet18 embedding of src (an ROI image) into embedding (1 x 512).
int getEmbedding(cv::Mat &src, cv::Mat &embedding, cv::dnn::Net &net, int debug);

// Rotates frame so the region's primary axis points right and extracts the
// region's bounding box as embimage.  Expects maxE2 to point "up" when maxE1
// points right (see the comment in embedutil.cpp).
void prepEmbeddingImage(cv::Mat &frame, cv::Mat &embimage, int cx, int cy, float theta,
                        float minE1, float maxE1, float minE2, float maxE2, int debug);

#endif
