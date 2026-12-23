/*
  CS 5330 Project 3 - Real-time 2-D Object Recognition
  threshold.h

  Task 1: separate dark objects from a light background.
  Written from scratch (only the pre-blur uses OpenCV).
  Output convention for every binary image in this project:
  object = 255 (white), background = 0 (black).
*/

#ifndef THRESHOLD_H
#define THRESHOLD_H

#include "opencv2/opencv.hpp"

// Blurs the BGR image, then turns every pixel into one "darkness" value:
//   value = brightness * (1 - saturation)
// so dark pixels AND strongly colored pixels end up low, while the white
// (unsaturated) background stays high.  dst is 8UC1.
int darknessImage(cv::Mat &src, cv::Mat &dst);

// ISODATA (k-means with K = 2) on 1/16 of the pixels of an 8UC1 image.
// Gives the final dark and light means; returns the number of iterations.
int isodataMeans(cv::Mat &gray, float &dark, float &light);

// The automatic cutoff: 40% of the way from the dark mean to the light mean.
int isodataThreshold(cv::Mat &gray);

// Full Task 1 pipeline: darknessImage -> cutoff -> binary image.
// thresh < 0 means "pick the cutoff automatically with ISODATA".
// dst is 8UC1 (object = 255).  Returns the cutoff that was used.
int thresholdImage(cv::Mat &src, cv::Mat &dst, int thresh = -1);

#endif
