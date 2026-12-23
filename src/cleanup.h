/*
  CS 5330 Project 3 - Real-time 2-D Object Recognition
  cleanup.h

  Task 2: clean up the binary image from Task 1 with morphological filtering.
  Input and output are 8UC1 with object = 255, background = 0.
*/

#ifndef CLEANUP_H
#define CLEANUP_H

#include "opencv2/opencv.hpp"

// Opening (erode then dilate) removes small white specks,
// then closing (dilate then erode) fills small black holes inside objects.
// openSize / closeSize are the widths of the square structuring elements.
// The opening is kept small (3) so thin parts, like the dark outline of a
// shiny chisel blade, are not erased.
int cleanupImage(cv::Mat &src, cv::Mat &dst, int openSize = 3, int closeSize = 5);

#endif
