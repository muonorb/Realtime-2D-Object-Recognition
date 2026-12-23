/*
  CS 5330 Project 3 - Real-time 2-D Object Recognition
  cleanup.cpp

  Task 2 implementation (see cleanup.h).
*/

#include "cleanup.h"

int cleanupImage(cv::Mat &src, cv::Mat &dst, int openSize, int closeSize) {
    cv::Mat opened;

    // opening: shrink so specks vanish, then grow the surviving objects back
    cv::Mat openK = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(openSize, openSize));
    cv::erode(src, opened, openK);
    cv::dilate(opened, opened, openK);

    // closing: grow so small holes fill in, then shrink the outline back
    cv::Mat closeK = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(closeSize, closeSize));
    cv::dilate(opened, dst, closeK);
    cv::erode(dst, dst, closeK);

    return 0;
}
