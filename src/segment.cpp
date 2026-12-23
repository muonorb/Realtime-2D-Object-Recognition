/*
  CS 5330 Project 3 - Real-time 2-D Object Recognition
  segment.cpp

  Task 3 implementation (see segment.h).
*/

#include <algorithm>
#include "segment.h"

int segmentRegions(cv::Mat &binary, cv::Mat &regionMap, std::vector<Region> &regions,
                   int minArea, int maxRegions, bool dropBorder) {
    // ---- 1. label every group of touching white pixels ----
    cv::Mat labels, stats, centroids;
    int n = cv::connectedComponentsWithStats(binary, labels, stats, centroids, 8, CV_32S);

    // ---- 2. keep regions that are big enough and don't touch the border ----
    std::vector<Region> keep;
    for (int i = 1; i < n; i++) {   // label 0 is the background
        int x = stats.at<int>(i, cv::CC_STAT_LEFT);
        int y = stats.at<int>(i, cv::CC_STAT_TOP);
        int w = stats.at<int>(i, cv::CC_STAT_WIDTH);
        int h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        int area = stats.at<int>(i, cv::CC_STAT_AREA);

        bool touchesBorder = x == 0 || y == 0 || x + w == binary.cols || y + h == binary.rows;
        if (area < minArea || (dropBorder && touchesBorder)) continue;

        Region r;
        r.id = i;   // old label for now, renumbered below
        r.area = area;
        r.box = cv::Rect(x, y, w, h);
        r.centroid = cv::Point2d(centroids.at<double>(i, 0), centroids.at<double>(i, 1));
        keep.push_back(r);
    }

    // ---- 3. biggest first, and only the largest maxRegions ----
    std::sort(keep.begin(), keep.end(), [](const Region &a, const Region &b) { return a.area > b.area; });
    if ((int)keep.size() > maxRegions) keep.resize(maxRegions);

    // ---- 4. renumber 1..k and build the new region map ----
    std::vector<int> newId(n, 0);   // old label -> new label (0 = dropped)
    for (int k = 0; k < (int)keep.size(); k++) {
        newId[keep[k].id] = k + 1;
        keep[k].id = k + 1;
    }
    regionMap = cv::Mat::zeros(labels.size(), CV_32S);
    for (int i = 0; i < labels.rows; i++) {
        const int *lp = labels.ptr<int>(i);
        int *rp = regionMap.ptr<int>(i);
        for (int j = 0; j < labels.cols; j++) rp[j] = newId[lp[j]];
    }

    regions = keep;
    return (int)keep.size();
}

int colorRegions(cv::Mat &regionMap, int numRegions, cv::Mat &dst) {
    // fixed palette (BGR): red, green, blue, yellow, magenta, cyan, orange, purple
    static const cv::Vec3b palette[] = {
        {0, 0, 255}, {0, 200, 0}, {255, 80, 0}, {0, 220, 255},
        {255, 0, 255}, {255, 255, 0}, {0, 128, 255}, {200, 0, 128}};
    const int nColors = sizeof(palette) / sizeof(palette[0]);

    dst = cv::Mat::zeros(regionMap.size(), CV_8UC3);
    for (int i = 0; i < regionMap.rows; i++) {
        const int *rp = regionMap.ptr<int>(i);
        cv::Vec3b *dp = dst.ptr<cv::Vec3b>(i);
        for (int j = 0; j < regionMap.cols; j++) {
            if (rp[j] > 0 && rp[j] <= numRegions) dp[j] = palette[(rp[j] - 1) % nColors];
        }
    }
    return 0;
}
