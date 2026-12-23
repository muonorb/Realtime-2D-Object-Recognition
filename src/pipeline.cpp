/*
  CS 5330 Project 3 - Real-time 2-D Object Recognition
  pipeline.cpp

  See pipeline.h.
*/

#include <algorithm>
#include "pipeline.h"
#include "threshold.h"
#include "cleanup.h"

static bool g_useOpenCV = false;

void setUseOpenCV(bool on) { g_useOpenCV = on; }
bool useOpenCV() { return g_useOpenCV; }

// OpenCV built-in version of Tasks 1 and 2: same blur and filter sizes,
// but Otsu's threshold on plain grayscale and morphologyEx
static int thresholdAndCleanOpenCV(cv::Mat &frame, cv::Mat &binary, cv::Mat &cleaned) {
    cv::Mat gray, blurred;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, blurred, cv::Size(5, 5), 0);
    // INV: dark objects become foreground (255)
    cv::threshold(blurred, binary, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
    cv::morphologyEx(binary, cleaned, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
    cv::morphologyEx(cleaned, cleaned, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5)));
    return 0;
}

int resizeForProcessing(cv::Mat &src, cv::Mat &dst, int maxSide) {
    int longSide = std::max(src.cols, src.rows);
    if (longSide <= maxSide) {
        dst = src;
        return 0;
    }
    double s = (double)maxSide / longSide;
    cv::resize(src, dst, cv::Size(), s, s, cv::INTER_AREA);
    return 0;
}

int analyzeFrame(cv::Mat &frame, cv::Mat &regionMap, std::vector<Region> &regions,
                 std::vector<RegionFeatures> &feats, int thresh,
                 cv::Mat *binaryOut, cv::Mat *cleanedOut) {
    cv::Mat binary, cleaned;
    if (g_useOpenCV) {
        thresholdAndCleanOpenCV(frame, binary, cleaned);
    } else {
        thresholdImage(frame, binary, thresh);
        cleanupImage(binary, cleaned);
    }
    if (binaryOut) *binaryOut = binary;
    if (cleanedOut) *cleanedOut = cleaned;
    segmentRegions(cleaned, regionMap, regions);

    feats.clear();
    std::vector<Region> kept;
    for (const Region &r : regions) {
        RegionFeatures f;
        int ok = g_useOpenCV ? computeFeaturesOpenCV(regionMap, r.id, f) : computeFeatures(regionMap, r.id, f);
        if (ok != 0) continue;
        kept.push_back(r);
        feats.push_back(f);
    }
    regions = kept;
    return (int)regions.size();
}
