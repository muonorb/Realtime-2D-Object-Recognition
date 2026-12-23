/*
  CS 5330 Project 3 - Real-time 2-D Object Recognition
  threshold.cpp

  Task 1 implementation (from scratch, see threshold.h).
*/

#include <algorithm>
#include <cmath>
#include <vector>
#include "threshold.h"

int darknessImage(cv::Mat &src, cv::Mat &dst) {
    // a small blur makes the regions more uniform before thresholding
    cv::Mat blurred;
    cv::GaussianBlur(src, blurred, cv::Size(5, 5), 0);

    dst.create(src.size(), CV_8UC1);
    for (int i = 0; i < blurred.rows; i++) {
        const cv::Vec3b *sp = blurred.ptr<cv::Vec3b>(i);
        uchar *dp = dst.ptr<uchar>(i);
        for (int j = 0; j < blurred.cols; j++) {
            int b = sp[j][0], g = sp[j][1], r = sp[j][2];

            // brightness: standard grayscale weights
            float gray = 0.299f * r + 0.587f * g + 0.114f * b;

            // saturation (same as HSV S): 0 for white/gray, near 1 for strong colors
            int mx = std::max(r, std::max(g, b));
            int mn = std::min(r, std::min(g, b));
            float sat = (mx == 0) ? 0.0f : (float)(mx - mn) / mx;

            // colorful pixels are pushed toward dark, away from the white background
            dp[j] = (uchar)(gray * (1.0f - sat));
        }
    }
    return 0;
}

int isodataMeans(cv::Mat &gray, float &dark, float &light) {
    // ---- 1. sample 1/16 of the pixels (every 4th row and every 4th column) ----
    std::vector<int> samples;
    for (int i = 0; i < gray.rows; i += 4) {
        const uchar *p = gray.ptr<uchar>(i);
        for (int j = 0; j < gray.cols; j += 4) samples.push_back(p[j]);
    }
    if (samples.empty()) {
        dark = light = 128;
        return 0;
    }

    // ---- 2. start the two means at the darkest and lightest sample ----
    dark  = *std::min_element(samples.begin(), samples.end());
    light = *std::max_element(samples.begin(), samples.end());

    // ---- 3. k-means: assign each sample to the closer mean, recompute, repeat ----
    int iter = 0;
    while (iter < 100) {
        iter++;
        double sumD = 0, sumL = 0;
        int nD = 0, nL = 0;
        for (int v : samples) {
            if (std::fabs(v - dark) <= std::fabs(v - light)) { sumD += v; nD++; }
            else                                             { sumL += v; nL++; }
        }
        float newDark  = nD ? (float)(sumD / nD) : dark;   // keep old mean if a group is empty
        float newLight = nL ? (float)(sumL / nL) : light;

        bool done = std::fabs(newDark - dark) < 0.5f && std::fabs(newLight - light) < 0.5f;
        dark = newDark;
        light = newLight;
        if (done) break;
    }
    return iter;
}

int isodataThreshold(cv::Mat &gray) {
    float dark, light;
    isodataMeans(gray, dark, light);
    // the cutoff sits [40] of the way from the dark mean to the light mean
    // (not 50%: shadowed paper lies between the two means and should stay background)
    return (int)(dark + 0.4f * (light - dark));
}

int thresholdImage(cv::Mat &src, cv::Mat &dst, int thresh) {
    cv::Mat dark;
    darknessImage(src, dark);

    if (thresh < 0) thresh = isodataThreshold(dark);

    // below the cutoff -> object (255), otherwise background (0)
    dst.create(dark.size(), CV_8UC1);
    for (int i = 0; i < dark.rows; i++) {
        const uchar *sp = dark.ptr<uchar>(i);
        uchar *dp = dst.ptr<uchar>(i);
        for (int j = 0; j < dark.cols; j++) {
            dp[j] = (sp[j] < thresh) ? 255 : 0;
        }
    }
    return thresh;
}
