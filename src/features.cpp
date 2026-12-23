/*
  CS 5330 Project 3 - Real-time 2-D Object Recognition
  features.cpp

  Task 4 implementation (see features.h).
*/

#include <algorithm>
#include <cmath>
#include <cstdio>
#include "opencv2/geometry.hpp"
#include "features.h"

int computeFeatures(cv::Mat &regionMap, int id, RegionFeatures &f) {
    // ---- 1. area and centroid (raw moments m00, m10, m01) ----
    double m00 = 0, m10 = 0, m01 = 0;
    for (int i = 0; i < regionMap.rows; i++) {
        const int *rp = regionMap.ptr<int>(i);
        for (int j = 0; j < regionMap.cols; j++) {
            if (rp[j] != id) continue;
            m00 += 1;
            m10 += j;
            m01 += i;
        }
    }
    if (m00 == 0) return -1;
    f.cx = m10 / m00;
    f.cy = m01 / m00;

    // ---- 2. second-order central moments (spread around the centroid) ----
    double mu20 = 0, mu02 = 0, mu11 = 0;
    for (int i = 0; i < regionMap.rows; i++) {
        const int *rp = regionMap.ptr<int>(i);
        for (int j = 0; j < regionMap.cols; j++) {
            if (rp[j] != id) continue;
            double dx = j - f.cx, dy = i - f.cy;
            mu20 += dx * dx;
            mu02 += dy * dy;
            mu11 += dx * dy;
        }
    }

    // ---- 3. axis of least central moment ----
    f.theta = 0.5 * std::atan2(2.0 * mu11, mu20 - mu02);
    double c = std::cos(f.theta), s = std::sin(f.theta);

    // ---- 4. oriented bounding box: project every pixel onto e1 = (c, s) and e2 = (-s, c) ----
    f.minE1 = f.minE2 = 1e9;
    f.maxE1 = f.maxE2 = -1e9;
    for (int i = 0; i < regionMap.rows; i++) {
        const int *rp = regionMap.ptr<int>(i);
        for (int j = 0; j < regionMap.cols; j++) {
            if (rp[j] != id) continue;
            double dx = j - f.cx, dy = i - f.cy;
            double e1 = dx * c + dy * s;
            double e2 = -dx * s + dy * c;
            f.minE1 = std::min(f.minE1, e1);
            f.maxE1 = std::max(f.maxE1, e1);
            f.minE2 = std::min(f.minE2, e2);
            f.maxE2 = std::max(f.maxE2, e2);
        }
    }

    // ---- 5. invariant features ----
    // +1 because a region one pixel wide still covers one pixel of width
    double width  = f.maxE1 - f.minE1 + 1;
    double height = f.maxE2 - f.minE2 + 1;
    f.percentFilled = m00 / (width * height);
    f.hwRatio = height / width;

    // normalized central moments eta_pq = mu_pq / m00^(1 + (p+q)/2); for p+q = 2 that is m00^2
    double eta20 = mu20 / (m00 * m00);
    double eta02 = mu02 / (m00 * m00);
    double eta11 = mu11 / (m00 * m00);
    f.hu1 = eta20 + eta02;
    f.hu2 = (eta20 - eta02) * (eta20 - eta02) + 4.0 * eta11 * eta11;

    return 0;
}

int computeFeaturesOpenCV(cv::Mat &regionMap, int id, RegionFeatures &f) {
    cv::Mat mask = (regionMap == id);
    cv::Moments m = cv::moments(mask, true);
    if (m.m00 == 0) return -1;
    f.cx = m.m10 / m.m00;
    f.cy = m.m01 / m.m00;

    double hu[7];
    cv::HuMoments(m, hu);
    f.hu1 = hu[0];
    f.hu2 = hu[1];

    // minimum-area rectangle around the region's pixels; its long side is the primary axis
    std::vector<cv::Point> pts;
    cv::findNonZero(mask, pts);
    cv::RotatedRect box = cv::minAreaRect(pts);
    double w = box.size.width, h = box.size.height;
    double angle = box.angle * CV_PI / 180.0;
    if (h > w) {
        std::swap(w, h);
        angle += CV_PI / 2;
    }
    f.theta = angle;

    // box extents along its own axes, relative to the centroid (used for drawing and Task 9)
    double c = std::cos(f.theta), s = std::sin(f.theta);
    cv::Point2f corners[4];
    box.points(corners);
    f.minE1 = f.minE2 = 1e9;
    f.maxE1 = f.maxE2 = -1e9;
    for (const cv::Point2f &p : corners) {
        double dx = p.x - f.cx, dy = p.y - f.cy;
        f.minE1 = std::min(f.minE1, dx * c + dy * s);
        f.maxE1 = std::max(f.maxE1, dx * c + dy * s);
        f.minE2 = std::min(f.minE2, -dx * s + dy * c);
        f.maxE2 = std::max(f.maxE2, -dx * s + dy * c);
    }

    // same +1 as the custom version: the rectangle is measured between pixel centers
    f.percentFilled = m.m00 / ((w + 1) * (h + 1));
    f.hwRatio = (h + 1) / (w + 1);
    return 0;
}

int drawFeatures(cv::Mat &img, const RegionFeatures &f, const cv::Scalar &color) {
    double c = std::cos(f.theta), s = std::sin(f.theta);
    // point at (a along e1, b along e2) from the centroid, in image coordinates
    auto pt = [&](double a, double b) {
        return cv::Point((int)std::lround(f.cx + a * c - b * s), (int)std::lround(f.cy + a * s + b * c));
    };

    // oriented bounding box
    cv::Point corners[4] = {pt(f.minE1, f.minE2), pt(f.maxE1, f.minE2),
                            pt(f.maxE1, f.maxE2), pt(f.minE1, f.maxE2)};
    for (int k = 0; k < 4; k++) cv::line(img, corners[k], corners[(k + 1) % 4], color, 2);

    // primary axis across the whole object, and the centroid
    cv::line(img, pt(f.minE1, 0), pt(f.maxE1, 0), cv::Scalar(0, 0, 255), 2);
    cv::circle(img, cv::Point((int)f.cx, (int)f.cy), 4, cv::Scalar(0, 0, 255), -1);

    // feature values next to the object, white text on a dark box so it reads on any background
    char lines[2][64];
    snprintf(lines[0], sizeof(lines[0]), "fill %.2f  h/w %.2f", f.percentFilled, f.hwRatio);
    snprintf(lines[1], sizeof(lines[1]), "hu1 %.3f  hu2 %.3f", f.hu1, f.hu2);
    cv::Point org((int)f.cx + 15, (int)f.cy - 15);
    int base = 0;
    cv::Size ts = cv::getTextSize(lines[1], cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &base);
    cv::rectangle(img, cv::Rect(org.x - 4, org.y - ts.height - 6, ts.width + 8, 2 * ts.height + 18),
                  cv::Scalar(40, 40, 40), cv::FILLED);
    for (int k = 0; k < 2; k++) {
        cv::putText(img, lines[k], org + cv::Point(0, (ts.height + 8) * k), cv::FONT_HERSHEY_SIMPLEX,
                    0.5, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    }

    return 0;
}
