/*
  CS 5330 Project 3 - Real-time 2-D Object Recognition
  classify.cpp

  Task 6 implementation (see classify.h).
*/

#include <algorithm>
#include <cmath>
#include "opencv2/ml.hpp"
#include "classify.h"

int featureStdevs(const std::vector<DBEntry> &db, std::vector<float> &stdevs) {
    stdevs.clear();
    if (db.empty()) return -1;
    size_t nf = db[0].feat.size();
    double n = (double)db.size();

    for (size_t k = 0; k < nf; k++) {
        double sum = 0, sum2 = 0;
        for (const DBEntry &e : db) {
            sum += e.feat[k];
            sum2 += e.feat[k] * e.feat[k];
        }
        double mean = sum / n;
        double var = sum2 / n - mean * mean;
        // a feature that never changes would divide by zero; give it a tiny stdev instead
        stdevs.push_back((float)std::sqrt(std::max(var, 1e-12)));
    }
    return 0;
}

float scaledDistance(const std::vector<float> &a, const std::vector<float> &b,
                     const std::vector<float> &stdevs) {
    float d = 0;
    for (size_t k = 0; k < a.size() && k < b.size(); k++) {
        float diff = (a[k] - b[k]) / stdevs[k];
        d += diff * diff;
    }
    return d;
}

std::string classifyKNearest(const std::vector<float> &feat, const std::vector<DBEntry> &db,
                             const std::vector<float> &stdevs, float &dist) {
    dist = 1e30f;
    if (db.empty()) return "";
    int n = (int)db.size(), nf = (int)stdevs.size();

    // training samples are the scaled database entries; the response is the entry's index
    cv::Mat samples(n, nf, CV_32F), responses(n, 1, CV_32S), query(1, nf, CV_32F);
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < nf; k++) samples.at<float>(i, k) = db[i].feat[k] / stdevs[k];
        responses.at<int>(i) = i;
    }
    for (int k = 0; k < nf; k++) query.at<float>(0, k) = feat[k] / stdevs[k];

    cv::Ptr<cv::ml::KNearest> knn = cv::ml::KNearest::create();
    knn->setDefaultK(1);
    knn->train(samples, cv::ml::ROW_SAMPLE, responses);

    cv::Mat result, neighbors, dists;
    knn->findNearest(query, 1, result, neighbors, dists);
    dist = dists.at<float>(0);
    return db[(int)result.at<float>(0)].label;
}

float unknownThreshold(const std::vector<DBEntry> &db, const std::vector<float> &stdevs) {
    float maxSame = -1;
    for (size_t i = 0; i < db.size(); i++) {
        for (size_t j = i + 1; j < db.size(); j++) {
            if (db[i].label != db[j].label) continue;
            maxSame = std::max(maxSame, scaledDistance(db[i].feat, db[j].feat, stdevs));
        }
    }
    return maxSame < 0 ? -1 : 2.0f * maxSame;
}

std::string classifyNN(const std::vector<float> &feat, const std::vector<DBEntry> &db,
                       const std::vector<float> &stdevs, float &dist) {
    std::string best;
    dist = 1e30f;
    for (const DBEntry &e : db) {
        float d = scaledDistance(feat, e.feat, stdevs);
        if (d < dist) {
            dist = d;
            best = e.label;
        }
    }
    return best;
}
