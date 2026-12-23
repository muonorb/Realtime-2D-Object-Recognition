/*
  CS 5330 Project 3 - Real-time 2-D Object Recognition
  embedding.cpp

  Task 9 implementation (see embedding.h).
*/

#include <cmath>
#include "embedding.h"
#include "embedutil.h"

int loadEmbeddingNet(const std::string &path, cv::dnn::Net &net) {
    net = cv::dnn::readNet(path);
    return net.empty() ? -1 : 0;
}

int computeEmbedding(cv::Mat &frame, const RegionFeatures &f, cv::dnn::Net &net,
                     std::vector<float> &emb, cv::Mat *roi) {
    // My theta is measured with y pointing down, so a positive angle turns
    // clockwise on screen.  prepEmbeddingImage rotates by -theta, so it needs
    // the opposite sign.  For the same reason my e2 axis points down, and the
    // utility expects maxE2 to point up: flip and swap minE2 / maxE2.
    cv::Mat crop;
    prepEmbeddingImage(frame, crop, (int)f.cx, (int)f.cy, (float)-f.theta,
                       (float)f.minE1, (float)f.maxE1, (float)-f.maxE2, (float)-f.minE2, 0);
    if (crop.empty() || crop.cols < 2 || crop.rows < 2) return -1;

    cv::Mat e;
    getEmbedding(crop, e, net, 0);
    emb.assign((float *)e.data, (float *)e.data + e.total());
    if (roi) *roi = crop;
    return 0;
}

float cosineDistance(const std::vector<float> &a, const std::vector<float> &b) {
    double dot = 0, na = 0, nb = 0;
    for (size_t k = 0; k < a.size() && k < b.size(); k++) {
        dot += a[k] * b[k];
        na += a[k] * a[k];
        nb += b[k] * b[k];
    }
    if (na == 0 || nb == 0) return 1.0f;
    return (float)(1.0 - dot / (std::sqrt(na) * std::sqrt(nb)));
}

std::string classifyCosine(const std::vector<float> &emb, const std::vector<DBEntry> &db, float &dist) {
    std::string best;
    dist = 1e30f;
    for (const DBEntry &e : db) {
        float d = cosineDistance(emb, e.feat);
        if (d < dist) {
            dist = d;
            best = e.label;
        }
    }
    return best;
}
