/*
  CS 5330 Project 3 - Real-time 2-D Object Recognition
  experiments.cpp

  Analyses and comparisons of the design choices.  This program is not part
  of the recognition system; it reuses the system's functions to measure
  them.  Images are written to output/experiments.

  Task 1   ./experiments isodata <image>          ISODATA means, iterations, cutoff
           ./experiments cutoffs <image...>       midpoint vs 40% cutoff (T-wrench shadow)
  Task 2   ./experiments cleanup <image...>       opening / closing sizes (chisel blade)
           ./experiments median <image...>        median filter vs opening + closing
  Task 4   ./experiments moments <image...>       custom moments vs cv::moments
           ./experiments invariance <image>       features after rotation / scaling
  Task 7   ./experiments margins <db.csv> <image_dir>
  Task 9   ./experiments embmargins <net.onnx> <emb.csv> <image_dir>
           ./experiments rois <net.onnx> <image...>   aligned crops given to ResNet18
  Ext.     ./experiments unknowndist <db.csv> <video> <segments.csv>
           ./experiments boxes <image...>         axis-aligned box vs cv::minAreaRect
           ./experiments otsu <image>             custom threshold vs Otsu
           ./experiments knn <db.csv> <db_cv.csv> <image_dir...>   custom NN vs ml::KNearest
*/

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "opencv2/opencv.hpp"
#include "opencv2/geometry.hpp"
#include "threshold.h"
#include "cleanup.h"
#include "segment.h"
#include "features.h"
#include "pipeline.h"
#include "objectdb.h"
#include "classify.h"
#include "embedding.h"

namespace fs = std::filesystem;

static const std::string OUT = "output/experiments";

// ===========================================================================
// Helpers
// ===========================================================================

static cv::Mat loadFrame(const std::string &path) {
    cv::Mat src = cv::imread(path, cv::IMREAD_COLOR), frame;
    if (src.empty()) {
        printf("Could not read %s\n", path.c_str());
        exit(-1);
    }
    resizeForProcessing(src, frame);
    return frame;
}

static std::string stem(const std::string &path) { return fs::path(path).stem().string(); }

// features of the biggest kept region of a cleaned image; false if there is none
static bool mainRegion(cv::Mat &cleaned, cv::Mat &regionMap, Region &r, RegionFeatures &f) {
    std::vector<Region> regions;
    if (segmentRegions(cleaned, regionMap, regions) == 0) return false;
    r = regions[0];
    return computeFeatures(regionMap, r.id, f) == 0;
}

// Task 2 counts: specks = components under 200 px (anywhere in the image);
// holes = background components inside the biggest region that does not touch the border
static void specksAndHoles(cv::Mat &binary, int &specks, int &holes) {
    cv::Mat labels, stats, centroids;
    int n = cv::connectedComponentsWithStats(binary, labels, stats, centroids);
    specks = 0;
    int best = -1, bestArea = 0;
    for (int i = 1; i < n; i++) {
        int x = stats.at<int>(i, cv::CC_STAT_LEFT), y = stats.at<int>(i, cv::CC_STAT_TOP);
        int w = stats.at<int>(i, cv::CC_STAT_WIDTH), h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        int area = stats.at<int>(i, cv::CC_STAT_AREA);
        bool edge = x == 0 || y == 0 || x + w == binary.cols || y + h == binary.rows;
        if (area < 200) specks++;
        if (!edge && area > bestArea) { bestArea = area; best = i; }
    }
    holes = 0;
    if (best < 0) return;
    cv::Mat inside = ~(labels == best), l2, s2, c2;
    int n2 = cv::connectedComponentsWithStats(inside, l2, s2, c2, 4);
    for (int i = 1; i < n2; i++) {
        int x = s2.at<int>(i, cv::CC_STAT_LEFT), y = s2.at<int>(i, cv::CC_STAT_TOP);
        int w = s2.at<int>(i, cv::CC_STAT_WIDTH), h = s2.at<int>(i, cv::CC_STAT_HEIGHT);
        if (!(x == 0 || y == 0 || x + w == binary.cols || y + h == binary.rows)) holes++;
    }
}

// opening then closing with square elements of the given sizes
static void openClose(cv::Mat &binary, cv::Mat &out, int openSize, int closeSize) {
    cv::morphologyEx(binary, out, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(openSize, openSize)));
    cv::morphologyEx(out, out, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(closeSize, closeSize)));
}

static void saveImage(const std::string &name, const cv::Mat &img) {
    fs::create_directories(OUT);
    cv::imwrite(OUT + "/" + name, img);
}

// ===========================================================================
// Task 1
// ===========================================================================

// ISODATA on one image: iterations, final means, and both cutoff placements
static int isodata(const std::string &path) {
    cv::Mat frame = loadFrame(path), dark;
    darknessImage(frame, dark);
    float d, l;
    int iters = isodataMeans(dark, d, l);
    printf("%s: %d iterations, dark mean %.1f, light mean %.1f\n", path.c_str(), iters, d, l);
    printf("  cutoff at 40%%: %d   (midpoint 50%%: %d)\n", (int)(d + 0.4f * (l - d)), (int)(d + 0.5f * (l - d)));
    return 0;
}

// midpoint vs 40% cutoff: is the object still found as its own region?
static int cutoffs(const std::vector<std::string> &paths) {
    printf("%-14s %6s %8s %8s %8s %8s\n", "image", "", "cutoff", "objArea", "cutoff", "objArea");
    printf("%-14s %6s %17s %17s\n", "", "", "midpoint (50%)", "40%");
    for (const std::string &p : paths) {
        cv::Mat frame = loadFrame(p), dark;
        darknessImage(frame, dark);
        float d, l;
        isodataMeans(dark, d, l);
        printf("%-14s %6s", stem(p).c_str(), "");
        for (float frac : {0.5f, 0.4f}) {
            int T = (int)(d + frac * (l - d));
            cv::Mat bin, cl, map;
            thresholdImage(frame, bin, T);
            cleanupImage(bin, cl);
            Region r;
            RegionFeatures f;
            int area = mainRegion(cl, map, r, f) ? r.area : 0;
            printf(" %8d %8d", T, area);
        }
        printf("\n");
    }
    printf("objArea = area of the biggest region not touching the border (0 = object lost)\n");
    return 0;
}

// ===========================================================================
// Task 2
// ===========================================================================

// opening / closing sizes: area, length, and holes of the main region
static int cleanupSizes(const std::vector<std::string> &paths) {
    int variants[][2] = {{3, 5}, {5, 5}, {9, 5}, {3, 9}};
    for (const std::string &p : paths) {
        cv::Mat frame = loadFrame(p), bin;
        thresholdImage(frame, bin);
        printf("%s\n", stem(p).c_str());
        for (auto &v : variants) {
            cv::Mat cl, map;
            openClose(bin, cl, v[0], v[1]);
            Region r;
            RegionFeatures f;
            int specks, holes;
            specksAndHoles(cl, specks, holes);
            if (!mainRegion(cl, map, r, f)) { printf("  open %dx%d close %dx%d: no object\n", v[0], v[0], v[1], v[1]); continue; }
            printf("  open %dx%d close %dx%d: area %6d  length %4.0f  holes %d\n",
                   v[0], v[0], v[1], v[1], r.area, f.maxE1 - f.minE1, holes);
            if (v[1] == 5 && (v[0] == 3 || v[0] == 5)) {
                cv::Mat img = frame.clone();
                drawFeatures(img, f, cv::Scalar(0, 160, 0));
                saveImage("open" + std::to_string(v[0]) + "_" + stem(p) + ".png", img);
            }
        }
    }
    return 0;
}

// median filter vs the chosen opening + closing
static int median(const std::vector<std::string> &paths) {
    printf("%-14s %-22s %7s %6s\n", "image", "method", "specks", "holes");
    for (const std::string &p : paths) {
        cv::Mat frame = loadFrame(p), bin;
        thresholdImage(frame, bin);
        cv::Mat m5, m9, oc;
        cv::medianBlur(bin, m5, 5);
        cv::medianBlur(bin, m9, 9);
        cleanupImage(bin, oc);
        std::pair<const char *, cv::Mat *> methods[] = {
            {"none", &bin}, {"median 5x5", &m5}, {"median 9x9", &m9}, {"open 3x3 + close 5x5", &oc}};
        for (auto &m : methods) {
            int specks, holes;
            specksAndHoles(*m.second, specks, holes);
            printf("%-14s %-22s %7d %6d\n", stem(p).c_str(), m.first, specks, holes);
        }
        saveImage("median_none_" + stem(p) + ".png", bin);
        saveImage("median_5_" + stem(p) + ".png", m5);
        saveImage("median_9_" + stem(p) + ".png", m9);
        saveImage("median_openclose_" + stem(p) + ".png", oc);
    }
    return 0;
}

// ===========================================================================
// Task 4
// ===========================================================================

// custom moment code vs cv::moments / cv::HuMoments on the same region
static int moments(const std::vector<std::string> &paths) {
    for (const std::string &p : paths) {
        cv::Mat frame = loadFrame(p), bin, cl, map;
        thresholdImage(frame, bin);
        cleanupImage(bin, cl);
        Region r;
        RegionFeatures f;
        if (!mainRegion(cl, map, r, f)) continue;
        cv::Moments m = cv::moments(map == r.id, true);
        double hu[7];
        cv::HuMoments(m, hu);
        double theta = 0.5 * std::atan2(2 * m.mu11, m.mu20 - m.mu02);
        printf("%-10s angle %7.2f (cv %7.2f)  hu1 %.5f (cv %.5f)  hu2 %.5f (cv %.5f)\n", stem(p).c_str(),
               f.theta * 180 / CV_PI, theta * 180 / CV_PI, f.hu1, hu[0], f.hu2, hu[1]);
    }
    return 0;
}

// rotate / scale the image around the object's centroid and recompute the features
static int invariance(const std::string &path) {
    cv::Mat frame = loadFrame(path), bin, cl, map;
    thresholdImage(frame, bin);
    cleanupImage(bin, cl);
    Region r0;
    RegionFeatures f0;
    if (!mainRegion(cl, map, r0, f0)) return -1;

    double configs[][2] = {{0, 1.0}, {30, 1.0}, {90, 1.0}, {45, 0.8}, {0, 0.7}};
    printf("%s (rotation about the centroid, BORDER_REPLICATE)\n", stem(path).c_str());
    for (auto &c : configs) {
        cv::Mat M = cv::getRotationMatrix2D(cv::Point2f((float)f0.cx, (float)f0.cy), c[0], c[1]), warped;
        cv::warpAffine(frame, warped, M, frame.size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        std::vector<Region> rs;
        std::vector<RegionFeatures> fs;
        if (analyzeFrame(warped, map, rs, fs) == 0) { printf("  rotate %4.0f scale %.1f: no region\n", c[0], c[1]); continue; }
        printf("  rotate %4.0f scale %.1f: percent filled %.3f  h/w %.3f  hu1 %.4f  hu2 %.4f\n", c[0], c[1],
               fs[0].percentFilled, fs[0].hwRatio, fs[0].hu1, fs[0].hu2);
    }
    return 0;
}

// ===========================================================================
// Tasks 7 and 9: decision margins
// ===========================================================================

// margin = distance to the nearest wrong class / distance to the true class
static int margins(const std::string &dbFile, const std::string &dir, cv::dnn::Net *net) {
    std::vector<DBEntry> db;
    std::vector<float> stdevs;
    readDB(dbFile, db);
    featureStdevs(db, stdevs);
    float worst = 1e30f;
    std::string worstName;
    for (const std::string &p : listImages(dir)) {
        std::string truth = labelFromFilename(p);
        cv::Mat frame = loadFrame(p), map;
        std::vector<Region> rs;
        std::vector<RegionFeatures> fs;
        if (analyzeFrame(frame, map, rs, fs) == 0) continue;
        std::vector<float> v = fs[0].vec();
        if (net && computeEmbedding(frame, fs[0], *net, v) != 0) continue;

        float dTrue = 1e30f, dWrong = 1e30f;
        std::string wrongLabel;
        for (const DBEntry &e : db) {
            float d = net ? cosineDistance(v, e.feat) : scaledDistance(v, e.feat, stdevs);
            if (e.label == truth) dTrue = std::min(dTrue, d);
            else if (d < dWrong) { dWrong = d; wrongLabel = e.label; }
        }
        float ratio = dWrong / std::max(dTrue, 1e-6f);
        printf("%-10s true %.3f  nearest wrong %-7s %.3f  margin %8.1f\n", stem(p).c_str(), dTrue,
               wrongLabel.c_str(), dWrong, ratio);
        if (ratio < worst) { worst = ratio; worstName = stem(p); }
    }
    printf("smallest margin: %.1f (%s)\n", worst, worstName.c_str());
    return 0;
}

// the aligned crops that are given to ResNet18
static int rois(cv::dnn::Net &net, const std::vector<std::string> &paths) {
    for (const std::string &p : paths) {
        cv::Mat frame = loadFrame(p), map, roi;
        std::vector<Region> rs;
        std::vector<RegionFeatures> fs;
        std::vector<float> emb;
        if (analyzeFrame(frame, map, rs, fs) == 0 || computeEmbedding(frame, fs[0], net, emb, &roi) != 0) continue;
        saveImage("roi_" + stem(p) + ".png", roi);
        printf("%-10s crop %dx%d, embedding %zu values\n", stem(p).c_str(), roi.cols, roi.rows, emb.size());
    }
    return 0;
}

// ===========================================================================
// Extensions
// ===========================================================================

// unknown detection: same-object training distances, the threshold, and the
// largest distance of a correctly classified video frame
static int unknownDist(const std::string &dbFile, const std::string &video, const std::string &segFile) {
    std::vector<DBEntry> db;
    std::vector<float> stdevs;
    readDB(dbFile, db);
    featureStdevs(db, stdevs);
    for (size_t i = 0; i < db.size(); i++)
        for (size_t j = i + 1; j < db.size(); j++)
            if (db[i].label == db[j].label)
                printf("training pair %-7s distance %.3f\n", db[i].label.c_str(), scaledDistance(db[i].feat, db[j].feat, stdevs));
    printf("threshold = 2 x largest = %.3f\n", unknownThreshold(db, stdevs));

    // video: true label of each frame from the segments file
    struct Segment { double a, b; std::string label; };
    std::vector<Segment> segs;
    std::ifstream in(segFile);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::stringstream ss(line);
        std::string a, b, l;
        std::getline(ss, a, ',');
        std::getline(ss, b, ',');
        std::getline(ss, l);
        segs.push_back({atof(a.c_str()), atof(b.c_str()), l});
    }
    cv::VideoCapture cap(video);
    double fps = cap.get(cv::CAP_PROP_FPS) > 0 ? cap.get(cv::CAP_PROP_FPS) : 30;
    cv::Mat src, frame, map;
    float maxCorrect = 0;
    for (int k = 0; cap.read(src); k++) {
        std::string truth;
        for (const Segment &s : segs) if (k / fps >= s.a && k / fps < s.b) truth = s.label;
        if (truth.empty()) continue;
        resizeForProcessing(src, frame);
        std::vector<Region> rs;
        std::vector<RegionFeatures> fs;
        if (analyzeFrame(frame, map, rs, fs) == 0) continue;
        float d;
        if (classifyNN(fs[0].vec(), db, stdevs, d) == truth) maxCorrect = std::max(maxCorrect, d);
    }
    printf("largest distance of a correctly classified video frame: %.3f\n", maxCorrect);
    return 0;
}

// draws a feature box and its primary axis
static void drawBox(cv::Mat &img, const RegionFeatures &f, const cv::Scalar &color) {
    double c = std::cos(f.theta), s = std::sin(f.theta);
    auto pt = [&](double a, double b) {
        return cv::Point((int)std::lround(f.cx + a * c - b * s), (int)std::lround(f.cy + a * s + b * c));
    };
    cv::Point p[4] = {pt(f.minE1, f.minE2), pt(f.maxE1, f.minE2), pt(f.maxE1, f.maxE2), pt(f.minE1, f.maxE2)};
    for (int k = 0; k < 4; k++) cv::line(img, p[k], p[(k + 1) % 4], color, 2, cv::LINE_AA);
    cv::line(img, pt(f.minE1, 0), pt(f.maxE1, 0), color, 1, cv::LINE_AA);
}

// axis-of-least-moment box (green) vs cv::minAreaRect (magenta) on the same region
static int boxes(const std::vector<std::string> &paths) {
    for (const std::string &p : paths) {
        cv::Mat frame = loadFrame(p), bin, cl, map;
        thresholdImage(frame, bin);
        cleanupImage(bin, cl);
        Region r;
        RegionFeatures a, b;
        if (!mainRegion(cl, map, r, a)) continue;
        computeFeaturesOpenCV(map, r.id, b);
        printf("%-10s custom: angle %6.1f fill %.3f h/w %.3f | minAreaRect: angle %6.1f fill %.3f h/w %.3f\n",
               stem(p).c_str(), a.theta * 180 / CV_PI, a.percentFilled, a.hwRatio,
               b.theta * 180 / CV_PI, b.percentFilled, b.hwRatio);
        cv::Mat img = frame.clone();
        drawBox(img, a, cv::Scalar(0, 170, 0));
        drawBox(img, b, cv::Scalar(200, 0, 200));
        saveImage("boxes_" + stem(p) + ".png", img);
    }
    return 0;
}

// custom threshold + cleanup vs Otsu on grayscale + morphologyEx
static int otsu(const std::string &path) {
    cv::Mat frame = loadFrame(path), bin, cl;
    int T = thresholdImage(frame, bin);
    cleanupImage(bin, cl);
    cv::Mat gray, blurred, ob, oc;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, blurred, cv::Size(5, 5), 0);
    double To = cv::threshold(blurred, ob, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
    openClose(ob, oc, 3, 5);
    printf("%s: custom cutoff %d, Otsu cutoff %.0f\n", stem(path).c_str(), T, To);

    cv::Mat c3, o3, row;
    cv::cvtColor(cl, c3, cv::COLOR_GRAY2BGR);
    cv::cvtColor(oc, o3, cv::COLOR_GRAY2BGR);
    cv::hconcat(std::vector<cv::Mat>{frame, c3, o3}, row);
    saveImage("otsu_" + stem(path) + ".png", row);
    return 0;
}

// custom nearest neighbor vs cv::ml::KNearest, with both feature versions
static int knn(const std::string &dbFile, const std::string &dbCvFile, const std::vector<std::string> &dirs) {
    int same = 0, total = 0;
    float maxDiff = 0;
    for (int useCv = 0; useCv < 2; useCv++) {
        setUseOpenCV(useCv == 1);
        std::vector<DBEntry> db;
        std::vector<float> stdevs;
        readDB(useCv ? dbCvFile : dbFile, db);
        featureStdevs(db, stdevs);
        for (const std::string &dir : dirs) {
            for (const std::string &p : listImages(dir)) {
                cv::Mat frame = loadFrame(p), map;
                std::vector<Region> rs;
                std::vector<RegionFeatures> fs;
                if (analyzeFrame(frame, map, rs, fs) == 0) continue;
                float d1, d2;
                std::string a = classifyNN(fs[0].vec(), db, stdevs, d1);
                std::string b = classifyKNearest(fs[0].vec(), db, stdevs, d2);
                total++;
                if (a == b) same++;
                maxDiff = std::max(maxDiff, std::fabs(d1 - d2));
            }
        }
    }
    printf("same decision on %d / %d images, largest distance difference %.6f\n", same, total, maxDiff);
    return 0;
}


// ===========================================================================
// main
// ===========================================================================
int main(int argc, char *argv[]) {
    if (argc < 3) {
        printf("Usage: %s <command> <arguments>   (commands are listed at the top of experiments.cpp)\n", argv[0]);
        return -1;
    }
    std::string cmd = argv[1];
    std::vector<std::string> rest(argv + 2, argv + argc);

    if (cmd == "isodata") return isodata(rest[0]);
    if (cmd == "cutoffs") return cutoffs(rest);
    if (cmd == "cleanup") return cleanupSizes(rest);
    if (cmd == "median") return median(rest);
    if (cmd == "moments") return moments(rest);
    if (cmd == "invariance") return invariance(rest[0]);
    if (cmd == "margins" && rest.size() >= 2) return margins(rest[0], rest[1], nullptr);
    if (cmd == "unknowndist" && rest.size() >= 3) return unknownDist(rest[0], rest[1], rest[2]);
    if (cmd == "boxes") return boxes(rest);
    if (cmd == "otsu") return otsu(rest[0]);
    if (cmd == "knn" && rest.size() >= 3) return knn(rest[0], rest[1], std::vector<std::string>(rest.begin() + 2, rest.end()));

    // the two commands that need the network
    if ((cmd == "embmargins" && rest.size() >= 3) || (cmd == "rois" && rest.size() >= 2)) {
        cv::dnn::Net net;
        if (loadEmbeddingNet(rest[0], net) != 0) {
            printf("Could not load network %s\n", rest[0].c_str());
            return -1;
        }
        if (cmd == "embmargins") return margins(rest[1], rest[2], &net);
        return rois(net, std::vector<std::string>(rest.begin() + 1, rest.end()));
    }

    printf("Unknown command or missing arguments: %s\n", cmd.c_str());
    return -1;
}
