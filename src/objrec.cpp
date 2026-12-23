/*
  CS 5330 Project 3 - Real-time 2-D Object Recognition
  objrec.cpp

  The main program.  Every mode is one function below, in task order.

  Tasks 1-4  ./objrec show <image> [out_dir] [--nowindow]
               Runs threshold -> cleanup -> regions -> features on one image,
               shows each stage in a window, prints the features, and saves
               the stage images to out_dir (default output/show).

  Task 5     ./objrec train <image_dir> <db.csv> [--oneshot]
               Builds the object database from labeled images
               (label = file name up to the last '_', banana_1.jpeg -> banana).
               --oneshot keeps only the first image of each object.

  Task 6     ./objrec classify <db.csv> <image_or_dir> [out_dir]
               Labels the biggest object in each image; saves the annotated
               images to out_dir (default output/results).

  Task 7     ./objrec evaluate <db.csv> <image_dir> [matrix.csv]
               Confusion matrix and accuracy over labeled images.
             ./objrec evalvideo <db.csv> <video> <segments.csv> [matrix.csv]
               The same over every video frame; segments.csv gives the true
               label of each time range:  start_seconds,end_seconds,label

  Task 8     ./objrec record <db.csv> <video_in> <video_out>
               Writes a labeled copy of a video (the demo video).
             ./objrec live <db.csv> [camera_id | video_file]
               Live recognition.  Keys: n = add the biggest object to the
               database (asks for a label in the terminal), q = quit.

  Task 9     ./objrec embtrain     <net.onnx> <image_dir> <emb.csv> [--oneshot]
             ./objrec embeval      <net.onnx> <emb.csv> <image_dir> [matrix.csv]
             ./objrec embevalvideo <net.onnx> <emb.csv> <video> <segments.csv> [matrix.csv]
               Training and evaluation with 512-value ResNet18 embeddings and
               the cosine distance instead of the shape features.

  Extensions ./objrec embplot <net.onnx> <plot.png> <image_dir> [image_dir ...]
               2-D PCA plot of the embeddings.
             --unknown  (classify, evaluate, evalvideo, record, live)
               Label an object "unknown" when it is farther than
               2 x the largest same-object training distance from every entry.
             --opencv   (any mode except show)
               Use OpenCV's built-in functions (Otsu threshold, morphologyEx,
               moments / HuMoments / minAreaRect, ml::KNearest) instead of the
               custom implementation.  Train and test with the same setting.

  reproduce.sh runs every mode in order.
*/

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "opencv2/opencv.hpp"
#include "threshold.h"
#include "cleanup.h"
#include "segment.h"
#include "features.h"
#include "pipeline.h"
#include "objectdb.h"
#include "classify.h"
#include "embedding.h"

namespace fs = std::filesystem;

// ===========================================================================
// Shared helpers
// ===========================================================================

static void printFeat(const std::vector<float> &v) {
    printf("[");
    for (size_t i = 0; i < v.size(); i++) printf("%s%.4f", i ? ", " : "", v[i]);
    printf("]");
}

// makes sure the folder that will hold this file exists
static void makeParentDir(const std::string &file) {
    fs::path parent = fs::path(file).parent_path();
    if (!parent.empty()) fs::create_directories(parent);
}

// loads a database and the standard deviation of each feature
static bool loadDB(const std::string &dbFile, std::vector<DBEntry> &db, std::vector<float> &stdevs) {
    if (readDB(dbFile, db) <= 0) {
        printf("Database %s is empty or missing\n", dbFile.c_str());
        return false;
    }
    featureStdevs(db, stdevs);
    return true;
}

// draws the oriented box and axis, and the label in large text above the object
static void drawLabel(cv::Mat &img, const RegionFeatures &f, const std::string &label) {
    drawFeatures(img, f, cv::Scalar(0, 160, 0));
    int base = 0;
    cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 1.0, 2, &base);
    // place the text above the object's topmost point, kept inside the image
    double top = f.cy + std::min({f.minE1 * std::sin(f.theta) + f.minE2 * std::cos(f.theta),
                                  f.minE1 * std::sin(f.theta) + f.maxE2 * std::cos(f.theta),
                                  f.maxE1 * std::sin(f.theta) + f.minE2 * std::cos(f.theta),
                                  f.maxE1 * std::sin(f.theta) + f.maxE2 * std::cos(f.theta)});
    int x = std::clamp((int)f.cx - ts.width / 2, 2, std::max(2, img.cols - ts.width - 2));
    int y = std::clamp((int)top - 10, ts.height + 6, img.rows - 6);
    cv::rectangle(img, cv::Rect(x - 4, y - ts.height - 6, ts.width + 8, ts.height + 12),
                  cv::Scalar(0, 0, 0), cv::FILLED);
    cv::putText(img, label, cv::Point(x, y), cv::FONT_HERSHEY_SIMPLEX, 1.0,
                cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
}

// Extension: with --unknown, objects too far from every entry are labeled "unknown"
static bool g_detectUnknown = false;

static float unknownCutoff(const std::vector<DBEntry> &db, const std::vector<float> &stdevs) {
    if (!g_detectUnknown) return -1;
    float t = unknownThreshold(db, stdevs);
    if (t < 0) printf("Unknown detection needs two training entries of some object; turned off\n");
    else printf("Unknown-object threshold: %.3f\n", t);
    return t;
}

// Task 6 decision for the shape features: nearest neighbor (custom or
// cv::ml::KNearest with --opencv), then the unknown check
static std::string labelShape(const std::vector<float> &vec, const std::vector<DBEntry> &db,
                              const std::vector<float> &stdevs, float cutoff, float &dist) {
    std::string label = useOpenCV() ? classifyKNearest(vec, db, stdevs, dist) : classifyNN(vec, db, stdevs, dist);
    if (cutoff > 0 && dist > cutoff) label = "unknown";
    return label;
}

// the vector used for classification: the 4 shape features (Task 4),
// or the 512-value ResNet18 embedding (Task 9) when a network is given
static int describe(cv::Mat &frame, const RegionFeatures &f, cv::dnn::Net *net, std::vector<float> &vec) {
    if (!net) {
        vec = f.vec();
        return 0;
    }
    return computeEmbedding(frame, f, *net, vec);
}

// sorted database labels, plus "unknown" last when unknown detection is on
static std::vector<std::string> classList(const std::vector<DBEntry> &db, bool withUnknown) {
    std::vector<std::string> classes;
    for (const DBEntry &e : db) {
        if (std::find(classes.begin(), classes.end(), e.label) == classes.end()) classes.push_back(e.label);
    }
    std::sort(classes.begin(), classes.end());
    if (withUnknown) classes.push_back("unknown");
    return classes;
}

// prints the confusion matrix (rows = true, columns = predicted) and the
// accuracy, and saves the matrix as CSV
static void reportMatrix(const std::vector<std::string> &classes, const std::vector<std::vector<int>> &matrix,
                         int correct, int total, const std::string &csvFile) {
    int n = (int)classes.size();
    printf("\nConfusion matrix (rows = true, columns = predicted)\n%-8s", "");
    for (const std::string &c : classes) printf("%8s", c.c_str());
    printf("\n");
    for (int i = 0; i < n; i++) {
        printf("%-8s", classes[i].c_str());
        for (int j = 0; j < n; j++) printf("%8d", matrix[i][j]);
        printf("\n");
    }
    printf("\nAccuracy: %d / %d = %.1f%%\n", correct, total, total ? 100.0 * correct / total : 0.0);

    makeParentDir(csvFile);
    std::ofstream out(csvFile);
    out << "true\\predicted";
    for (const std::string &c : classes) out << "," << c;
    out << "\n";
    for (int i = 0; i < n; i++) {
        out << classes[i];
        for (int j = 0; j < n; j++) out << "," << matrix[i][j];
        out << "\n";
    }
    printf("Saved %s\n", csvFile.c_str());
}

// ===========================================================================
// Tasks 1-4: show every stage of the pipeline on one image
// (--nowindow only saves the images, for scripts)
// ===========================================================================
static bool g_showWindows = true;

static int showStages(const std::string &path, const std::string &outDir) {
    cv::Mat src = cv::imread(path, cv::IMREAD_COLOR), frame;
    if (src.empty()) {
        printf("Could not read image %s\n", path.c_str());
        return -1;
    }
    resizeForProcessing(src, frame);

    // Task 1: threshold
    cv::Mat binary;
    int cutoff = thresholdImage(frame, binary);
    // Task 2: cleanup
    cv::Mat cleaned;
    cleanupImage(binary, cleaned);
    // Task 3: regions, before and after removing small / border regions
    cv::Mat allMap, regionMap, allColored, regionColored;
    std::vector<Region> allRegions, regions;
    int nAll = segmentRegions(cleaned, allMap, allRegions, 500, 8, false);
    int n = segmentRegions(cleaned, regionMap, regions);
    colorRegions(allMap, nAll, allColored);
    colorRegions(regionMap, n, regionColored);
    // Task 4: features of every kept region
    cv::Mat featImg = frame.clone();
    printf("%s: cutoff %d, %d region(s) over 500 px, %d kept\n", path.c_str(), cutoff, nAll, n);
    printf("  features = [percent filled, height/width, hu1, hu2]\n");
    for (const Region &r : regions) {
        RegionFeatures f;
        if (computeFeatures(regionMap, r.id, f) != 0) continue;
        drawFeatures(featImg, f, cv::Scalar(0, 160, 0));
        printf("  region %d: area %d, angle %.1f deg, features ", r.id, r.area, f.theta * 180.0 / CV_PI);
        printFeat(f.vec());
        printf("\n");
    }

    // save every stage, then show them
    std::string stem = fs::path(path).stem().string();
    fs::create_directories(outDir);
    cv::imwrite(outDir + "/thresh_" + stem + ".png", binary);
    cv::imwrite(outDir + "/clean_" + stem + ".png", cleaned);
    cv::imwrite(outDir + "/allregions_" + stem + ".png", allColored);
    cv::imwrite(outDir + "/regions_" + stem + ".png", regionColored);
    cv::imwrite(outDir + "/features_" + stem + ".png", featImg);
    printf("Saved the stage images to %s/\n", outDir.c_str());
    if (!g_showWindows) return 0;

    cv::imshow("1 Thresholded", binary);
    cv::imshow("2 Cleaned", cleaned);
    cv::imshow("3 Regions", regionColored);
    cv::imshow("4 Features", featImg);
    printf("Press any key in a window to quit.\n");
    cv::waitKey(0);
    return 0;
}

// ===========================================================================
// Task 5 (and Task 9): training from a directory of labeled images
// net = nullptr: shape features, otherwise ResNet18 embeddings
// ===========================================================================
static int trainFromImages(const std::string &dir, const std::string &dbFile, bool oneShot,
                           cv::dnn::Net *net) {
    std::vector<std::string> files = listImages(dir);
    printf("Training from %zu images in %s%s, using %s\n", files.size(), dir.c_str(),
           oneShot ? " (one-shot: first image per object)" : "", net ? "ResNet18 embeddings" : "shape features");
    makeParentDir(dbFile);

    bool first = true;   // the first write empties the old database
    int saved = 0;
    std::vector<std::string> seen;
    for (const std::string &path : files) {
        std::string label = labelFromFilename(path);
        if (oneShot && std::find(seen.begin(), seen.end(), label) != seen.end()) continue;

        cv::Mat src = cv::imread(path, cv::IMREAD_COLOR), frame, regionMap;
        if (src.empty()) { printf("  skip %s (cannot read)\n", path.c_str()); continue; }
        resizeForProcessing(src, frame);

        std::vector<Region> regions;
        std::vector<RegionFeatures> feats;
        if (analyzeFrame(frame, regionMap, regions, feats) == 0) {
            printf("  skip %s (no object found)\n", path.c_str());
            continue;
        }

        // one object per training image: use the biggest region
        std::vector<float> vec;
        if (describe(frame, feats[0], net, vec) != 0) {
            printf("  skip %s (could not compute the embedding)\n", path.c_str());
            continue;
        }
        appendToDB(dbFile, label, vec, first);
        first = false;
        saved++;
        seen.push_back(label);

        printf("  %-10s %-28s ", label.c_str(), fs::path(path).filename().c_str());
        if (net) printf("(%zu values)", vec.size());
        else printFeat(vec);
        printf("\n");
    }
    printf("Saved %d entries to %s\n", saved, dbFile.c_str());
    return 0;
}

// ===========================================================================
// Task 6: classify the biggest object in each image
// ===========================================================================
static int classifyImages(const std::string &dbFile, const std::string &input, const std::string &outDir) {
    std::vector<DBEntry> db;
    std::vector<float> stdevs;
    if (!loadDB(dbFile, db, stdevs)) return -1;
    float cutoff = unknownCutoff(db, stdevs);

    std::vector<std::string> files;
    if (fs::is_directory(input)) files = listImages(input);
    else files.push_back(input);
    fs::create_directories(outDir);

    for (const std::string &path : files) {
        cv::Mat src = cv::imread(path, cv::IMREAD_COLOR), frame, regionMap;
        if (src.empty()) { printf("  skip %s (cannot read)\n", path.c_str()); continue; }
        resizeForProcessing(src, frame);

        std::vector<Region> regions;
        std::vector<RegionFeatures> feats;
        std::string name = fs::path(path).filename().string();
        if (analyzeFrame(frame, regionMap, regions, feats) == 0) {
            printf("  %-18s -> (no object found)\n", name.c_str());
            continue;
        }

        float dist;
        std::string label = labelShape(feats[0].vec(), db, stdevs, cutoff, dist);
        printf("  %-18s -> %-8s (distance %.2f)\n", name.c_str(), label.c_str(), dist);

        cv::Mat output = frame.clone();
        drawLabel(output, feats[0], label);
        cv::imwrite(outDir + "/result_" + fs::path(path).stem().string() + ".png", output);
    }
    printf("Annotated images saved to %s/\n", outDir.c_str());
    return 0;
}

// ===========================================================================
// Task 7 (and Task 9): confusion matrix over a directory of labeled images
// net = nullptr: shape features + scaled Euclidean distance
// otherwise:     ResNet18 embeddings + cosine distance
// ===========================================================================
static int evaluateImages(const std::string &dbFile, const std::string &dir, const std::string &csvFile,
                          cv::dnn::Net *net) {
    std::vector<DBEntry> db;
    std::vector<float> stdevs;
    if (!loadDB(dbFile, db, stdevs)) return -1;
    float cutoff = net ? -1 : unknownCutoff(db, stdevs);

    std::vector<std::string> classes = classList(db, cutoff > 0);
    auto index = [&](const std::string &label) {
        return (int)(std::find(classes.begin(), classes.end(), label) - classes.begin());
    };
    int n = (int)classes.size();
    std::vector<std::vector<int>> matrix(n, std::vector<int>(n, 0));   // [true][predicted]
    int total = 0, correct = 0, missed = 0;

    for (const std::string &path : listImages(dir)) {
        std::string truth = labelFromFilename(path);
        if (index(truth) == n) { printf("  skip %s (label not in database)\n", path.c_str()); continue; }

        cv::Mat src = cv::imread(path, cv::IMREAD_COLOR), frame, regionMap;
        if (src.empty()) continue;
        resizeForProcessing(src, frame);
        std::vector<Region> regions;
        std::vector<RegionFeatures> feats;
        total++;
        if (analyzeFrame(frame, regionMap, regions, feats) == 0) { missed++; continue; }

        std::vector<float> vec;
        if (describe(frame, feats[0], net, vec) != 0) { missed++; continue; }
        float dist;
        std::string pred = net ? classifyCosine(vec, db, dist) : labelShape(vec, db, stdevs, cutoff, dist);
        matrix[index(truth)][index(pred)]++;
        if (pred == truth) correct++;
        else printf("  wrong: %s labeled as %s\n", fs::path(path).filename().c_str(), pred.c_str());
    }

    if (missed) printf("%d image(s) with no object found (counted as wrong)\n", missed);
    reportMatrix(classes, matrix, correct, total, csvFile);
    return 0;
}

// ===========================================================================
// Task 7 (and Task 9) on a video: confusion matrix over every frame.
// The true label of a frame comes from the segments file (one line per
// object shown: start_seconds,end_seconds,label; end not included).
// Frames outside every segment, and frames with no object, are skipped.
// ===========================================================================
static int evaluateVideo(const std::string &dbFile, const std::string &videoFile, const std::string &segFile,
                         const std::string &csvFile, cv::dnn::Net *net) {
    std::vector<DBEntry> db;
    std::vector<float> stdevs;
    if (!loadDB(dbFile, db, stdevs)) return -1;
    float cutoff = net ? -1 : unknownCutoff(db, stdevs);

    // ---- read the time segments ----
    struct Segment { double start, end; std::string label; };
    std::vector<Segment> segments;
    std::ifstream in(segFile);
    if (!in) {
        printf("Could not open segments file %s\n", segFile.c_str());
        return -1;
    }
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::stringstream ss(line);
        std::string a, b, label;
        std::getline(ss, a, ',');
        std::getline(ss, b, ',');
        std::getline(ss, label);
        segments.push_back({std::strtod(a.c_str(), nullptr), std::strtod(b.c_str(), nullptr), label});
    }

    cv::VideoCapture cap(videoFile);
    if (!cap.isOpened()) {
        printf("Could not open video %s\n", videoFile.c_str());
        return -1;
    }
    double fps = cap.get(cv::CAP_PROP_FPS);
    if (fps <= 0) fps = 30;

    std::vector<std::string> classes = classList(db, cutoff > 0);
    auto index = [&](const std::string &label) {
        return (int)(std::find(classes.begin(), classes.end(), label) - classes.begin());
    };
    int n = (int)classes.size();
    std::vector<std::vector<int>> matrix(n, std::vector<int>(n, 0));   // [true][predicted]
    int total = 0, correct = 0, empty = 0, frameNo = 0;
    double msTotal = 0;   // processing time of the classified frames (no video decoding)

    cv::Mat src, frame, regionMap;
    while (cap.read(src)) {
        double t = frameNo++ / fps;
        std::string truth;
        for (const Segment &s : segments) {
            if (t >= s.start && t < s.end) truth = s.label;
        }
        if (truth.empty() || index(truth) == n) continue;

        resizeForProcessing(src, frame);
        auto t0 = std::chrono::steady_clock::now();
        std::vector<Region> regions;
        std::vector<RegionFeatures> feats;
        std::vector<float> vec;
        if (analyzeFrame(frame, regionMap, regions, feats) == 0 || describe(frame, feats[0], net, vec) != 0) {
            empty++;
            continue;
        }

        float dist;
        std::string pred = net ? classifyCosine(vec, db, dist) : labelShape(vec, db, stdevs, cutoff, dist);
        msTotal += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        matrix[index(truth)][index(pred)]++;
        total++;
        if (pred == truth) correct++;
    }

    printf("%d frames read, %d in a segment with no object found (skipped)\n", frameNo, empty);
    if (total) printf("Average processing time: %.2f ms per frame\n", msTotal / total);
    reportMatrix(classes, matrix, correct, total, csvFile);
    return 0;
}

// ===========================================================================
// Task 8: write a labeled copy of a video
// ===========================================================================
static int recordVideo(const std::string &dbFile, const std::string &inFile, const std::string &outFile) {
    std::vector<DBEntry> db;
    std::vector<float> stdevs;
    if (!loadDB(dbFile, db, stdevs)) return -1;
    float cutoff = unknownCutoff(db, stdevs);

    cv::VideoCapture cap(inFile);
    if (!cap.isOpened()) {
        printf("Could not open video %s\n", inFile.c_str());
        return -1;
    }
    double fps = cap.get(cv::CAP_PROP_FPS);
    if (fps <= 0) fps = 30;
    makeParentDir(outFile);

    cv::VideoWriter writer;
    cv::Mat src, frame, regionMap;
    int count = 0;
    while (cap.read(src)) {
        resizeForProcessing(src, frame);
        std::vector<Region> regions;
        std::vector<RegionFeatures> feats;
        analyzeFrame(frame, regionMap, regions, feats);

        cv::Mat display = frame.clone();
        for (const RegionFeatures &f : feats) {
            float dist;
            drawLabel(display, f, labelShape(f.vec(), db, stdevs, cutoff, dist));
        }

        // open the writer on the first frame, once the output size is known
        if (!writer.isOpened()) {
            writer.open(outFile, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps, display.size());
            if (!writer.isOpened()) {
                printf("Could not create %s\n", outFile.c_str());
                return -1;
            }
        }
        writer.write(display);
        if (++count % 300 == 0) printf("  %d frames\n", count);
    }
    printf("Wrote %d frames to %s\n", count, outFile.c_str());
    return 0;
}

// ===========================================================================
// Tasks 5, 6, 8: live camera or video file, press n to add an object
// ===========================================================================
static int liveMode(const std::string &dbFile, const std::string &source) {
    // a number means a camera id, anything else is a video file
    bool isCamera = !source.empty() && std::all_of(source.begin(), source.end(), ::isdigit);
    cv::VideoCapture cap;
    if (isCamera) cap.open(atoi(source.c_str()));
    else cap.open(source);
    if (!cap.isOpened()) {
        printf("Could not open %s %s\n", isCamera ? "camera" : "video", source.c_str());
        return -1;
    }
    printf("Live mode. Keys: n = add the biggest object to %s, q = quit\n", dbFile.c_str());

    // the database may be empty at first; objects then show "?" until trained
    std::vector<DBEntry> db;
    std::vector<float> stdevs;
    float cutoff = -1;
    if (readDB(dbFile, db) > 0) {
        featureStdevs(db, stdevs);
        cutoff = unknownCutoff(db, stdevs);
    }

    cv::Mat src, frame, regionMap;
    while (true) {
        cap >> src;
        if (src.empty()) break;
        resizeForProcessing(src, frame);

        std::vector<Region> regions;
        std::vector<RegionFeatures> feats;
        analyzeFrame(frame, regionMap, regions, feats);

        cv::Mat display = frame.clone();
        for (const RegionFeatures &f : feats) {
            float dist;
            std::string label = db.empty() ? "?" : labelShape(f.vec(), db, stdevs, cutoff, dist);
            drawLabel(display, f, label);
        }
        cv::imshow("Object recognition", display);

        // a video plays at about its normal speed; a camera just needs a short wait
        int key = cv::waitKey(isCamera ? 10 : 30);
        if (key == 'q') break;
        if (key == 'n') {
            if (feats.empty()) {
                printf("No object in view, nothing saved.\n");
                continue;
            }
            printf("Label for this object: ");
            fflush(stdout);
            std::string label;
            std::getline(std::cin, label);
            if (label.empty()) { printf("Empty label, nothing saved.\n"); continue; }
            makeParentDir(dbFile);
            appendToDB(dbFile, label, feats[0].vec());
            printf("Saved %s ", label.c_str());
            printFeat(feats[0].vec());
            printf("\n");
            // reload so the new object is recognized right away
            if (readDB(dbFile, db) > 0) {
                featureStdevs(db, stdevs);
                cutoff = unknownCutoff(db, stdevs);
            }
        }
    }
    return 0;
}

// ===========================================================================
// Extension: 2-D plot of the ResNet18 embeddings of every image in some
// directories, projected onto the first two eigenvectors (PCA)
// ===========================================================================
static int plotEmbeddings(cv::dnn::Net &net, const std::vector<std::string> &dirs, const std::string &outFile) {
    std::vector<std::string> labels;
    cv::Mat data;   // one embedding per row
    for (const std::string &dir : dirs) {
        for (const std::string &path : listImages(dir)) {
            cv::Mat src = cv::imread(path, cv::IMREAD_COLOR), frame, regionMap;
            if (src.empty()) continue;
            resizeForProcessing(src, frame);
            std::vector<Region> regions;
            std::vector<RegionFeatures> feats;
            std::vector<float> emb;
            if (analyzeFrame(frame, regionMap, regions, feats) == 0) continue;
            if (computeEmbedding(frame, feats[0], net, emb) != 0) continue;
            data.push_back(cv::Mat(1, (int)emb.size(), CV_32F, emb.data()).clone());
            labels.push_back(labelFromFilename(path));
        }
    }
    if (data.rows < 3) {
        printf("Need at least 3 images to plot\n");
        return -1;
    }

    // project onto the two eigenvectors with the largest eigenvalues
    cv::PCA pca(data, cv::Mat(), cv::PCA::DATA_AS_ROW, 2);
    cv::Mat proj = pca.project(data);   // rows x 2
    cv::Mat ev = pca.eigenvalues;
    cv::PCA full(data, cv::Mat(), cv::PCA::DATA_AS_ROW);   // all eigenvalues, for the variance share
    double share = (ev.at<float>(0) + ev.at<float>(1)) / cv::sum(full.eigenvalues)[0];
    printf("%d embeddings, the 2 axes hold %.0f%% of the variance\n", data.rows, 100 * share);

    // ---- draw: one color per object, legend on the right ----
    std::vector<std::string> classes = labels;
    std::sort(classes.begin(), classes.end());
    classes.erase(std::unique(classes.begin(), classes.end()), classes.end());
    static const cv::Scalar colors[] = {{0, 180, 230}, {40, 40, 40}, {200, 80, 0}, {0, 160, 0},
                                        {160, 0, 160}, {0, 0, 220}, {0, 128, 255}, {128, 128, 0}};

    const int W = 700, H = 560, M = 50, legendW = 130;
    cv::Mat plot(H, W + legendW, CV_8UC3, cv::Scalar(255, 255, 255));
    double minX, maxX, minY, maxY;
    cv::minMaxLoc(proj.col(0), &minX, &maxX);
    cv::minMaxLoc(proj.col(1), &minY, &maxY);
    auto toPx = [&](float x, float y) {
        return cv::Point(M + (int)((x - minX) / (maxX - minX) * (W - 2 * M)),
                         H - M - (int)((y - minY) / (maxY - minY) * (H - 2 * M)));
    };
    cv::rectangle(plot, cv::Point(M - 20, M - 20), cv::Point(W - M + 20, H - M + 20), cv::Scalar(180, 180, 180), 1);
    cv::putText(plot, "eigenvector 1", cv::Point(W / 2 - 60, H - 12), cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    cv::putText(plot, "eigenvector 2", cv::Point(4, M - 28), cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    for (int i = 0; i < proj.rows; i++) {
        int c = (int)(std::find(classes.begin(), classes.end(), labels[i]) - classes.begin());
        cv::circle(plot, toPx(proj.at<float>(i, 0), proj.at<float>(i, 1)), 8, colors[c % 8], cv::FILLED, cv::LINE_AA);
    }
    for (size_t c = 0; c < classes.size(); c++) {
        cv::Point p(W + 10, M + 30 * (int)c);
        cv::circle(plot, p, 8, colors[c % 8], cv::FILLED, cv::LINE_AA);
        cv::putText(plot, classes[c], p + cv::Point(16, 6), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    }
    makeParentDir(outFile);
    cv::imwrite(outFile, plot);
    printf("Saved %s\n", outFile.c_str());
    return 0;
}

// ===========================================================================
// main: read the flags, then run the requested mode
// ===========================================================================
static void usage(const char *prog) {
    printf("Usage (see the top of objrec.cpp for details):\n");
    printf("  %s show <image> [out_dir]                               Tasks 1-4\n", prog);
    printf("  %s train <image_dir> <db.csv> [--oneshot]              Task 5\n", prog);
    printf("  %s classify <db.csv> <image_or_dir> [out_dir]          Task 6\n", prog);
    printf("  %s evaluate <db.csv> <image_dir> [matrix.csv]          Task 7\n", prog);
    printf("  %s evalvideo <db.csv> <video> <segments.csv> [matrix.csv]\n", prog);
    printf("  %s record <db.csv> <video_in> <video_out>              Task 8\n", prog);
    printf("  %s live <db.csv> [camera_id | video_file]\n", prog);
    printf("  %s embtrain <net.onnx> <image_dir> <emb.csv> [--oneshot]  Task 9\n", prog);
    printf("  %s embeval <net.onnx> <emb.csv> <image_dir> [matrix.csv]\n", prog);
    printf("  %s embevalvideo <net.onnx> <emb.csv> <video> <segments.csv> [matrix.csv]\n", prog);
    printf("  %s embplot <net.onnx> <plot.png> <image_dir> [image_dir ...]  extension\n", prog);
    printf("  flags: --unknown, --opencv (extensions)\n");
}

int main(int argc, char *argv[]) {
    // flags can go anywhere; everything else is a positional argument
    bool oneShot = false;
    std::vector<std::string> a;
    for (int i = 0; i < argc; i++) {
        std::string s = argv[i];
        if (s == "--oneshot") oneShot = true;
        else if (s == "--unknown") g_detectUnknown = true;
        else if (s == "--opencv") setUseOpenCV(true);
        else if (s == "--nowindow") g_showWindows = false;
        else a.push_back(s);
    }
    int n = (int)a.size();
    if (n < 3) {
        usage(argv[0]);
        return -1;
    }
    std::string mode = a[1];

    if (mode == "show") return showStages(a[2], n > 3 ? a[3] : "output/show");
    if (mode == "train" && n >= 4) return trainFromImages(a[2], a[3], oneShot, nullptr);
    if (mode == "classify" && n >= 4) return classifyImages(a[2], a[3], n > 4 ? a[4] : "output/results");
    if (mode == "evaluate" && n >= 4) return evaluateImages(a[2], a[3], n > 4 ? a[4] : "output/confusion.csv", nullptr);
    if (mode == "evalvideo" && n >= 5)
        return evaluateVideo(a[2], a[3], a[4], n > 5 ? a[5] : "output/confusion_video.csv", nullptr);
    if (mode == "record" && n >= 5) return recordVideo(a[2], a[3], a[4]);
    if (mode == "live") return liveMode(a[2], n > 3 ? a[3] : "0");

    // Task 9 and the embedding plot need the network first
    if ((mode == "embtrain" || mode == "embeval" || mode == "embevalvideo" || mode == "embplot") && n >= 5) {
        cv::dnn::Net net;
        if (loadEmbeddingNet(a[2], net) != 0) {
            printf("Could not load network %s\n", a[2].c_str());
            return -1;
        }
        if (mode == "embtrain") return trainFromImages(a[3], a[4], oneShot, &net);
        if (mode == "embeval") return evaluateImages(a[3], a[4], n > 5 ? a[5] : "output/confusion_emb.csv", &net);
        if (mode == "embplot") return plotEmbeddings(net, std::vector<std::string>(a.begin() + 4, a.end()), a[3]);
        if (mode == "embevalvideo" && n >= 6)
            return evaluateVideo(a[3], a[4], a[5], n > 6 ? a[6] : "output/confusion_video_emb.csv", &net);
    }

    printf("Unknown mode or missing arguments: %s\n\n", mode.c_str());
    usage(argv[0]);
    return -1;
}
