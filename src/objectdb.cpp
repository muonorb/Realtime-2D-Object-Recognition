/*
  CS 5330 Project 3 - Real-time 2-D Object Recognition
  objectdb.cpp

  Task 5 implementation (see objectdb.h).
*/

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include "objectdb.h"

namespace fs = std::filesystem;

std::vector<std::string> listImages(const std::string &dir) {
    std::vector<std::string> files;
    for (const auto &entry : fs::directory_iterator(dir)) {
        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext == ".jpg" || ext == ".jpeg" || ext == ".png") files.push_back(entry.path().string());
    }
    std::sort(files.begin(), files.end());
    return files;
}

std::string labelFromFilename(const std::string &path) {
    std::string stem = fs::path(path).stem().string();
    size_t pos = stem.rfind('_');
    return (pos == std::string::npos) ? stem : stem.substr(0, pos);
}

int appendToDB(const std::string &file, const std::string &label,
               const std::vector<float> &feat, bool truncate) {
    std::ofstream out(file, truncate ? std::ios::trunc : std::ios::app);
    if (!out) return -1;
    out << label;
    for (float v : feat) out << "," << v;
    out << "\n";
    return 0;
}

int readDB(const std::string &file, std::vector<DBEntry> &db) {
    std::ifstream in(file);
    if (!in) return -1;

    db.clear();
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string field;
        DBEntry e;
        std::getline(ss, e.label, ',');   // first column is the label
        while (std::getline(ss, field, ',')) e.feat.push_back(std::strtof(field.c_str(), nullptr));
        if (!e.feat.empty()) db.push_back(e);
    }
    return (int)db.size();
}
