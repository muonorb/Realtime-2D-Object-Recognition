/*
  CS 5330 Project 3 - Real-time 2-D Object Recognition
  objectdb.h

  Task 5: the object database.  A plain CSV file, one known example per line:
      label,feature1,feature2,...
  Also the two helpers for labeled image folders.
*/

#ifndef OBJECTDB_H
#define OBJECTDB_H

#include <string>
#include <vector>

struct DBEntry {
    std::string label;
    std::vector<float> feat;
};

// Adds one labeled feature vector to the end of the file (creates it if needed).
// If truncate is true the file is emptied first.
int appendToDB(const std::string &file, const std::string &label,
               const std::vector<float> &feat, bool truncate = false);

// Reads every entry of the file into db.  Returns the number of entries, -1 if
// the file cannot be opened.
int readDB(const std::string &file, std::vector<DBEntry> &db);

// All .jpg / .jpeg / .png files in a directory, sorted so every run is the same.
std::vector<std::string> listImages(const std::string &dir);

// The label of a labeled image: file name up to the last '_'
// ("data/train/banana_1.jpeg" -> "banana").
std::string labelFromFilename(const std::string &path);

#endif
