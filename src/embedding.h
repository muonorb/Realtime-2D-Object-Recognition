/*
  CS 5330 Project 3 - Real-time 2-D Object Recognition
  embedding.h

  Task 9: one-shot classification with ResNet18 embeddings.
  Connects my Task 4 features to Prof. Maxwell's prepEmbeddingImage and
  getEmbedding (embedutil.h), and compares embeddings by cosine distance.
*/

#ifndef EMBEDDING_H
#define EMBEDDING_H

#include <string>
#include <vector>
#include "opencv2/opencv.hpp"
#include "opencv2/dnn.hpp"
#include "features.h"
#include "objectdb.h"

// Loads the ONNX network.  Returns 0 on success.
int loadEmbeddingNet(const std::string &path, cv::dnn::Net &net);

// Steps A-E: rotates the original frame so the region's primary axis is
// horizontal, crops the region's box, and runs ResNet18 on it.
// emb gets the 512 values.  If roi is not null it gets the cropped image.
int computeEmbedding(cv::Mat &frame, const RegionFeatures &f, cv::dnn::Net &net,
                     std::vector<float> &emb, cv::Mat *roi = nullptr);

// 1 - cos(angle between a and b): 0 = same direction, up to 2 = opposite.
float cosineDistance(const std::vector<float> &a, const std::vector<float> &b);

// Label of the database entry with the smallest cosine distance.
std::string classifyCosine(const std::vector<float> &emb, const std::vector<DBEntry> &db, float &dist);

#endif
