#!/bin/bash
# CS 5330 Project 3
# Runs every task, evaluation, and analysis in order.
# Run from the project folder:   make && ./reproduce.sh
# Everything is written to output/.  Timings vary slightly between runs.

set -e
NET=model/resnet18-v2-7.onnx
DEV=data/dev_images
VIDEO=data/Test_Video.mp4
SEG=data/video_segments.csv
mkdir -p output

section() { echo; echo "=================== $1 ==================="; }
# runs a command only if the video has been downloaded (see readme.md)
video() { if [ -f "$VIDEO" ]; then "$@"; else echo "(skipped: $VIDEO not found, download it as described in readme.md)"; fi; }
# runs a command only if the ResNet18 model is in model/ (see readme.md)
net() { if [ -f "$NET" ]; then "$@"; else echo "(skipped: $NET not found, see readme.md)"; fi; }

section "Tasks 1-4: stage images, cutoffs, feature vectors"
for img in img1p3 img2P3 img3P3 img4P3 img5P3; do ./objrec show $DEV/$img.png output/show --nowindow; done

section "Task 1: ISODATA on the triangle, midpoint vs 40% cutoff"
./experiments isodata $DEV/img1p3.png
./experiments cutoffs $DEV/img1p3.png $DEV/img2P3.png $DEV/img3P3.png $DEV/img4P3.png $DEV/img5P3.png

section "Task 2: structuring-element sizes, median filter comparison"
./experiments cleanup $DEV/img1p3.png $DEV/img2P3.png $DEV/img4P3.png
./experiments median $DEV/img1p3.png $DEV/img2P3.png $DEV/img5P3.png

section "Task 4: custom moments vs cv::moments, invariance check"
./experiments moments $DEV/img1p3.png $DEV/img2P3.png $DEV/img3P3.png $DEV/img4P3.png $DEV/img5P3.png
./experiments invariance $DEV/img1p3.png

section "Task 5: training"
./objrec train data/train output/objects.csv

section "Task 6: classify the test images"
./objrec classify output/objects.csv data/test output/results

section "Task 7: confusion matrices (test images, video), decision margins"
./objrec evaluate output/objects.csv data/test output/confusion.csv
./experiments margins output/objects.csv data/test
video ./objrec evalvideo output/objects.csv $VIDEO $SEG output/confusion_video.csv

section "Task 8: labeled demo video"
video ./objrec record output/objects.csv $VIDEO output/demo_labeled.mp4

section "Task 9: ResNet18 one-shot embeddings vs one-shot features"
net ./objrec embtrain $NET data/train output/embeddings.csv --oneshot
net ./objrec embeval $NET output/embeddings.csv data/test output/confusion_emb.csv
video net ./objrec embevalvideo $NET output/embeddings.csv $VIDEO $SEG output/confusion_video_emb.csv
net ./experiments embmargins $NET output/embeddings.csv data/test
net ./experiments rois $NET data/train/*_1.jpeg
./objrec train data/train output/objects_oneshot.csv --oneshot
./objrec evaluate output/objects_oneshot.csv data/test output/confusion_oneshot.csv
video ./objrec evalvideo output/objects_oneshot.csv $VIDEO $SEG output/confusion_video_oneshot.csv

section "Extension: unknown-object detection"
rm -rf output/known_and_unknown && mkdir -p output/known_and_unknown
cp data/test/* data/unknown/* output/known_and_unknown/
./objrec evaluate output/objects.csv output/known_and_unknown output/confusion_unknown.csv --unknown
./objrec classify output/objects.csv data/unknown output/results_unknown --unknown
video ./experiments unknowndist output/objects.csv $VIDEO $SEG
video ./objrec evalvideo output/objects.csv $VIDEO $SEG output/confusion_video_unknown.csv --unknown

section "Extension: custom implementation vs OpenCV built-in functions"
./objrec train data/train output/objects_cv.csv --opencv
./objrec evaluate output/objects_cv.csv data/test output/confusion_cv.csv --opencv
video ./objrec evalvideo output/objects_cv.csv $VIDEO $SEG output/confusion_video_cv.csv --opencv
./objrec evaluate output/objects_cv.csv output/known_and_unknown output/confusion_cv_unknown.csv --opencv --unknown
./experiments boxes $DEV/img1p3.png $DEV/img2P3.png data/test/banana_2.jpeg
./experiments otsu data/test/banana_1.jpeg
./experiments knn output/objects.csv output/objects_cv.csv data/test data/unknown

section "Extension: 2-D plot of the embeddings"
net ./objrec embplot $NET output/embplot.png data/train data/test

echo; echo "Done. All outputs are in output/."
