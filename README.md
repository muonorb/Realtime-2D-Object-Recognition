# Real-Time 2-D Object Recognition in C++

A real-time object recognition system built with C++ and OpenCV. Objects are placed on a white
surface under a camera, and every frame goes through a full classical vision pipeline: thresholding,
morphological cleanup, connected-component segmentation, moment-based shape features and a
nearest-neighbour classifier. It recognises six objects (banana, battery cell, fork, leaf, screw and
spoon) at about **2 ms per frame**. It can also flag objects it has never seen as "unknown", and it is
benchmarked against a ResNet18 embedding and against OpenCV's built-in functions.

**Demo video:** [labeled recognition demo](https://drive.google.com/file/d/1okRT0xIy4WFipA98ZbiJ0bCHlu9WiI4-/view?usp=sharing)

## Results

**Pipeline stages** (input → threshold → cleanup → segmented region → features: oriented bounding
box, axis of least central moment, fill ratio, aspect ratio, Hu moments)

![Pipeline stages](assets/pipeline.jpg)

**Test images, classified**

![Classified test images](assets/classified.jpg)

**Frames from the labeled video**

![Demo video frames](assets/demo_frames.jpg)

| | Hand-designed features | ResNet18 embedding (one-shot) | OpenCV built-in pipeline |
|---|:---:|:---:|:---:|
| Feature dimensions | 4 | 512 | 4 |
| Test images correct | 18/18 | 18/18 | 17/18 |
| Video frames correct (2,268 frames) | 86.0% | 86.1% | 86.9% |
| Video frames, fork excluded | 99.7% | 99.8% | n/a |
| Unknown-object detection | 27/28 | n/a | 21/28 |
| Time per frame | 2.1 ms | ≈15 ms | 2.0 ms |

Almost all video errors come from the fork, whose thin tines break apart under the camera angle used
in the video. The full analysis is in [Project3_report.pdf](Project3_report.pdf).

**2-D PCA of the ResNet18 embeddings**

<img src="assets/embplot.jpg" width="550" alt="Embedding PCA plot">

## How it works

| Stage | Implementation |
|---|---|
| Thresholding | Written from scratch: a "darkness" value per pixel, ISODATA (k-means, k = 2) to find the dark and light means, and a cutoff 40% of the way between them |
| Cleanup | Morphological opening (3x3) to remove specks, then closing (5x5) to fill holes |
| Segmentation | Connected components, with small and border-touching regions filtered out |
| Features | Written from scratch: centroid, central moments, axis of least central moment, oriented bounding box, fill ratio, height/width ratio and Hu moments. Translation, rotation and scale invariant |
| Classification | Nearest neighbour with scaled Euclidean distance (each feature divided by its standard deviation) |
| Unknown objects | An object is labeled "unknown" if it is more than 2x the largest same-object training distance from every database entry; the threshold is set from training data only |
| Deep features | ResNet18 (ONNX) embeddings of the aligned object region, compared with cosine distance |

Objects can also be added to the database live: press `n` while the camera is running and type a
label.

## Requirements

- C++17 compiler (tested with Apple clang on macOS)
- [OpenCV](https://opencv.org/) 4 or 5 (Homebrew: `brew install opencv`), found with `pkg-config`
- A webcam for live mode (optional)

## Build and run

```bash
make              # builds objrec and experiments
./reproduce.sh    # runs every experiment and evaluation in order (about 3 minutes)
```

Run everything from the repository root. All outputs (databases, confusion matrices, annotated
images, labeled videos) are written to `output/`, which is created on the first run.

### Main commands

```bash
# Show each pipeline stage for one image
./objrec show data/dev_images/img1p3.png

# Train the object database, then classify and evaluate
./objrec train data/train output/objects.csv
./objrec classify output/objects.csv data/test
./objrec evaluate output/objects.csv data/test

# Evaluate on every frame of the test video and write a labeled copy
./objrec evalvideo output/objects.csv data/Test_Video.mp4 data/video_segments.csv
./objrec record    output/objects.csv data/Test_Video.mp4 output/demo.mp4

# Live recognition from the webcam (n = add object, q = quit)
./objrec live output/objects.csv 0

# ResNet18 embeddings
./objrec embtrain model/resnet18-v2-7.onnx data/train output/embeddings.csv --oneshot
./objrec embeval  model/resnet18-v2-7.onnx output/embeddings.csv data/test
./objrec embplot  model/resnet18-v2-7.onnx output/embplot.png data/train data/test
```

Options:

- `--unknown`: label unfamiliar objects as "unknown"
- `--opencv`: use OpenCV's built-in functions (Otsu threshold, `morphologyEx`, `moments`/`HuMoments`,
  `minAreaRect`, `ml::KNearest`) instead of the custom pipeline
- `--oneshot`: use only one training image per object
- `--nowindow`: run `show` without opening windows

Every mode is documented at the top of [src/objrec.cpp](src/objrec.cpp). The `experiments` program
contains the design analyses (ISODATA cutoffs, structuring-element sizes, median filtering, custom vs
OpenCV moments, invariance checks, decision margins, Otsu comparison); see
[reproduce.sh](reproduce.sh) for how each one is run.

## Dataset

| Folder / file | Contents |
|---|---|
| `data/train/` | 10 labeled training photos (1-2 per object) |
| `data/test/` | 18 labeled test photos (3 per object, different positions and orientations) |
| `data/unknown/` | 10 photos of objects that are not in the database |
| `data/dev_images/` | development images used to tune the pipeline |
| `data/Test_Video.mp4` | 88-second phone video (720 × 1280, 30 fps, 2,640 frames) of all six objects |
| `data/video_segments.csv` | true label for each time range of the video |
| `model/resnet18-v2-7.onnx` | pre-trained ResNet18 from the [ONNX Model Zoo](https://github.com/onnx/models) |

Images are named `<object>_<n>.jpeg`; the label is the part before the last `_`.

The video is re-encoded with H.264 to fit GitHub's file-size limit (39 MB instead of 128 MB, same
resolution and frame rate). Video accuracy on the re-encoded file is 86.1% against 86.0% on the
original.

## Project structure

```
.
├── src/
│   ├── threshold.*    # darkness value, ISODATA, binarization
│   ├── cleanup.*      # morphological cleanup
│   ├── segment.*      # connected components and region filtering
│   ├── features.*     # moments, axis, oriented box, feature vector
│   ├── pipeline.*     # runs all stages on one frame
│   ├── objectdb.*     # CSV object database
│   ├── classify.*     # nearest neighbour and unknown threshold
│   ├── embedding.*    # ResNet18 embeddings and cosine distance
│   ├── embedutil.*    # region-of-interest and embedding helpers
│   ├── objrec.cpp     # main program, one function per mode
│   └── experiments.cpp
├── data/              # images, video and labels
├── model/             # ResNet18 ONNX model
├── report/            # LaTeX source and figures of the report
├── assets/            # images used in this README
├── reproduce.sh       # runs everything end to end
├── Makefile
└── Project3_report.pdf
```

## Author

Akashdeep Gangatkar Madhusudhan

## Acknowledgements

Built as part of CS 5330 Computer Vision at Northeastern University, working with
**Prof. Bruce A. Maxwell**, who provided the following (his name is kept in the file headers):

- `src/embedutil.cpp` / `src/embedutil.h`: region-of-interest extraction and ResNet18 embedding
  helpers, from his course utilities
- The development images in `data/dev_images/` and the ResNet18 model file
