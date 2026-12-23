# CS 5330 Project 3 - build with:  make
# Needs OpenCV (pkg-config name opencv5 or opencv4).
#
#   objrec       the recognition system (all tasks)
#   experiments  analyses and comparisons of the design choices

CXX      = clang++
OPENCV  := $(shell pkg-config --exists opencv5 && echo opencv5 || echo opencv4)
CXXFLAGS = -std=c++17 -O2 -Isrc $(shell pkg-config --cflags $(OPENCV))
LDLIBS   = $(shell pkg-config --libs $(OPENCV))

# the pipeline, shared by both programs
CORE     = src/threshold.cpp src/cleanup.cpp src/segment.cpp src/features.cpp src/pipeline.cpp \
           src/objectdb.cpp src/classify.cpp src/embedding.cpp src/embedutil.cpp
HEADERS  = $(wildcard src/*.h)

all: objrec experiments

objrec: src/objrec.cpp $(CORE) $(HEADERS)
	$(CXX) $(CXXFLAGS) src/objrec.cpp $(CORE) -o $@ $(LDLIBS)

experiments: src/experiments.cpp $(CORE) $(HEADERS)
	$(CXX) $(CXXFLAGS) src/experiments.cpp $(CORE) -o $@ $(LDLIBS)

clean:
	rm -rf objrec experiments *.dSYM

.PHONY: all clean
