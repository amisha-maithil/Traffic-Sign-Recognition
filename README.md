# Traffic Sign Recognition using CNN

C++ · Python · OpenCV · Linux

A full pipeline for traffic sign recognition: a CNN classifier trained in
Python/TensorFlow, OpenCV-based preprocessing and feature extraction for
candidate sign detection (edge detection, ROI extraction, Hough transform),
model evaluation (accuracy/precision/recall/confusion matrix), and a
near-real-time C++ inference engine that loads the trained model via
OpenCV's DNN module.

## Pipeline overview

```
                     PYTHON (training side)                              C++ (inference side)
 ┌───────────────────────────────────────────────────┐      ┌──────────────────────────────────────┐
 │ generate_dataset.py                                │      │ TrafficSignDetector                   │
 │   synthetic sign renderer + augmentation           │      │   Canny edges -> Hough circles +      │
 │        │                                            │      │   contour/polygon candidates          │
 │        v                                            │      │        │                               │
 │ preprocessing.py  <───── shared candidate-proposal ─┼──────┼──> mirrors the same logic in C++       │
 │   Canny edges, Hough circles, contour polygons,     │      │        v                               │
 │   ROI extraction (prototype / reference impl.)      │      │ SignClassifier                        │
 │        │                                            │      │   OpenCV DNN ONNX inference            │
 │        v                                            │      │   (32x32 RGB, NHWC blob, softmax)      │
 │ train.py                                            │      │        v                               │
 │   CNN (Conv/BN/Pool x3 -> GAP -> Dense -> Softmax)  │      │ main.cpp                              │
 │   accuracy / precision / recall / confusion matrix  │      │   detect -> classify -> annotate ->    │
 │        │                                            │      │   timing / FPS report                  │
 │        v                                            │      │                                        │
 │ traffic_sign_cnn.keras --(tf2onnx)--> .onnx  ───────┼──────┼──> models/traffic_sign_cnn.onnx        │
 └───────────────────────────────────────────────────┘      └──────────────────────────────────────┘
```

## Why a synthetic dataset

The pipeline uses procedurally-generated sign images (rendered with OpenCV
drawing primitives, then augmented with rotation/scale/perspective/
brightness/noise jitter) instead of a large external dataset like GTSRB.
This keeps the whole thing self-contained, reproducible, and fast to train
from scratch, while exercising exactly the same code path a real dataset
would: `python/generate_dataset.py`'s output folder structure
(`dataset/{train,val,test}/<class_name>/*.png`) is exactly what
`train.py` expects, so swapping in real cropped sign images (e.g. from
GTSRB) is a drop-in replacement — no other code changes needed.

Six classes are modeled: `speed_limit_30`, `speed_limit_60`, `stop`,
`yield`, `no_entry`, `priority_road`.

## Results

Trained for 13 epochs (early-stopped on validation accuracy) on 2,400
training / 480 validation / 480 test synthetic images:

| Metric | Value |
|---|---|
| Test accuracy | 100.0% |
| Test precision (macro) | 100.0% |
| Test recall (macro) | 100.0% |
| Test F1 (macro) | 100.0% |

(Perfect scores are expected for cleanly-separable synthetic classes —
`models/metrics.json` and `models/confusion_matrix.png` have the full
per-class breakdown. On real-world data such as GTSRB, expect high-90s
rather than 100%, since real signs have far more visual overlap, occlusion,
and weather/lighting variation than synthetic renders.)

On the C++ side, running detection + classification end-to-end on 3
synthetic street-scene images (640x480, 3-6 signs each) with candidate
detection + CNN inference on CPU:

| Scene | Signs (ground truth) | Correctly detected & classified | Latency | FPS |
|---|---|---|---|---|
| scene_0 | 4 | 3 | ~13ms | ~73 |
| scene_1 | 3 | 3 | ~12ms | ~83 |
| scene_2 | 5 | 5 | ~15ms | ~66 |

11/12 signs correctly detected and classified. The one miss (a small,
distant sign in scene_0) is a genuine limitation of the classic
edge/Hough/contour candidate-proposal stage — small or low-contrast
signs are the first thing a shape-heuristic proposer misses, which is
exactly why real ADAS-grade systems pair this kind of fast heuristic
front-end with a learned region-proposal network for anything safety-
critical. It's left as-is here rather than tuned away, since that's an
honest and realistic characteristic of the approach.

## Project layout

```
traffic_sign_recognition/
├── python/
│   ├── generate_dataset.py     # synthetic dataset + demo-scene generator
│   ├── preprocessing.py        # edge detection / Hough / contour candidate proposal (reference impl.)
│   ├── train.py                 # CNN training, evaluation, ONNX export prep
│   ├── requirements.txt
│   ├── dataset/                 # generated train/val/test images (created by generate_dataset.py)
│   └── demo_scenes/             # generated multi-sign scene images + ground_truth.json
├── models/
│   ├── traffic_sign_cnn.keras
│   ├── traffic_sign_cnn.onnx    # used by the C++ inference engine
│   ├── class_labels.txt
│   ├── metrics.json
│   └── confusion_matrix.png
├── cpp/
│   ├── include/
│   │   ├── TrafficSignDetector.hpp   # Canny + Hough + contour candidate proposal
│   │   └── SignClassifier.hpp        # OpenCV DNN ONNX wrapper
│   ├── src/
│   │   ├── TrafficSignDetector.cpp
│   │   ├── SignClassifier.cpp
│   │   └── main.cpp                   # CLI: detect -> classify -> annotate -> timing report
│   ├── data/                          # copies of demo scenes for quick testing
│   ├── Makefile
│   └── output/                        # annotated result images land here
└── README.md
```

## Running it

### 1. Python: generate data, train, evaluate, export

```bash
cd python
pip install -r requirements.txt

python3 generate_dataset.py        # writes dataset/ and demo_scenes/
python3 preprocessing.py           # standalone demo of the edge/Hough/contour candidate stage
python3 train.py --epochs 15       # trains, evaluates, saves models/traffic_sign_cnn.keras

# export to ONNX for the C++ inference engine (opset 12 -- see note below)
python3 -m tf2onnx.convert --keras ../models/traffic_sign_cnn.keras \
    --output ../models/traffic_sign_cnn.onnx --opset 12
```

`train.py` writes `models/traffic_sign_cnn.keras`, `models/class_labels.txt`,
`models/metrics.json`, and `models/confusion_matrix.png`.

**A note on ONNX opset / architecture choices:** the CNN uses
`GlobalAveragePooling2D` instead of `Flatten`, and export uses `--opset 12`.
Both choices exist to keep the exported ONNX graph compatible with older
builds of OpenCV's DNN ONNX importer (this repo was built/tested against
system OpenCV 4.6) — `Flatten` triggers a dynamic-shape `Gather` subgraph,
and opset 13+ changed `Squeeze` to take axes as a tensor input rather than
an attribute, neither of which older `cv::dnn` importers parse. If you're
targeting a newer OpenCV (4.7+), either choice is unnecessary but harmless.

### 2. C++: build and run the near-real-time inference engine

```bash
cd cpp
make
./build/traffic_sign_recognition data/scene_0.png ../models output
# or run on a whole directory of images:
./build/traffic_sign_recognition data ../models output
```

Requires a system OpenCV install with the `dnn` module (`libopencv-dev` on
Ubuntu). No other dependencies. For each input image it prints per-candidate
detections with class + confidence, overall detect/classify timings and
FPS, and writes an annotated image to `output/<name>_annotated.png`.

## How detection works (candidate proposal before classification)

Running a CNN over every pixel location of a full camera frame is wasteful.
Both `python/preprocessing.py` (reference/prototype) and
`cpp/src/TrafficSignDetector.cpp` (production path) instead propose a
small number of likely regions first:

1. **Edge detection**: grayscale → Gaussian blur → Canny.
2. **Hough Circle Transform** directly proposes circular sign candidates
   (speed limit, no-entry signs) — and, incidentally, often catches
   near-circular shapes like octagonal stop signs too.
3. **Contour + polygon approximation** (`findContours` + `approxPolyDP`)
   proposes candidates for non-circular signs, filtered by area and
   aspect ratio to reject noise, with a coarse shape hint (triangle /
   diamond / octagon) from the vertex count — informational only, since
   the CNN makes the actual classification call.
4. **Deduplication**: a simple greedy IoU-based NMS merges overlapping
   proposals from the two sources (e.g. a stop sign's outer edge being
   caught by both Hough and contour detection).
5. Each surviving candidate is **cropped with padding and resized** to
   32x32 before being handed to the CNN.

## How CNN inference works in C++

`SignClassifier` loads `models/traffic_sign_cnn.onnx` via
`cv::dnn::readNetFromONNX`. Preprocessing exactly mirrors what the model
was trained on: BGR→RGB, resize to 32x32, scale to [0,1]. The input blob
is built manually as **NHWC** `(1, 32, 32, 3)` rather than via
`cv::dnn::blobFromImage` (which always emits NCHW) — that's the layout
tf2onnx exports from a Keras model, and doesn't match the OpenCV-idiomatic
default. The model's final layer is already `softmax`, so the raw network
output is directly usable as class probabilities.

## Extending it

- Swap `generate_dataset.py`'s output for real cropped sign images (e.g.
  GTSRB) with the same folder layout — no other code changes needed.
- Add classes by extending `CLASSES` in both `generate_dataset.py` and
  `train.py`, and adding a `draw_<class>()` renderer.
- `TrafficSignDetector::Params` (C++) / the top-of-function constants in
  `preprocessing.py` (Python) expose every Canny/Hough/contour threshold
  for tuning against a specific camera's resolution and lens.
- For real video, feed `cv::VideoCapture` frames into the same
  `detect()` → `extractRoi()` → `classify()` loop already in `main.cpp`.
