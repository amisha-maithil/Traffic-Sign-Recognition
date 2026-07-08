"""
generate_dataset.py

Generates a synthetic-but-realistic traffic sign image dataset using OpenCV
drawing primitives. Six sign classes are rendered as scalable vector shapes
(circle / octagon / triangle / diamond with class-specific colors and glyphs),
then augmented with random rotation, scale, perspective jitter, brightness/
contrast variation, and Gaussian noise to produce a dataset large enough to
train and evaluate a small CNN.

Using synthetic data keeps the pipeline fully self-contained and reproducible
without requiring a large external dataset download (e.g. GTSRB). The same
train.py / preprocessing.py / C++ inference code works unmodified against a
real dataset -- just point generate_dataset.py's output structure at real,
cropped sign images with the same folder layout.

Output layout:
    dataset/
        train/<class_name>/*.png
        val/<class_name>/*.png
        test/<class_name>/*.png
"""
import os
import cv2
import numpy as np
import random
import math

RNG = np.random.default_rng(42)
random.seed(42)

CLASSES = [
    "speed_limit_30",
    "speed_limit_60",
    "stop",
    "yield",
    "no_entry",
    "priority_road",
]

IMG_SIZE = 64          # canvas size for a freshly-rendered sign (before augmentation crop)
OUT_SIZE = 32           # final saved/trained image size (matches CNN input)

SPLIT_COUNTS = {
    "train": 400,
    "val": 80,
    "test": 80,
}


def _blank_canvas(bg_color=None):
    """Random-ish background so the CNN doesn't overfit to a flat canvas."""
    canvas = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    if bg_color is None:
        bg_color = tuple(int(v) for v in RNG.integers(60, 220, size=3))
    canvas[:] = bg_color
    # light gradient / texture so edges aren't trivially perfect
    noise = RNG.normal(0, 6, canvas.shape).astype(np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return canvas


def draw_speed_limit(canvas, number):
    c = (IMG_SIZE // 2, IMG_SIZE // 2)
    r = IMG_SIZE // 2 - 4
    cv2.circle(canvas, c, r, (255, 255, 255), -1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, c, r, (40, 40, 220), 6, lineType=cv2.LINE_AA)  # red ring (BGR)
    text = str(number)
    font_scale = 0.9 if len(text) < 3 else 0.75
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
    org = (c[0] - tw // 2, c[1] + th // 2)
    cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (20, 20, 20), 2, cv2.LINE_AA)
    return canvas


def draw_stop(canvas):
    c = (IMG_SIZE // 2, IMG_SIZE // 2)
    r = IMG_SIZE // 2 - 4
    pts = []
    for i in range(8):
        angle = math.pi / 8 + i * math.pi / 4
        pts.append((int(c[0] + r * math.cos(angle)), int(c[1] + r * math.sin(angle))))
    pts = np.array(pts, dtype=np.int32)
    cv2.fillConvexPoly(canvas, pts, (40, 40, 200), lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [pts], True, (255, 255, 255), 2, cv2.LINE_AA)
    (tw, th), _ = cv2.getTextSize("STOP", cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    org = (c[0] - tw // 2, c[1] + th // 2)
    cv2.putText(canvas, "STOP", org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def draw_yield(canvas):
    c = (IMG_SIZE // 2, IMG_SIZE // 2)
    r = IMG_SIZE // 2 - 4
    # downward-pointing triangle (real yield signs point down)
    pts = np.array([
        (c[0], c[1] + r),
        (c[0] - r, c[1] - r),
        (c[0] + r, c[1] - r),
    ], dtype=np.int32)
    cv2.fillConvexPoly(canvas, pts, (255, 255, 255), lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [pts], True, (40, 40, 210), 6, cv2.LINE_AA)
    return canvas


def draw_no_entry(canvas):
    c = (IMG_SIZE // 2, IMG_SIZE // 2)
    r = IMG_SIZE // 2 - 4
    cv2.circle(canvas, c, r, (40, 40, 210), -1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, c, r, (255, 255, 255), 3, cv2.LINE_AA)
    bar_h = int(r * 0.5)
    cv2.rectangle(canvas, (c[0] - r + 6, c[1] - bar_h // 2),
                  (c[0] + r - 6, c[1] + bar_h // 2), (255, 255, 255), -1, cv2.LINE_AA)
    return canvas


def draw_priority_road(canvas):
    c = (IMG_SIZE // 2, IMG_SIZE // 2)
    r = IMG_SIZE // 2 - 4
    outer = np.array([(c[0], c[1] - r), (c[0] + r, c[1]), (c[0], c[1] + r), (c[0] - r, c[1])], dtype=np.int32)
    cv2.fillConvexPoly(canvas, outer, (255, 255, 255), lineType=cv2.LINE_AA)
    r2 = int(r * 0.62)
    inner = np.array([(c[0], c[1] - r2), (c[0] + r2, c[1]), (c[0], c[1] + r2), (c[0] - r2, c[1])], dtype=np.int32)
    cv2.fillConvexPoly(canvas, inner, (30, 210, 245), lineType=cv2.LINE_AA)  # yellow (BGR)
    return canvas


def render_class(class_name):
    canvas = _blank_canvas()
    if class_name == "speed_limit_30":
        return draw_speed_limit(canvas, 30)
    if class_name == "speed_limit_60":
        return draw_speed_limit(canvas, 60)
    if class_name == "stop":
        return draw_stop(canvas)
    if class_name == "yield":
        return draw_yield(canvas)
    if class_name == "no_entry":
        return draw_no_entry(canvas)
    if class_name == "priority_road":
        return draw_priority_road(canvas)
    raise ValueError(class_name)


def augment(img):
    h, w = img.shape[:2]

    # random rotation + scale
    angle = RNG.uniform(-18, 18)
    scale = RNG.uniform(0.82, 1.08)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # mild random perspective jitter
    src = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    jitter = w * 0.06
    dst = src + RNG.uniform(-jitter, jitter, src.shape).astype(np.float32)
    P = cv2.getPerspectiveTransform(src, dst)
    img = cv2.warpPerspective(img, P, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # brightness / contrast jitter
    alpha = RNG.uniform(0.75, 1.25)  # contrast
    beta = RNG.uniform(-25, 25)      # brightness
    img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # gaussian noise
    noise = RNG.normal(0, 8, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # occasional mild blur (simulates motion / focus blur)
    if RNG.random() < 0.3:
        k = RNG.choice([3, 5])
        img = cv2.GaussianBlur(img, (int(k), int(k)), 0)

    return img


def build_dataset(output_dir):
    for split, count in SPLIT_COUNTS.items():
        for cls in CLASSES:
            out_dir = os.path.join(output_dir, split, cls)
            os.makedirs(out_dir, exist_ok=True)
            for i in range(count):
                base = render_class(cls)
                sample = augment(base)
                sample = cv2.resize(sample, (OUT_SIZE, OUT_SIZE), interpolation=cv2.INTER_AREA)
                cv2.imwrite(os.path.join(out_dir, f"{cls}_{i:04d}.png"), sample)
        print(f"[generate_dataset] wrote split '{split}': "
              f"{count} images x {len(CLASSES)} classes = {count * len(CLASSES)} images")


def make_demo_scene(output_path, n_signs=5):
    """
    Builds one larger 'street scene' style image containing several signs
    placed at random positions/scales on a road-like background. Used by
    preprocessing_demo.py and the C++ inference tool to demonstrate
    detection (not just classification of a pre-cropped icon).
    """
    scene_w, scene_h = 640, 480
    scene = np.zeros((scene_h, scene_w, 3), dtype=np.uint8)
    scene[:] = (90, 110, 120)  # dull asphalt-ish gray-blue background
    # simple road/sky separation for visual realism
    cv2.rectangle(scene, (0, 0), (scene_w, scene_h // 3), (150, 130, 110), -1)
    noise = RNG.normal(0, 10, scene.shape).astype(np.int16)
    scene = np.clip(scene.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    placements = []
    chosen = RNG.choice(len(CLASSES), size=n_signs, replace=True)
    for idx, cls_idx in enumerate(chosen):
        cls = CLASSES[cls_idx]
        size = int(RNG.integers(50, 100))
        sign = render_class(cls)
        sign = augment(sign)
        sign = cv2.resize(sign, (size, size), interpolation=cv2.INTER_AREA)

        max_x = scene_w - size - 10
        max_y = scene_h - size - 10
        x = int(RNG.integers(10, max(11, max_x)))
        y = int(RNG.integers(scene_h // 3, max(scene_h // 3 + 1, max_y)))

        scene[y:y + size, x:x + size] = sign

        placements.append({"class": cls, "x": x, "y": y, "w": size, "h": size})

    cv2.imwrite(output_path, scene)
    return placements


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(here, "dataset")
    build_dataset(dataset_dir)

    demo_dir = os.path.join(here, "demo_scenes")
    os.makedirs(demo_dir, exist_ok=True)
    all_placements = {}
    for i in range(3):
        path = os.path.join(demo_dir, f"scene_{i}.png")
        placements = make_demo_scene(path, n_signs=int(RNG.integers(3, 6)))
        all_placements[f"scene_{i}.png"] = placements
        print(f"[generate_dataset] wrote demo scene {path} with {len(placements)} signs")

    import json
    with open(os.path.join(demo_dir, "ground_truth.json"), "w") as f:
        json.dump(all_placements, f, indent=2)
