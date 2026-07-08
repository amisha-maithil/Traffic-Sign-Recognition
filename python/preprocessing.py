"""
preprocessing.py

OpenCV-based preprocessing / feature-extraction stage that runs BEFORE CNN
classification. In a real ADAS-style pipeline you don't run a CNN over an
entire dashcam frame at every pixel location -- you first cheaply propose a
small number of candidate regions likely to contain a sign, then classify
just those crops. This module implements that candidate-proposal stage using
classic OpenCV techniques:

  1. Edge detection (Canny) to find strong shape boundaries.
  2. Hough Circle Transform to directly propose circular sign candidates
     (speed limit, no-entry signs are circular).
  3. Contour extraction + polygon approximation to propose candidates for
     non-circular signs (stop = octagon, yield = triangle,
     priority_road = diamond), filtered by area/aspect-ratio/solidity to
     reject noise.
  4. ROI extraction: candidate regions are cropped, padded, and resized to
     the CNN's expected input size.

The same logic is re-implemented in C++ (cpp/src/TrafficSignDetector.cpp)
for the near-real-time inference path, so this module doubles as the
reference/prototype implementation.
"""
import cv2
import numpy as np


def detect_edges(image_bgr, low_threshold=60, high_threshold=160, blur_ksize=5):
    """Grayscale -> Gaussian blur -> Canny edge map."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
    edges = cv2.Canny(blurred, low_threshold, high_threshold)
    return edges, gray, blurred


def detect_circles_hough(gray_blurred, dp=1.2, min_dist=40,
                          param1=100, param2=35, min_radius=15, max_radius=120):
    """
    Hough Circle Transform -- proposes circular sign candidates
    (speed limit / no-entry) directly, without needing contour analysis.
    Returns a list of (x, y, r) circles in image coordinates.
    """
    circles = cv2.HoughCircles(
        gray_blurred, cv2.HOUGH_GRADIENT, dp=dp, minDist=min_dist,
        param1=param1, param2=param2, minRadius=min_radius, maxRadius=max_radius
    )
    if circles is None:
        return []
    circles = np.round(circles[0, :]).astype(int)
    return [(int(x), int(y), int(r)) for (x, y, r) in circles]


def detect_polygons(edges, min_area=900, max_area=40000):
    """
    Contour + polygon approximation -- proposes candidates for non-circular
    signs. Filters by area and convexity to reject noisy edge fragments.
    Returns a list of dicts: {bbox: (x,y,w,h), vertices: int, contour: ndarray}
    """
    # Dilate edges slightly so broken contour segments connect into closed loops.
    dilated = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        if not cv2.isContourConvex(cnt):
            # try convex hull of a polygon approximation instead of discarding outright
            hull = cv2.convexHull(cnt)
            if cv2.contourArea(hull) < min_area:
                continue
            cnt = hull

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        x, y, w, h = cv2.boundingRect(approx)
        aspect = w / float(h) if h > 0 else 0
        if aspect < 0.6 or aspect > 1.7:
            continue  # signs are roughly as wide as tall; reject elongated junk

        candidates.append({
            "bbox": (x, y, w, h),
            "vertices": len(approx),
            "contour": approx,
        })
    return candidates


def classify_shape(n_vertices):
    """Rough shape hint from polygon vertex count (used for logging/overlay only;
    the CNN makes the actual classification decision)."""
    if n_vertices == 3:
        return "triangle (yield?)"
    if n_vertices == 4:
        return "diamond (priority road?)"
    if 6 <= n_vertices <= 9:
        return "octagon (stop?)"
    return f"{n_vertices}-gon"


def extract_roi(image_bgr, bbox, pad_ratio=0.15, out_size=32):
    """Crop a bbox with symmetric padding, clip to image bounds, resize to CNN input size."""
    x, y, w, h = bbox
    pad_x, pad_y = int(w * pad_ratio), int(h * pad_ratio)
    H, W = image_bgr.shape[:2]
    x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
    x1, y1 = min(W, x + w + pad_x), min(H, y + h + pad_y)
    crop = image_bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return None, (x0, y0, x1 - x0, y1 - y0)
    resized = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)
    return resized, (x0, y0, x1 - x0, y1 - y0)


def propose_candidates(image_bgr):
    """
    Full candidate-proposal pipeline used ahead of CNN classification:
      edges -> {Hough circles, polygon contours} -> deduplicated ROI list.
    Returns a list of dicts: {bbox, source, shape_hint}
    """
    edges, gray, blurred = detect_edges(image_bgr)

    circle_candidates = []
    for (cx, cy, r) in detect_circles_hough(blurred):
        x, y, w, h = cx - r, cy - r, 2 * r, 2 * r
        circle_candidates.append({"bbox": (x, y, w, h), "source": "hough_circle", "shape_hint": "circle"})

    polygon_candidates = []
    for cand in detect_polygons(edges):
        polygon_candidates.append({
            "bbox": cand["bbox"], "source": "contour_polygon",
            "shape_hint": classify_shape(cand["vertices"]),
        })

    all_candidates = circle_candidates + polygon_candidates
    return _deduplicate(all_candidates), edges


def _iou(b1, b2):
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    xa, ya = max(x1, x2), max(y1, y2)
    xb, yb = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0, xb - xa) * max(0, yb - ya)
    if inter == 0:
        return 0.0
    union = w1 * h1 + w2 * h2 - inter
    return inter / union


def _deduplicate(candidates, iou_thresh=0.25):
    """Simple greedy NMS-style dedup so overlapping Hough/contour proposals
    for the same physical sign don't get classified twice."""
    kept = []
    for cand in candidates:
        if all(_iou(cand["bbox"], k["bbox"]) < iou_thresh for k in kept):
            kept.append(cand)
    return kept


if __name__ == "__main__":
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    scene_path = os.path.join(here, "demo_scenes", "scene_0.png")
    img = cv2.imread(scene_path)
    if img is None:
        raise SystemExit(f"Could not read {scene_path} -- run generate_dataset.py first")

    candidates, edges = propose_candidates(img)
    print(f"[preprocessing] found {len(candidates)} candidate region(s)")

    overlay = img.copy()
    for c in candidates:
        x, y, w, h = c["bbox"]
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(overlay, f"{c['source']}:{c['shape_hint']}", (x, max(0, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA)

    out_dir = os.path.join(here, "demo_scenes")
    cv2.imwrite(os.path.join(out_dir, "scene_0_edges.png"), edges)
    cv2.imwrite(os.path.join(out_dir, "scene_0_candidates.png"), overlay)
    print(f"[preprocessing] wrote {out_dir}/scene_0_edges.png and scene_0_candidates.png")
