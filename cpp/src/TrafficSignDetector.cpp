#include "TrafficSignDetector.hpp"
#include <algorithm>

namespace tsr {

TrafficSignDetector::TrafficSignDetector() : TrafficSignDetector(Params()) {}

TrafficSignDetector::TrafficSignDetector(Params params) : params_(params) {}

std::string TrafficSignDetector::classifyShape(int nVertices) {
    if (nVertices == 3) return "triangle";
    if (nVertices == 4) return "diamond";
    if (nVertices >= 6 && nVertices <= 9) return "octagon";
    return std::to_string(nVertices) + "-gon";
}

double TrafficSignDetector::iou(const cv::Rect& a, const cv::Rect& b) {
    cv::Rect inter = a & b;
    double interArea = inter.area();
    if (interArea <= 0.0) return 0.0;
    double unionArea = a.area() + b.area() - interArea;
    return interArea / unionArea;
}

std::vector<Candidate> TrafficSignDetector::detectCircles(const cv::Mat& grayBlurred) const {
    std::vector<cv::Vec3f> circles;
    cv::HoughCircles(grayBlurred, circles, cv::HOUGH_GRADIENT,
                      params_.houghDp, params_.houghMinDist,
                      params_.houghParam1, params_.houghParam2,
                      params_.houghMinRadius, params_.houghMaxRadius);

    std::vector<Candidate> out;
    out.reserve(circles.size());
    for (const auto& c : circles) {
        int cx = cvRound(c[0]), cy = cvRound(c[1]), r = cvRound(c[2]);
        cv::Rect bbox(cx - r, cy - r, 2 * r, 2 * r);
        out.push_back(Candidate{bbox, "hough_circle", "circle"});
    }
    return out;
}

std::vector<Candidate> TrafficSignDetector::detectPolygons(const cv::Mat& edges) const {
    cv::Mat dilated;
    cv::dilate(edges, dilated, cv::Mat::ones(3, 3, CV_8U));

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(dilated, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    std::vector<Candidate> out;
    for (auto cnt : contours) {
        double area = cv::contourArea(cnt);
        if (area < params_.minContourArea || area > params_.maxContourArea) continue;

        if (!cv::isContourConvex(cnt)) {
            std::vector<cv::Point> hull;
            cv::convexHull(cnt, hull);
            if (cv::contourArea(hull) < params_.minContourArea) continue;
            cnt = hull;
        }

        double peri = cv::arcLength(cnt, true);
        std::vector<cv::Point> approx;
        cv::approxPolyDP(cnt, approx, 0.02 * peri, true);

        cv::Rect bbox = cv::boundingRect(approx);
        double aspect = bbox.height > 0 ? static_cast<double>(bbox.width) / bbox.height : 0.0;
        if (aspect < params_.minAspect || aspect > params_.maxAspect) continue;

        out.push_back(Candidate{bbox, "contour_polygon", classifyShape(static_cast<int>(approx.size()))});
    }
    return out;
}

std::vector<Candidate> TrafficSignDetector::deduplicate(const std::vector<Candidate>& candidates) const {
    std::vector<Candidate> kept;
    for (const auto& cand : candidates) {
        bool overlaps = false;
        for (const auto& k : kept) {
            if (iou(cand.bbox, k.bbox) >= params_.dedupIouThresh) {
                overlaps = true;
                break;
            }
        }
        if (!overlaps) kept.push_back(cand);
    }
    return kept;
}

std::vector<Candidate> TrafficSignDetector::detect(const cv::Mat& sceneBgr, cv::Mat* edgesOut) const {
    cv::Mat gray, blurred, edges;
    cv::cvtColor(sceneBgr, gray, cv::COLOR_BGR2GRAY);
    int k = params_.blurKernel | 1; // ensure odd
    cv::GaussianBlur(gray, blurred, cv::Size(k, k), 0);
    cv::Canny(blurred, edges, params_.cannyLow, params_.cannyHigh);

    if (edgesOut) *edgesOut = edges;

    std::vector<Candidate> all;
    auto circles = detectCircles(blurred);
    auto polygons = detectPolygons(edges);
    all.reserve(circles.size() + polygons.size());
    all.insert(all.end(), circles.begin(), circles.end());
    all.insert(all.end(), polygons.begin(), polygons.end());

    return deduplicate(all);
}

cv::Mat TrafficSignDetector::extractRoi(const cv::Mat& sceneBgr, const cv::Rect& bbox, int outSize) const {
    int padX = static_cast<int>(bbox.width * params_.roiPadRatio);
    int padY = static_cast<int>(bbox.height * params_.roiPadRatio);

    int x0 = std::max(0, bbox.x - padX);
    int y0 = std::max(0, bbox.y - padY);
    int x1 = std::min(sceneBgr.cols, bbox.x + bbox.width + padX);
    int y1 = std::min(sceneBgr.rows, bbox.y + bbox.height + padY);

    if (x1 <= x0 || y1 <= y0) return cv::Mat();

    cv::Rect clipped(x0, y0, x1 - x0, y1 - y0);
    cv::Mat crop = sceneBgr(clipped);

    cv::Mat resized;
    cv::resize(crop, resized, cv::Size(outSize, outSize), 0, 0, cv::INTER_AREA);
    return resized;
}

} // namespace tsr
