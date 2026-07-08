#pragma once
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace tsr {

// A proposed sign candidate region within a full scene image.
struct Candidate {
    cv::Rect bbox;
    std::string source;      // "hough_circle" or "contour_polygon"
    std::string shapeHint;   // coarse shape guess, informational only
};

// Re-implements the same edge-detection / Hough-circle / polygon-contour
// candidate-proposal pipeline as python/preprocessing.py, so the C++
// inference path doesn't need to run the CNN over the whole frame --
// only over the small number of regions likely to contain a sign.
class TrafficSignDetector {
public:
    struct Params {
        // Canny edge detection
        int blurKernel      = 5;
        double cannyLow     = 60.0;
        double cannyHigh    = 160.0;

        // Hough circle transform
        double houghDp        = 1.2;
        double houghMinDist   = 40.0;
        double houghParam1    = 100.0;
        double houghParam2    = 35.0;
        int houghMinRadius    = 15;
        int houghMaxRadius    = 120;

        // Contour / polygon filtering
        double minContourArea = 900.0;
        double maxContourArea = 40000.0;
        double minAspect      = 0.6;
        double maxAspect      = 1.7;

        // ROI extraction padding, as a fraction of bbox size
        double roiPadRatio = 0.15;

        // Non-max-suppression style de-duplication threshold (IoU)
        double dedupIouThresh = 0.25;
    };

    TrafficSignDetector();
    explicit TrafficSignDetector(Params params);

    // Runs the full candidate-proposal pipeline on a BGR scene image.
    // Also returns the intermediate Canny edge map (useful for visualization/debugging).
    std::vector<Candidate> detect(const cv::Mat& sceneBgr, cv::Mat* edgesOut = nullptr) const;

    // Crops a candidate bbox with padding (clipped to image bounds) and
    // resizes to the CNN's expected square input size.
    cv::Mat extractRoi(const cv::Mat& sceneBgr, const cv::Rect& bbox, int outSize) const;

private:
    Params params_;

    std::vector<Candidate> detectCircles(const cv::Mat& grayBlurred) const;
    std::vector<Candidate> detectPolygons(const cv::Mat& edges) const;
    std::vector<Candidate> deduplicate(const std::vector<Candidate>& candidates) const;
    static double iou(const cv::Rect& a, const cv::Rect& b);
    static std::string classifyShape(int nVertices);
};

} // namespace tsr
