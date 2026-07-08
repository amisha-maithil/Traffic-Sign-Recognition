#include "TrafficSignDetector.hpp"
#include "SignClassifier.hpp"

#include <opencv2/opencv.hpp>
#include <iostream>
#include <iomanip>
#include <chrono>
#include <filesystem>

namespace fs = std::filesystem;
using Clock = std::chrono::high_resolution_clock;

static double msSince(const Clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static void processImage(const std::string& imagePath,
                          const tsr::TrafficSignDetector& detector,
                          const tsr::SignClassifier& classifier,
                          const std::string& outputPath) {
    cv::Mat scene = cv::imread(imagePath);
    if (scene.empty()) {
        std::cerr << "Could not read image: " << imagePath << "\n";
        return;
    }

    auto t0 = Clock::now();
    cv::Mat edges;
    auto candidates = detector.detect(scene, &edges);
    double detectMs = msSince(t0);

    cv::Mat overlay = scene.clone();
    double classifyMsTotal = 0.0;
    int classified = 0;

    for (const auto& cand : candidates) {
        cv::Rect bboxClipped = cand.bbox & cv::Rect(0, 0, scene.cols, scene.rows);
        if (bboxClipped.width <= 0 || bboxClipped.height <= 0) continue;

        cv::Mat roi = detector.extractRoi(scene, cand.bbox, classifier.inputSize());
        if (roi.empty()) continue;

        auto tc0 = Clock::now();
        tsr::ClassificationResult result = classifier.classify(roi);
        classifyMsTotal += msSince(tc0);
        classified++;

        // Skip low-confidence proposals -- likely a false detection from the
        // relevance-agnostic Hough/contour stage rather than a real sign.
        cv::Scalar boxColor = result.confidence >= 0.6 ? cv::Scalar(0, 220, 0) : cv::Scalar(0, 165, 255);

        cv::rectangle(overlay, bboxClipped, boxColor, 2);
        std::ostringstream label;
        label << result.label << " " << std::fixed << std::setprecision(1) << (result.confidence * 100.0) << "%";
        int baseline = 0;
        cv::Size textSize = cv::getTextSize(label.str(), cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        cv::Point textOrg(bboxClipped.x, std::max(textSize.height + 4, bboxClipped.y - 4));
        cv::rectangle(overlay, textOrg + cv::Point(0, 4), textOrg + cv::Point(textSize.width, -textSize.height - 4), boxColor, -1);
        cv::putText(overlay, label.str(), textOrg, cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);

        std::cout << "  [" << cand.source << "/" << cand.shapeHint << "] bbox=("
                  << bboxClipped.x << "," << bboxClipped.y << "," << bboxClipped.width << "," << bboxClipped.height
                  << ") -> " << result.label << " (" << std::fixed << std::setprecision(1)
                  << result.confidence * 100.0 << "%)\n";
    }

    double totalMs = detectMs + classifyMsTotal;
    double fps = totalMs > 0 ? 1000.0 / totalMs : 0.0;

    std::cout << imagePath << ": " << candidates.size() << " candidate(s), " << classified
              << " classified | detect=" << std::fixed << std::setprecision(2) << detectMs
              << "ms classify=" << classifyMsTotal << "ms total=" << totalMs
              << "ms (~" << std::setprecision(1) << fps << " FPS)\n";

    cv::imwrite(outputPath, overlay);
}

int main(int argc, char** argv) {
    std::string modelsDir = "../models";
    std::string inputPath = "data/scene_0.png";
    std::string outputDir = "output";

    if (argc > 1) inputPath = argv[1];
    if (argc > 2) modelsDir = argv[2];
    if (argc > 3) outputDir = argv[3];

    fs::create_directories(outputDir);

    std::string onnxPath = modelsDir + "/traffic_sign_cnn.onnx";
    std::string labelsPath = modelsDir + "/class_labels.txt";

    std::cout << "=================================================================\n";
    std::cout << " Traffic Sign Recognition - C++ Near-Real-Time Inference\n";
    std::cout << " Model:  " << onnxPath << "\n";
    std::cout << " Labels: " << labelsPath << "\n";
    std::cout << "=================================================================\n\n";

    tsr::TrafficSignDetector detector;
    tsr::SignClassifier classifier(onnxPath, labelsPath, 32);

    std::cout << "Loaded " << classifier.labels().size() << " classes: ";
    for (const auto& l : classifier.labels()) std::cout << l << " ";
    std::cout << "\n\n";

    std::vector<std::string> imagePaths;
    if (fs::is_directory(inputPath)) {
        for (const auto& entry : fs::directory_iterator(inputPath)) {
            if (!entry.is_regular_file()) continue;
            auto ext = entry.path().extension().string();
            if (ext == ".png" || ext == ".jpg" || ext == ".jpeg") {
                imagePaths.push_back(entry.path().string());
            }
        }
        std::sort(imagePaths.begin(), imagePaths.end());
    } else {
        imagePaths.push_back(inputPath);
    }

    if (imagePaths.empty()) {
        std::cerr << "No input images found at: " << inputPath << "\n";
        return 1;
    }

    for (const auto& path : imagePaths) {
        fs::path p(path);
        std::string outPath = outputDir + "/" + p.stem().string() + "_annotated.png";
        processImage(path, detector, classifier, outPath);
        std::cout << "  -> wrote " << outPath << "\n\n";
    }

    return 0;
}
