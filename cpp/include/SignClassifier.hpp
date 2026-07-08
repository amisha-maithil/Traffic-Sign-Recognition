#pragma once
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace tsr {

struct ClassificationResult {
    int classId;
    std::string label;
    float confidence;          // top-1 softmax probability
    std::vector<float> allProbs;
};

// Wraps the ONNX-exported Keras CNN (models/traffic_sign_cnn.onnx) for
// near-real-time inference via OpenCV's DNN module. Handles the exact
// preprocessing the model was trained with: BGR->RGB, resize to 32x32,
// scale to [0,1], and an NHWC (not OpenCV's default NCHW) input blob
// layout, since that's what the Keras/TensorFlow export expects.
class SignClassifier {
public:
    SignClassifier(const std::string& onnxPath, const std::string& labelsPath, int inputSize = 32);

    // Classifies a single BGR crop (any size -- will be resized internally).
    ClassificationResult classify(const cv::Mat& roiBgr) const;

    int inputSize() const { return inputSize_; }
    const std::vector<std::string>& labels() const { return labels_; }

private:
    // mutable: cv::dnn::Net::setInput()/forward() are non-const (they carry
    // internal inference-time state), but classify() is logically read-only
    // from the caller's perspective, so we keep the public API const.
    mutable cv::dnn::Net net_;
    std::vector<std::string> labels_;
    int inputSize_;

    // Builds an NHWC float32 blob (1, H, W, 3) in RGB order, normalized to [0,1].
    // Not using cv::dnn::blobFromImage directly since that always produces NCHW.
    cv::Mat buildInputBlob(const cv::Mat& roiBgr) const;
};

} // namespace tsr
