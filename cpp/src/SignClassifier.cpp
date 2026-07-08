#include "SignClassifier.hpp"
#include <fstream>
#include <stdexcept>
#include <algorithm>

namespace tsr {

SignClassifier::SignClassifier(const std::string& onnxPath, const std::string& labelsPath, int inputSize)
    : inputSize_(inputSize) {
    net_ = cv::dnn::readNetFromONNX(onnxPath);
    if (net_.empty()) {
        throw std::runtime_error("Failed to load ONNX model: " + onnxPath);
    }
    net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

    std::ifstream labelFile(labelsPath);
    if (!labelFile.is_open()) {
        throw std::runtime_error("Failed to load class labels: " + labelsPath);
    }
    std::string line;
    while (std::getline(labelFile, line)) {
        if (!line.empty()) labels_.push_back(line);
    }
    if (labels_.empty()) {
        throw std::runtime_error("Class labels file was empty: " + labelsPath);
    }
}

cv::Mat SignClassifier::buildInputBlob(const cv::Mat& roiBgr) const {
    cv::Mat resized;
    cv::resize(roiBgr, resized, cv::Size(inputSize_, inputSize_), 0, 0, cv::INTER_AREA);

    cv::Mat rgb;
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

    cv::Mat floatImg;
    rgb.convertTo(floatImg, CV_32F, 1.0 / 255.0);  // HWC, RGB, [0,1]

    // Build an explicit NHWC blob: shape (1, H, W, 3). cv::dnn::blobFromImage
    // always emits NCHW, which doesn't match how tf2onnx exported this model,
    // so we construct the 4D Mat manually and copy the already-HWC data in directly.
    int sizes[] = {1, inputSize_, inputSize_, 3};
    cv::Mat blob(4, sizes, CV_32F);
    std::memcpy(blob.ptr<float>(), floatImg.ptr<float>(), sizeof(float) * inputSize_ * inputSize_ * 3);
    return blob;
}

ClassificationResult SignClassifier::classify(const cv::Mat& roiBgr) const {
    cv::Mat blob = buildInputBlob(roiBgr);

    net_.setInput(blob);
    cv::Mat output = net_.forward();  // shape (1, numClasses); already softmax-activated

    output = output.reshape(1, 1);    // flatten to a single row
    std::vector<float> probs(output.begin<float>(), output.end<float>());

    int bestIdx = static_cast<int>(std::max_element(probs.begin(), probs.end()) - probs.begin());

    ClassificationResult result;
    result.classId = bestIdx;
    result.label = (bestIdx >= 0 && bestIdx < static_cast<int>(labels_.size())) ? labels_[bestIdx] : "unknown";
    result.confidence = probs[bestIdx];
    result.allProbs = probs;
    return result;
}

} // namespace tsr
