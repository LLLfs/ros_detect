// Copyright 2024 YOLOs-CPP Team
// SPDX-License-Identifier: AGPL-3.0-only
// ROS1 adaptation of DDerer/ros2_yolos_cpp/src/adapters/detector_adapter.cpp.
#include "gemini335_camera/detector_adapter.hpp"
#include "yolos/tasks/detection.hpp"

#ifdef GEMINI335_TENSORRT
#include "trt_runner.hpp"
#endif

#include <cmath>
#include <fstream>
#include <stdexcept>

namespace gemini335_camera {
namespace {
yolos::YOLOVersion parseVersion(const std::string& version) {
  if (version == "v8") return yolos::YOLOVersion::V8;
  if (version == "v11") return yolos::YOLOVersion::V11;
  throw std::invalid_argument("yolo_version must be v11 or v8, using a standard detection head");
}

class StandardDetector : public yolos::det::YOLODetector {
 public:
  StandardDetector(const std::string& model, const std::string& labels,
                   yolos::YOLOVersion version, bool gpu)
      : YOLODetector(model, labels, gpu, version) {
    if (getNumInputNodes() != 1 || getNumOutputNodes() != 1) {
      throw std::invalid_argument("Expected one ONNX input and one output; not a segmentation or pose model");
    }
    const auto input_type = session_.GetInputTypeInfo(0);
    const auto output_type = session_.GetOutputTypeInfo(0);
    const auto input = input_type.GetTensorTypeAndShapeInfo();
    const auto output = output_type.GetTensorTypeAndShapeInfo();
    const auto in = input.GetShape();
    const auto out = output.GetShape();
    if (input.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || in.size() != 4 ||
        in[0] != 1 || in[1] != 3 || in[2] <= 0 || in[3] <= 0 ||
        output.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || out.size() != 3 ||
        out[0] != 1 || out[1] < 5 || out[2] <= out[1]) {
      throw std::invalid_argument("Expected fixed FP32 [1,3,H,W] -> [1,4+classes,anchors], without embedded NMS");
    }
    class_count = static_cast<std::size_t>(out[1] - 4);
#ifdef GEMINI335_TENSORRT
    // ORT is only used for model metadata and the YOLOs-CPP tensor interface.
    output_shape_ = out;
    runner_ = std::make_unique<TrtRunner>(model.substr(0, model.size() - 5) + ".fp16.engine", in, out);
    session_ = Ort::Session(nullptr);
#endif
  }
#ifdef GEMINI335_TENSORRT
  std::vector<yolos::det::Detection> detect(const cv::Mat& image, float conf, float iou) override {
    cv::Size actual;
    yolos::preprocessing::letterBoxToBlob(image, buffer_, inputChannels_, inputShape_, actual, false);
    float* raw = runner_->infer(buffer_.blob);
    auto info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<Ort::Value> views;
    views.push_back(Ort::Value::CreateTensor<float>(info, raw, output_shape_[1] * output_shape_[2],
                                                   output_shape_.data(), output_shape_.size()));
    return postprocess(image.size(), actual, views, version_, conf, iou);
  }
  std::unique_ptr<TrtRunner> runner_;
  std::vector<int64_t> output_shape_;
#endif
  std::size_t class_count = 0;
};
}  // namespace

class DetectorAdapter::Impl {
 public:
  std::unique_ptr<StandardDetector> detector;
  std::vector<std::string> names;
};

DetectorAdapter::DetectorAdapter(const std::string& model, const std::string& labels,
                                 const std::string& version, bool use_gpu)
    : impl_(std::make_unique<Impl>()) {
  if (model.size() < 5 || model.substr(model.size() - 5) != ".onnx" || !std::ifstream(model)) {
    throw std::invalid_argument("model_path must point to a readable .onnx detection model: " + model);
  }
  if (!labels.empty() && !std::ifstream(labels)) {
    throw std::invalid_argument("labels_path is not readable: " + labels);
  }
#ifdef GEMINI335_TENSORRT
  if (!use_gpu) throw std::invalid_argument("TensorRT target requires use_gpu=true");
  impl_->detector = std::make_unique<StandardDetector>(model, labels, parseVersion(version), false);
#else
  impl_->detector = std::make_unique<StandardDetector>(model, labels, parseVersion(version), use_gpu);
  if (use_gpu && impl_->detector->getDevice() != "gpu") {
    throw std::runtime_error("use_gpu=true requires ONNX Runtime with a working CUDA Execution Provider");
  }
#endif
  const auto& metadata_names = impl_->detector->getExportedClassNamesFromMetadata();
  if (labels.empty() && metadata_names.size() == impl_->detector->class_count) {
    impl_->names = metadata_names;
  } else if (!labels.empty()) {
    impl_->names = impl_->detector->getClassNames();
  }
  if (!labels.empty() && impl_->names.size() != impl_->detector->class_count) {
    throw std::invalid_argument("labels_path must provide one class name per model class in class-ID order");
  }
}

DetectorAdapter::~DetectorAdapter() = default;

const std::vector<std::string>& DetectorAdapter::classNames() const { return impl_->names; }

std::vector<Detection> DetectorAdapter::detect(const cv::Mat& bgr, float confidence, float nms) {
  if (bgr.empty() || bgr.type() != CV_8UC3) throw std::invalid_argument("Expected non-empty BGR8 image");
  const auto output = impl_->detector->detect(bgr, confidence, nms);
  const cv::Rect bounds(0, 0, bgr.cols, bgr.rows);
  std::vector<Detection> result;
  result.reserve(output.size());
  for (const auto& det : output) {
    const cv::Rect box = cv::Rect(det.box.x, det.box.y, det.box.width, det.box.height) & bounds;
    if (!box.empty() && det.classId >= 0 && std::isfinite(det.conf) &&
        det.conf >= confidence && det.conf <= 1.0f) {
      result.push_back({box, det.conf, det.classId});
    }
  }
  return result;
}

}  // namespace gemini335_camera
