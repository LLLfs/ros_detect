// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace gemini335_camera {

// TensorRT 8.5+, single static image, linear FP32 I/O. FP16 is selected at
// engine build time. Keep one stream, execution context and buffers per node.
class TrtRunner {
  struct Logger final : nvinfer1::ILogger {
    void log(Severity level, const char* msg) noexcept override {
      if (level <= Severity::kWARNING) std::fprintf(stderr, "TensorRT: %s\n", msg);
    }
  };
  static void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
  }
  struct Buffer {
    void* ptr = nullptr;
    size_t bytes = 0;
    ~Buffer() { if (ptr) cudaFree(ptr); }
  };
  struct Stream {
    cudaStream_t handle = nullptr;
    ~Stream() {
      if (handle) {
        cudaStreamSynchronize(handle);
        cudaStreamDestroy(handle);
      }
    }
  };
  Logger logger_;
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  Buffer input_, output_;
  std::vector<float> result_;
  Stream stream_;

 public:
  TrtRunner(const std::string& path, const std::vector<int64_t>& in,
            const std::vector<int64_t>& out) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() <= 0) throw std::runtime_error("Missing TensorRT engine: " + path);
    std::vector<char> plan(static_cast<size_t>(file.tellg()));
    if (!file.seekg(0).read(plan.data(), plan.size())) throw std::runtime_error("Cannot read " + path);
    check(cudaSetDevice(0));
    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    if (!runtime_) throw std::runtime_error("Cannot initialize TensorRT");
    engine_.reset(runtime_->deserializeCudaEngine(plan.data(), plan.size()));
    if (!engine_ || engine_->getNbIOTensors() != 2) throw std::runtime_error("Expected one TensorRT input and output");
    context_.reset(engine_->createExecutionContext());
    if (!context_) throw std::runtime_error("TensorRT execution context failed");
    check(cudaStreamCreateWithFlags(&stream_.handle, cudaStreamNonBlocking));
    for (int i = 0; i < 2; ++i) {
      const auto* name = engine_->getIOTensorName(i);
      const bool is_input = engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT;
      const auto& shape = is_input ? in : out;
      auto& buffer = is_input ? input_ : output_;
      const auto dims = engine_->getTensorShape(name);
      if (buffer.ptr || dims.nbDims != static_cast<int>(shape.size()) ||
          !std::equal(shape.begin(), shape.end(), dims.d) ||
          engine_->getTensorDataType(name) != nvinfer1::DataType::kFLOAT ||
          engine_->getTensorFormat(name) != nvinfer1::TensorFormat::kLINEAR ||
          engine_->getTensorLocation(name) != nvinfer1::TensorLocation::kDEVICE)
        throw std::runtime_error("TensorRT binding does not match ONNX: " + std::string(name));
      buffer.bytes = sizeof(float);
      for (auto dim : shape) buffer.bytes *= dim;
      check(cudaMalloc(&buffer.ptr, buffer.bytes));
      if (!context_->setTensorAddress(name, buffer.ptr)) throw std::runtime_error("Cannot bind TensorRT tensor");
    }
    result_.resize(output_.bytes / sizeof(float));
    std::fprintf(stderr, "GPU inference: TensorRT %s\n", path.c_str());
  }

  float* infer(const std::vector<float>& blob) {
    if (blob.size() * sizeof(float) != input_.bytes) throw std::runtime_error("Unexpected input tensor size");
    auto stream = stream_.handle;
    check(cudaMemcpyAsync(input_.ptr, blob.data(), input_.bytes, cudaMemcpyHostToDevice, stream));
    if (!context_->enqueueV3(stream)) {
      cudaStreamSynchronize(stream);
      throw std::runtime_error("TensorRT enqueueV3 failed");
    }
    check(cudaMemcpyAsync(result_.data(), output_.ptr, output_.bytes, cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    return result_.data();
  }
};

}  // namespace gemini335_camera
