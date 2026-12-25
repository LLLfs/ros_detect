// Copyright 2024 YOLOs-CPP Team
// SPDX-License-Identifier: AGPL-3.0-only
// ROS1 adaptation of DDerer/ros2_yolos_cpp/src/nodes/detector_node.cpp.
#include "gemini335_camera/DetectImage.h"
#include "gemini335_camera/box_stabilizer.hpp"
#include "gemini335_camera/detector_adapter.hpp"

#include <cv_bridge/cv_bridge.h>
#include <image_transport/image_transport.h>
#include <opencv2/imgproc.hpp>
#include <ros/ros.h>
#include <sensor_msgs/image_encodings.h>
#include <vision_msgs/Detection2DArray.h>

#include <algorithm>
#include <vector>
#include <xmlrpcpp/XmlRpcValue.h>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace gemini335_camera {
namespace {

class YolosDetectorNode {
 public:
  YolosDetectorNode() {
    const auto model = private_nh_.param<std::string>("model_path", "");
    const auto labels = private_nh_.param<std::string>("labels_path", "");
    const auto version = private_nh_.param<std::string>("yolo_version", "v11");
    const bool gpu = private_nh_.param("use_gpu", false);
    const double confidence = private_nh_.param("conf_threshold", 0.4);
    const double nms = private_nh_.param("nms_threshold", 0.45);
    max_frame_age_ = private_nh_.param("max_frame_age_sec", 2.0);
    if (!inRange(confidence) || !inRange(nms) || !std::isfinite(max_frame_age_) || max_frame_age_ <= 0) {
      throw std::invalid_argument("Thresholds must be in [0, 1] and max_frame_age_sec must be positive and finite");
    }
    confidence_ = static_cast<float>(confidence);
    nms_ = static_cast<float>(nms);
    continuous_ = private_nh_.param("continuous", true);
    roi_enabled_ = roiParam("enabled", false);
    if (roi_enabled_) {
      roi_left_ = roiParam("x_min", 0.0);
      roi_top_ = roiParam("y_min", 0.0);
      roi_right_ = roiParam("x_max", 1.0);
      roi_bottom_ = roiParam("y_max", 1.0);
      if (!inRange(roi_left_) || !inRange(roi_top_) || !inRange(roi_right_) ||
          !inRange(roi_bottom_) || roi_left_ >= roi_right_ || roi_top_ >= roi_bottom_) {
        throw std::invalid_argument("ROI requires 0 <= x_min < x_max <= 1 and 0 <= y_min < y_max <= 1");
      }
    }
    const bool smooth = private_nh_.param("box_smoothing_enabled", true);
    // On-demand requests retain the original single-image contract.
    const bool confirm = continuous_ && private_nh_.param("confirmation_enabled", false);
    const int window = confirm ? private_nh_.param("confirmation_window", 5) : 1;
    const int hits = confirm ? private_nh_.param("confirmation_min_hits", 3) : 1;
    if (smooth || confirm) {
      stabilizer_ = std::make_unique<BoxStabilizer>(
          smooth ? private_nh_.param("box_smoothing_alpha", 0.35) : 1.0,
          private_nh_.param("box_match_iou", 0.30),
          private_nh_.param("box_track_max_gap_sec", 0.5), window, hits);
    }
    ROS_INFO_STREAM("Detection confirmation: " << hits << " of " << window << " frames");
    detector_ = std::make_unique<DetectorAdapter>(model, labels, version, gpu);
    const auto& names = detector_->classNames();
    loadClassThresholds(names);
    if (!names.empty()) private_nh_.setParam("class_names", names);
    else if (private_nh_.hasParam("class_names")) private_nh_.deleteParam("class_names");

    detections_pub_ = private_nh_.advertise<vision_msgs::Detection2DArray>("detections", 1);
    if (private_nh_.param("publish_annotated", true)) {
      annotated_pub_ = private_transport_.advertise("image_annotated", 1);
    }
    image_sub_ = transport_.subscribe("image_raw", 1, &YolosDetectorNode::onImage, this,
                                     image_transport::TransportHints("raw", ros::TransportHints().tcpNoDelay(), private_nh_));
    detect_service_ = private_nh_.advertiseService("detect", &YolosDetectorNode::onDetect, this);
    ROS_INFO_STREAM("YOLO model " << model << "; input " << image_sub_.getTopic()
                    << (continuous_ ? " (continuous)" : " (on demand)"));
  }

 private:
  static bool inRange(double x) { return std::isfinite(x) && x >= 0.0 && x <= 1.0; }

  template <typename T>
  T roiParam(const std::string& name, const T& fallback) const {
    const std::string key = "roi/" + name;
    T value = fallback;
    if (!private_nh_.getParam(key, value) && private_nh_.hasParam(key)) {
      throw std::invalid_argument("Invalid parameter type for " + key);
    }
    return value;
  }

  void loadClassThresholds(const std::vector<std::string>& names) {
    candidate_threshold_ = confidence_;
    XmlRpc::XmlRpcValue overrides;
    if (!private_nh_.getParam("class_conf_thresholds", overrides)) return;
    if (overrides.getType() != XmlRpc::XmlRpcValue::TypeStruct)
      throw std::invalid_argument("class_conf_thresholds must map model label names to scores");
    thresholds_.assign(names.size(), confidence_);
    for (auto it = overrides.begin(); it != overrides.end(); ++it) {
      const auto& key = it->first;
      const auto label = std::find(names.begin(), names.end(), key);
      if (label == names.end())
        throw std::invalid_argument("Unknown label in class_conf_thresholds: " + key);
      auto& val = it->second;
      double score = -1;
      if (val.getType() == XmlRpc::XmlRpcValue::TypeDouble) score = static_cast<double>(val);
      if (val.getType() == XmlRpc::XmlRpcValue::TypeInt) score = static_cast<int>(val);
      if (!inRange(score))
        throw std::invalid_argument("Expected a number in [0,1] for class_conf_thresholds/" + key);
      thresholds_[label - names.begin()] = static_cast<float>(score);
      ROS_INFO_STREAM("Confidence override " << key << " = " << score);
    }
    if (!thresholds_.empty())
      candidate_threshold_ = *std::min_element(thresholds_.begin(), thresholds_.end());
  }

  cv::Rect imageRegion(const cv::Size& size) const {
    if (!roi_enabled_) return {0, 0, size.width, size.height};
    const int left = static_cast<int>(std::floor(roi_left_ * size.width));
    const int top = static_cast<int>(std::floor(roi_top_ * size.height));
    const int right = static_cast<int>(std::ceil(roi_right_ * size.width));
    const int bottom = static_cast<int>(std::ceil(roi_bottom_ * size.height));
    return cv::Rect(left, top, right - left, bottom - top) & cv::Rect(0, 0, size.width, size.height);
  }

  void onImage(const sensor_msgs::ImageConstPtr& image) {
    try {
      latest_ = cv_bridge::toCvShare(image, sensor_msgs::image_encodings::BGR8);
      last_received_ = ros::SteadyTime::now();
      ++frame_sequence_;
      if (continuous_) run(*latest_);
    } catch (const std::exception& error) {
      ROS_WARN_STREAM_THROTTLE(2.0, "YOLO image processing failed: " << error.what());
    }
  }

  bool onDetect(DetectImage::Request&, DetectImage::Response& response) {
    if (!latest_ || (ros::SteadyTime::now() - last_received_).toSec() > max_frame_age_) {
      response.success = false;
      response.message = "No fresh image available";
      return true;
    }
    try {
      response.detections = run(*latest_);
      response.success = true;
      response.message = response.detections.detections.empty() ? "No target detected" : "OK";
    } catch (const std::exception& error) {
      response.success = false;
      response.message = error.what();
    }
    return true;
  }

  vision_msgs::Detection2DArray run(const cv_bridge::CvImage& frame) {
    const auto region = imageRegion(frame.image.size());
    if (region.empty()) throw std::invalid_argument("Empty image or ROI");
    // A submatrix shares pixels with the full frame; only this region reaches YOLO.
    // Class-aware NMS. Keep low-threshold candidates, then apply the original
    // strict score comparison before tracking, annotation and service output.
    auto predictions = detector_->detect(frame.image(region), candidate_threshold_, nms_);
    if (!thresholds_.empty()) {
      predictions.erase(std::remove_if(predictions.begin(), predictions.end(), [this](const auto& det) {
        const auto id = static_cast<std::size_t>(det.class_id);
        return det.confidence <= (id < thresholds_.size() ? thresholds_[id] : confidence_);
      }), predictions.end());
    }
    for (auto& prediction : predictions) prediction.box += region.tl();
    vision_msgs::Detection2DArray message;
    message.header = frame.header;
    message.detections.reserve(predictions.size());
    const bool draw = annotated_pub_ && annotated_pub_.getNumSubscribers() > 0;
    cv::Mat annotated;
    if (draw) {
      annotated = frame.image.clone();
      if (roi_enabled_) cv::rectangle(annotated, region, cv::Scalar(0, 200, 255), 1);
    }
    const auto& names = detector_->classNames();
    const auto publish_box = [&](const auto& prediction) {
      const auto& box = prediction.box;
      vision_msgs::Detection2D detection;
      detection.header = frame.header;
      detection.bbox.center.x = box.x + box.width * 0.5;
      detection.bbox.center.y = box.y + box.height * 0.5;
      detection.bbox.size_x = box.width;
      detection.bbox.size_y = box.height;
      detection.results.resize(1);
      auto& result = detection.results.front();
      result.id = prediction.class_id;
      result.score = prediction.confidence;
      result.pose.pose.orientation.w = 1.0;  // 2D only; no 3D pose estimated.
      message.detections.push_back(std::move(detection));
      if (draw) {
        const auto id = static_cast<std::size_t>(prediction.class_id);
        const auto label = (id < names.size() ? names[id] : std::to_string(id)) +
                           " " + cv::format("%.2f", prediction.confidence);
        const cv::Rect display_box(box);
        cv::rectangle(annotated, display_box, cv::Scalar(0, 220, 0), 2);
        cv::putText(annotated, label, cv::Point(display_box.x, display_box.y > 18 ? display_box.y - 4 : display_box.y + 16),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 220, 0), 1, cv::LINE_AA);
      }
    };
    if (stabilizer_) {
      const DetectionFrame context{frame_sequence_, frame.header.stamp.toNSec(), last_received_.toSec(),
                                   frame.image.size(), frame.header.frame_id};
      for (const auto& box : stabilizer_->update(predictions, context)) publish_box(box);
    } else {
      for (const auto& box : predictions) publish_box(box);
    }
    detections_pub_.publish(message);
    if (draw) annotated_pub_.publish(cv_bridge::CvImage(frame.header, "bgr8", annotated).toImageMsg());
    return message;
  }

  ros::NodeHandle nh_;
  ros::NodeHandle private_nh_{"~"};
  image_transport::ImageTransport transport_{nh_};
  image_transport::ImageTransport private_transport_{private_nh_};
  std::unique_ptr<DetectorAdapter> detector_;
  std::unique_ptr<BoxStabilizer> stabilizer_;
  std::uint64_t frame_sequence_ = 0;
  cv_bridge::CvImageConstPtr latest_;
  ros::SteadyTime last_received_;
  float confidence_ = 0.4f;
  std::vector<float> thresholds_;
  float candidate_threshold_ = 0.4f;
  float nms_ = 0.45f;
  double max_frame_age_ = 2.0;
  bool continuous_ = true;
  bool roi_enabled_ = false;
  double roi_left_ = 0.0;
  double roi_top_ = 0.0;
  double roi_right_ = 1.0;
  double roi_bottom_ = 1.0;
  ros::Publisher detections_pub_;
  image_transport::Publisher annotated_pub_;
  image_transport::Subscriber image_sub_;
  ros::ServiceServer detect_service_;
};

}  // namespace
}  // namespace gemini335_camera

int main(int argc, char** argv) {
  ros::init(argc, argv, "yolos_detector");
  try {
    gemini335_camera::YolosDetectorNode node;
    ros::spin();  // Serialize stream and service access to the inference session.
  } catch (const std::exception& error) {
    ROS_FATAL_STREAM("YOLO startup failed: " << error.what());
    return 1;
  }
  return 0;
}
