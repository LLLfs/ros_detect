// SPDX-License-Identifier: AGPL-3.0-only
#include "gemini335_camera/box_stabilizer.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace gemini335_camera {
namespace {

double iou(const cv::Rect2d& a, const cv::Rect2d& b) {
  const double overlap = (a & b).area();
  const double combined = a.area() + b.area() - overlap;
  return combined > 0.0 ? overlap / combined : 0.0;
}

cv::Rect2d blend(const cv::Rect2d& old_box, const cv::Rect2d& new_box, double alpha) {
  const double history = 1.0 - alpha;
  return {history * old_box.x + alpha * new_box.x,
          history * old_box.y + alpha * new_box.y,
          history * old_box.width + alpha * new_box.width,
          history * old_box.height + alpha * new_box.height};
}

}  // namespace

BoxStabilizer::BoxStabilizer(double alpha, double match_iou, double max_gap_sec,
                             int window, int min_hits)
    : alpha_(alpha), match_iou_(match_iou), max_gap_sec_(max_gap_sec),
      window_(window), min_hits_(min_hits) {
  if (window < 1 || window > 64 || min_hits < 1 || min_hits > window) {
    throw std::invalid_argument("Require 1 <= confirmation_min_hits <= confirmation_window <= 64");
  }
  if (!std::isfinite(alpha_) || alpha_ <= 0.0 || alpha_ > 1.0 ||
      !std::isfinite(match_iou_) || match_iou_ <= 0.0 || match_iou_ > 1.0 ||
      !std::isfinite(max_gap_sec_) || max_gap_sec_ <= 0.0) {
    throw std::invalid_argument("Box alpha and match IoU must be in (0, 1]; max gap must be positive and finite");
  }
}

const std::vector<StabilizedDetection>& BoxStabilizer::update(
    const std::vector<Detection>& detections, const DetectionFrame& frame) {
  if (has_frame_ && frame.sequence == previous_.sequence) return output_;
  if (has_frame_ && (frame.size != previous_.size || frame.frame_id != previous_.frame_id ||
                     frame.received_sec < previous_.received_sec ||
                     (frame.stamp_ns && previous_.stamp_ns && frame.stamp_ns < previous_.stamp_ns))) {
    tracks_.clear();
  } else if (has_frame_ && min_hits_ > 1 && frame.stamp_ns &&
             frame.stamp_ns == previous_.stamp_ns &&
             frame.received_sec - previous_.received_sec <= max_gap_sec_) {
    // A duplicate stamped image cannot supply another vote.
    return output_;
  }
  tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(), [&](const Track& track) {
    return frame.received_sec - track.seen_sec > max_gap_sec_;
  }), tracks_.end());

  // A missed frame shifts in a zero. Never draw a predicted or stale box.
  for (auto& track : tracks_) {
    track.hits <<= 1;
    if (window_ < 64) track.hits.reset(window_);
  }

  struct Match {
    std::size_t track;
    std::size_t detection;
    double overlap;
  };
  std::vector<Match> candidates;
  for (std::size_t t = 0; t < tracks_.size(); ++t) {
    for (std::size_t d = 0; d < detections.size(); ++d) {
      if (tracks_[t].class_id != detections[d].class_id) continue;
      // Associate with the last measured box, not the lagged display box.
      const double overlap = iou(tracks_[t].measured, detections[d].box);
      if (overlap >= match_iou_) candidates.push_back({t, d, overlap});
    }
  }
  std::sort(candidates.begin(), candidates.end(), [](const Match& a, const Match& b) {
    if (a.overlap != b.overlap) return a.overlap > b.overlap;
    if (a.detection != b.detection) return a.detection < b.detection;
    return a.track < b.track;
  });

  output_.clear();
  output_.reserve(detections.size());
  for (const auto& detection : detections) {
    output_.push_back({detection.box, detection.confidence, detection.class_id});
  }
  std::vector<bool> confirmed(detections.size(), min_hits_ == 1);
  std::vector<bool> used_tracks(tracks_.size(), false);
  std::vector<bool> used_detections(detections.size(), false);
  for (const auto& match : candidates) {
    if (used_tracks[match.track] || used_detections[match.detection]) continue;
    const auto& detection = detections[match.detection];
    auto& track = tracks_[match.track];
    track.smoothed = blend(track.smoothed, detection.box, alpha_);
    track.measured = detection.box;
    track.seen_sec = frame.received_sec;
    track.hits.set(0);
    confirmed[match.detection] = static_cast<int>(track.hits.count()) >= min_hits_;
    output_[match.detection].box = track.smoothed;
    used_tracks[match.track] = true;
    used_detections[match.detection] = true;
  }
  for (std::size_t d = 0; d < detections.size(); ++d) {
    if (used_detections[d]) continue;
    const auto& detection = detections[d];
    tracks_.push_back({detection.box, detection.box, frame.received_sec, detection.class_id});
  }
  // Keep the detector order, and the score of the current observation.
  std::size_t keep = 0;
  for (std::size_t i = 0; i < output_.size(); ++i) {
    if (confirmed[i]) output_[keep++] = output_[i];
  }
  output_.resize(keep);
  previous_ = frame;
  has_frame_ = true;
  return output_;
}

}  // namespace gemini335_camera
