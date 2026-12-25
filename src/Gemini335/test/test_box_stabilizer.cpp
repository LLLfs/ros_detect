// SPDX-License-Identifier: AGPL-3.0-only
#include "gemini335_camera/box_stabilizer.hpp"

#include <gtest/gtest.h>
#include <stdexcept>

namespace gemini335_camera {
namespace {

DetectionFrame frame(std::uint64_t seq, double time, std::string id = "camera", int width = 640) {
  return {seq, seq, time, {width, 480}, id};
}

Detection box(int x, int class_id = 0, float confidence = 0.9f) {
  return {{x, 40, 100, 100}, confidence, class_id};
}

TEST(BoxStabilizer, SmoothsGeometryButKeepsCurrentConfidence) {
  BoxStabilizer stabilizer(0.25, 0.3, 0.5);
  EXPECT_DOUBLE_EQ(stabilizer.update({box(10)}, frame(1, 0.0)).at(0).box.x, 10.0);
  auto measured = box(20, 0, 0.7f);
  measured.box = {20, 44, 108, 120};
  const auto& output = stabilizer.update({measured}, frame(2, 0.1)).at(0);
  EXPECT_DOUBLE_EQ(output.box.x, 12.5);
  EXPECT_DOUBLE_EQ(output.box.y, 41.0);
  EXPECT_DOUBLE_EQ(output.box.width, 102.0);
  EXPECT_DOUBLE_EQ(output.box.height, 105.0);
  EXPECT_FLOAT_EQ(output.confidence, 0.7f);
  EXPECT_DOUBLE_EQ(stabilizer.update({measured}, frame(2, 0.1)).at(0).box.x, 12.5);
}

TEST(BoxStabilizer, AssociatesSameClassTargetsIndependentlyOfInputOrder) {
  BoxStabilizer stabilizer(0.25, 0.3, 0.5);
  stabilizer.update({box(10), box(300), box(10, 1)}, frame(1, 0.0));
  const auto& output = stabilizer.update({box(308), box(28, 1), box(18)}, frame(2, 0.1));
  ASSERT_EQ(output.size(), 3u);
  EXPECT_DOUBLE_EQ(output[0].box.x, 302.0);
  EXPECT_DOUBLE_EQ(output[1].box.x, 14.5);
  EXPECT_EQ(output[1].class_id, 1);
  EXPECT_DOUBLE_EQ(output[2].box.x, 12.0);
}

TEST(BoxStabilizer, NeverPublishesMissedBoxesAndExpiresHistory) {
  BoxStabilizer stabilizer(0.25, 0.3, 0.5);
  stabilizer.update({box(10)}, frame(1, 0.0));
  EXPECT_TRUE(stabilizer.update({}, frame(2, 0.1)).empty());
  EXPECT_DOUBLE_EQ(stabilizer.update({box(30)}, frame(3, 0.2)).at(0).box.x, 15.0);
  EXPECT_DOUBLE_EQ(stabilizer.update({box(40)}, frame(4, 0.8)).at(0).box.x, 40.0);
}

TEST(BoxStabilizer, ResetsOnResolutionSourceAndStampChanges) {
  BoxStabilizer stabilizer(0.25, 0.3, 0.5);
  stabilizer.update({box(10)}, frame(1, 0.0));
  EXPECT_DOUBLE_EQ(stabilizer.update({box(20)}, frame(2, 0.1, "camera", 320)).at(0).box.x, 20.0);
  EXPECT_DOUBLE_EQ(stabilizer.update({box(30)}, frame(3, 0.2, "other", 320)).at(0).box.x, 30.0);
  auto backwards = frame(4, 0.3, "other", 320);
  backwards.stamp_ns = 1;
  EXPECT_DOUBLE_EQ(stabilizer.update({box(40)}, backwards).at(0).box.x, 40.0);
}

TEST(BoxStabilizer, DoesNotSmoothUnmatchedDetections) {
  BoxStabilizer stabilizer(0.25, 0.3, 0.5);
  stabilizer.update({box(10)}, frame(1, 0.0));
  EXPECT_DOUBLE_EQ(stabilizer.update({box(300)}, frame(2, 0.1)).at(0).box.x, 300.0);
}

TEST(BoxStabilizer, ConfirmsThreeOfFiveWithoutGhosts) {
  BoxStabilizer s(1, .3, .5, 5, 3);
  EXPECT_TRUE(s.update({box(10)}, frame(1, .01)).empty());
  EXPECT_TRUE(s.update({}, frame(2, .02)).empty());
  EXPECT_TRUE(s.update({box(15)}, frame(3, .03)).empty());
  EXPECT_TRUE(s.update({}, frame(4, .04)).empty());
  const auto& out = s.update({box(20, 0, .71f)}, frame(5, .05));
  ASSERT_EQ(out.size(), 1u);
  EXPECT_FLOAT_EQ(out[0].confidence, .71f);
  EXPECT_TRUE(s.update({}, frame(6, .06)).empty());
  EXPECT_TRUE(s.update({}, frame(7, .07)).empty());
  EXPECT_TRUE(s.update({box(21)}, frame(8, .08)).empty());
}

TEST(BoxStabilizer, NoDoubleVotesOrClassMixing) {
  BoxStabilizer s(.35, .3, .5, 5, 3);
  EXPECT_TRUE(s.update({box(10)}, frame(1, .01)).empty());
  EXPECT_TRUE(s.update({box(10)}, frame(1, .01)).empty());
  auto duplicate = frame(2, .02);
  duplicate.stamp_ns = 1;
  EXPECT_TRUE(s.update({box(10)}, duplicate).empty());
  EXPECT_TRUE(s.update({box(10, 1), box(300)}, frame(3, .03)).empty());
  EXPECT_TRUE(s.update({box(10), box(11)}, frame(4, .04)).empty());
  const auto& out = s.update({box(300), box(10, 1), box(10)}, frame(5, .05));
  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].class_id, 0);
  EXPECT_DOUBLE_EQ(out[0].box.x, 10);
}

TEST(BoxStabilizer, ResetsConfirmationAfterPauseOrSourceChange) {
  BoxStabilizer s(.35, .3, .5, 5, 3);
  EXPECT_TRUE(s.update({box(10)}, frame(1, .01)).empty());
  EXPECT_TRUE(s.update({box(10)}, frame(2, .02)).empty());
  EXPECT_TRUE(s.update({box(10)}, frame(3, .7)).empty());
  EXPECT_TRUE(s.update({box(10)}, frame(4, .8)).empty());
  EXPECT_TRUE(s.update({box(10)}, frame(5, .9, "other")).empty());
  EXPECT_TRUE(s.update({box(10)}, frame(6, 1., "other")).empty());
  EXPECT_EQ(s.update({box(10)}, frame(7, 1.1, "other")).size(), 1u);
}

TEST(BoxStabilizer, RejectsInvalidVotingWindow) {
  EXPECT_THROW(BoxStabilizer(1, .3, .5, 0, 1), std::invalid_argument);
  EXPECT_THROW(BoxStabilizer(1, .3, .5, 5, 6), std::invalid_argument);
  EXPECT_THROW(BoxStabilizer(1, .3, .5, 5, 0), std::invalid_argument);
  EXPECT_THROW(BoxStabilizer(1, .3, .5, 65, 3), std::invalid_argument);
}

TEST(BoxStabilizer, RejectsInvalidParameters) {
  EXPECT_THROW(BoxStabilizer(0.0, 0.3, 0.5), std::invalid_argument);
  EXPECT_THROW(BoxStabilizer(0.35, -0.1, 0.5), std::invalid_argument);
  EXPECT_THROW(BoxStabilizer(0.35, 0.3, 0.0), std::invalid_argument);
}

}  // namespace
}  // namespace gemini335_camera

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
