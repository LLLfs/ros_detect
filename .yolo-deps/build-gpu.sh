#!/bin/bash
set -eo pipefail
ws=/home/nvidia/yolo_ws
cd "$ws"
root="$ws/.yolo-deps/opencv-4.2"
test "$(pwd -P)" = "$ws"
test "$(realpath "$root")" = "$root"
for dir in build devel install; do test ! -L "$dir"; done
if [ "$1" != "--clean-env" ]; then
  exec env -i HOME="$root/home" USER=nvidia LOGNAME=nvidia PATH=/usr/bin:/bin LANG=C.UTF-8 TMPDIR="$root/tmp" ROS_HOME="$root/ros-home" ROS_LOG_DIR="$root/ros-home/log" PYTHONDONTWRITEBYTECODE=1 bash "$ws/.yolo-deps/build-gpu.sh" --clean-env
fi
source /opt/ros/noetic/setup.bash
python3 -B src/Gemini335/test/generate_yolo_fixture.py "$ws/.yolo-deps/yolo_fixture.onnx"
catkin_make -j1 --force-cmake -DCMAKE_BUILD_TYPE=Release -DBUILD_GEMINI335_YOLO=ON -DBUILD_GEMINI335_TENSORRT=ON \
  -DYOLOS_CPP_ROOT:PATH="$ws/.yolo-deps/YOLOs-CPP" \
  -DONNXRUNTIME_ROOT:PATH="$ws/.yolo-deps/onnxruntime" \
  -DYOLO_TEST_MODEL:FILEPATH="$ws/.yolo-deps/yolo_fixture.onnx" \
  -DOpenCV_DIR:PATH="$root/prefix/usr/lib/aarch64-linux-gnu/cmake/opencv4" \
  -DCMAKE_PROJECT_INCLUDE:FILEPATH="$root/headers.cmake" \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_FIND_PACKAGE_NO_PACKAGE_REGISTRY=ON

