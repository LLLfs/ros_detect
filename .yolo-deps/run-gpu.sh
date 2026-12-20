#!/bin/bash
# Launch the workspace detector with the PlantDoc ONNX model.
# If a camera node is already running, pass start_camera:=false.
set -eo pipefail
ws=/home/nvidia/yolo_ws
cd "$ws"
root="$ws/.yolo-deps/opencv-4.2"
test "$(pwd -P)" = "$ws" && test "$(realpath "$root")" = "$root" || exit 1
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export ROS_HOME="$root/ros-home" ROS_LOG_DIR="$root/ros-home/log" TMPDIR="$root/tmp"
export HOME="$root/home"
unset ROS_PACKAGE_PATH CMAKE_PREFIX_PATH LD_LIBRARY_PATH PYTHONPATH PKG_CONFIG_PATH ROS_ROOT ROS_DISTRO
source /opt/ros/noetic/setup.bash
source "$ws/devel/setup.bash"
model="$ws/weights/plantdoc-yolo11n.onnx"
test -r "$model" && test -x "$ws/devel/lib/gemini335_camera/yolos_detector_trt_node" || { echo 'Check model and build-gpu.sh' >&2; exit 1; }
export CUDA_CACHE_PATH="$ws/.yolo-deps/trt/cuda-cache"
sha256sum -c "$ws/.yolo-deps/trt/model.sha256"
cd "$root/home"
exec roslaunch gemini335_camera yolo.launch model_path:="$model" tensorrt:=true "$@"
