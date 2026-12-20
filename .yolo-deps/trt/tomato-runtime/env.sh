#!/bin/bash
set -eo pipefail
ws=/home/nvidia/yolo_ws
cd "$ws"
r="$ws/.yolo-deps/trt/tomato-runtime"
test "$(pwd -P)" = "$ws" && test "$(realpath "$r")" = "$r" || exit 1
export HOME="$r/home" ROS_HOME="$r/ros" ROS_LOG_DIR="$r/ros/log" TMPDIR="$r/tmp"
export CUDA_CACHE_PATH="$r/cuda" XDG_CACHE_HOME="$r/cache" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$HOME" "$ROS_LOG_DIR" "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME" "$r/logs"
unset ROS_PACKAGE_PATH CMAKE_PREFIX_PATH LD_LIBRARY_PATH PYTHONPATH PKG_CONFIG_PATH ROS_ROOT ROS_DISTRO
source /opt/ros/noetic/setup.bash
source "$ws/devel/setup.bash"
cd "$ws"
