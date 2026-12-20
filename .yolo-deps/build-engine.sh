#!/bin/bash
# Build only on the target Jetson. No global changes; keep a working engine until the new one passes.
set -eo pipefail
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
cd /home/nvidia/yolo_ws
test "$(pwd -P)" = /home/nvidia/yolo_ws
root=$PWD/.yolo-deps/opencv-4.2
test "$(realpath -m "$root")" = "$root"
export TMPDIR="$root/tmp" ROS_HOME="$root/ros-home" ROS_LOG_DIR="$root/ros-home/log"
export HOME="$root/home" LC_ALL=C.UTF-8 CUDA_CACHE_PATH="$PWD/.yolo-deps/trt/cuda-cache" OPENBLAS_NUM_THREADS=1
ws=$PWD
gpu=$ws/.yolo-deps/trt
test "$(realpath -m "$gpu")" = "$gpu"
model=$ws/weights/plantdoc-yolo11n.onnx
engine=$ws/weights/plantdoc-yolo11n.fp16.engine

mkdir -p "$CUDA_CACHE_PATH"
cd "$gpu"
ulimit -c 0
temp=$(mktemp "$gpu/plantdoc.XXXXXXXX")
sha=$(sha256sum "$model")
/usr/src/tensorrt/bin/trtexec --onnx="$model" --saveEngine="$temp" --fp16 --memPoolSize=workspace:1024 --timingCacheFile="$gpu/plantdoc.cache" --buildOnly
test -s "$temp"
/usr/src/tensorrt/bin/trtexec --loadEngine="$temp" --warmUp=500 --duration=2
test "$sha" = "$(sha256sum "$model")"
mv -T "$temp" "$engine"
sha256sum "$model" "$engine" > "$gpu/model.sha256"
echo "Run: bash $ws/.yolo-deps/run-gpu.sh"
