#!/bin/bash
set -eo pipefail
source /home/nvidia/yolo_ws/.yolo-deps/trt/tomato-runtime/env.sh
test -x devel/lib/gemini335_camera/yolos_detector_trt_node || { echo "Missing TensorRT node" >&2; exit 1; }
sha256sum -c weights/tomato-uav/model.sha256
cd "$HOME"
exec roslaunch gemini335_camera yolo.launch "$@"
