#!/bin/bash
set -eo pipefail
source /home/nvidia/yolo_ws/.yolo-deps/trt/tomato-runtime/env.sh
test -x devel/lib/gemini335_camera/yolos_detector_trt_node || { echo "Missing TensorRT node" >&2; exit 1; }
profile=pv12-640
for option in "$@"; do
  case "$option" in
    pv12:=false|pv12:=False|pv12:=0) profile=tomato-uav ;;
    pv12:=true|pv12:=True|pv12:=1) profile=pv12-640 ;;
  esac
done
sha256sum -c "weights/$profile/model.sha256"
cd "$HOME"
exec roslaunch gemini335_camera yolo.launch "$@"
