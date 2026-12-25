#!/bin/bash
set -e
cd "$(dirname "$0")"
test -s installed.json || { echo 'First build and validate with python3 install.py'; exit 1; }
load_wfd_ros() { source /opt/ros/noetic/setup.bash; source /home/nvidia/yolo_ws/devel/setup.bash; }
load_wfd_ros
export OPENBLAS_NUM_THREADS=1
if [ "${1:-}" = "--camera" ]; then
  shift
  if rostopic list 2>/dev/null | grep -Fxq /camera/color/image_raw; then
    echo "Reusing existing camera"
  else
    roslaunch gemini335_camera camera.launch enable_depth:=false monitor_streams:=false &
    camera=$!
    trap 'kill -INT "$camera" 2>/dev/null || true' EXIT
    for _ in $(seq 1 45); do
      kill -0 "$camera" || exit 1
      if rostopic list 2>/dev/null | grep -Fxq /camera/color/image_raw; then break; fi
      sleep 1
    done
  fi
fi
rostopic list >/dev/null || { echo "ROS master not running. Use bash ros.sh --camera"; exit 1; }
python3 -Bu ros_wfd.py "$@"
