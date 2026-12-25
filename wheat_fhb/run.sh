#!/bin/bash
set -eo pipefail
cd /home/nvidia/yolo_ws
load_wfd_env() { source .yolo-deps/trt/tomato-runtime/env.sh; }
load_wfd_env
cd "$ws/wheat_fhb"
export PYTHONPATH="$PWD/deps:/home/nvidia/.local/lib/python3.8/site-packages:$PYTHONPATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
case "$1" in
  camera) shift; bash ./ros.sh --camera "$@" ;;
  node) shift; exec python3 -Bu ros_wfd.py "$@" ;;
  detect) shift; exec python3 -Bu wfd.py "$@" ;;
  *) LD_PRELOAD="$PWD/deps/scikit_learn.libs/libgomp-d22c30c5.so.1.0.0" exec python3 -Bu analyze.py "$@" ;;
esac
