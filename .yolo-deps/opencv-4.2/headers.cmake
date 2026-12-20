# Only affect the camera targets in this catkin workspace.
if(CMAKE_SOURCE_DIR STREQUAL "/home/nvidia/yolo_ws/src" AND
   (PROJECT_NAME STREQUAL "orbbec_camera" OR PROJECT_NAME STREQUAL "gemini335_camera"))
  set(_cv42_headers "${CMAKE_CURRENT_LIST_DIR}/prefix/usr/include/opencv4")
  if(NOT EXISTS "${_cv42_headers}/opencv2/core/version.hpp")
    message(FATAL_ERROR "Workspace OpenCV 4.2 headers are missing")
  endif()
  set(CMAKE_NO_SYSTEM_FROM_IMPORTED ON)
  include_directories(BEFORE "${_cv42_headers}")
endif()

