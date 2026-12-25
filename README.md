# ros_detect · Jetson 农作物病害检测

ROS1 Noetic、Orbbec Gemini 335 与 TensorRT FP16。Jetson 恢复步骤见 [回档说明](JETSON_RESTORE.md)。模型和样例保存在独立离线包中，单独克隆仓库无法启动推理。

## Jetson 上的默认检测入口

在 `/home/nvidia/yolo_ws` 中运行 `./run-tomato.sh` 启动相机和 PlantVillage 12 类检测器，输入为 640×640。已有相机时加 `start_camera:=false`。切换原五类番茄模型时加 `pv12:=false`。启动脚本先核验所选模型文件，默认节点 `yolos_detector_trt_node` 使用 GPU。类别顺序见 [profiles](profiles)。

当前 [pv12_640.yaml](src/Gemini335/config/pv12_640.yaml) 的置信度和 NMS IoU 均为 0.30。检测区域为宽高各 20% 到 80% 的中心区域，多帧确认要求 5 帧内命中 3 次，框平滑系数为 0.30。要单独设定某个类别的阈值，取消 `class_conf_thresholds` 和对应类别行的注释，按类别名填写阈值后重启节点。未指定的类别沿用全局阈值。

小麦赤霉病分析使用 [独立入口](wheat_fhb/GUIDE.md) 和 [单独配置](wheat_fhb/class_conf.yaml)，移植自 [The Zhou Lab 的 Wheat_FHB_analytic_platform](https://github.com/The-Zhou-Lab/Wheat_FHB_analytic_platform)，保留[上游许可](wheat_fhb/LICENSE.upstream)。

[历史测试摘要](JETSON_TEST_RESULTS.json) 汇总了原机取流、图像回放、类别阈值测试和小麦样例结果。不同测试使用各自当时的参数，结果不能代表当前配置的实飞精度。以下内容为通用开发参考，Jetson 以回档说明为准。

## 环境

| 项目 | 版本 |
| --- | --- |
| 系统 | Ubuntu 22.04 (WSL2) |
| ROS | Noetic (`fishros2/ros:noetic-desktop-full`) |
| 相机 | Orbbec Gemini 335 |
| 相机 SDK | OrbbecSDK v2.8.7 |

## 目录结构

```
yolo/                      # catkin 工作空间根目录
├── src/
│   ├── Gemini335/         # gemini335_camera：ROS1 相机启动与图像流监测
│   └── OrbbecSDK_ROS1/    # 官方驱动，单独下载，不纳入版本管理
├── build/                 # 编译产物(不纳入版本管理)
└── devel/                 # 环境脚本(不纳入版本管理)
```

## 依赖与编译

在 Linux ROS1 Noetic 环境执行；使用 WSL 或 JetPack 6 时可在 Noetic 容器内编译和运行，容器需能访问相机 USB 设备。首次安装驱动时执行 `git clone`；已安装 `OrbbecSDK_ROS1` 时跳过该行。

```bash
source /opt/ros/noetic/setup.bash
cd ~/yolo
# 若容器内不是该仓库的所有者 home，改用 cd /home/ros/yolo
git clone -b v2-main https://github.com/orbbec/OrbbecSDK_ROS1.git src/OrbbecSDK_ROS1
rosdep install --from-paths src --ignore-src --rosdistro noetic -r -y
catkin_make -j4
source devel/setup.bash
```

驱动系统依赖和 udev 权限参见 [Orbbec ROS1 官方说明](https://github.com/orbbec/OrbbecSDK_ROS1/tree/v2-main)。WSL2 中先确认 `lsusb` 能看到相机；容器连接不通时分别检查 WSL 的 USB 附加和容器的设备访问权限。

## 启动与验收

```bash
roslaunch gemini335_camera camera.launch
```

相机启动配置在 [`src/Gemini335/config/camera_streams.yaml`](src/Gemini335/config/camera_streams.yaml)。默认开启 RGB 和深度，深度对齐到 RGB，关闭左右红外、IMU 和点云；各路 `*_width`、`*_height`、`*_fps` 为 `0` 时由 SDK 选择。指定规格时，填写设备支持的宽、高、帧率组合，修改后重启 launch。只跑 YOLO 时可以设置 `enable_depth: false`、`depth_registration: false`，保留 `enable_color: true`。若开启深度对齐，输出的配准深度分辨率会匹配 RGB，`depth_width` 和 `depth_height` 设置的是对齐前的采集规格。

`camera.launch` 和 `yolo.launch` 都可用 `camera_config:=/绝对路径/camera_streams.yaml` 选择配置。单独启动时，显式传给 `camera.launch` 的 `color_width:=...`、`enable_depth:=...` 等旧参数优先于 YAML。`serial_number` 或 `usb_port` 可指定相机；`camera_name` 可改命名空间。开发时可用 `start_camera:=false` 监测外部图像流，依靠 `color_topic` / `depth_topic` 重映射；无需健康监测时，用 `monitor_streams:=false` 避免额外订阅图像。

另开终端并加载同一个工作空间后检查：

```bash
rostopic hz /camera/color/image_raw
rostopic hz /camera/depth/image_raw
rostopic echo -n 1 /camera/color/camera_info
rostopic echo -n 1 /camera/depth/camera_info
rostopic echo -n 1 /camera/gemini335_camera_node/stream_status
```

图像与标定由 `orbbec_camera` 发布；相机监测节点订阅图像并发布 `diagnostic_msgs/DiagnosticArray`，不复制发布图像。诊断初始为 `WARN`，启动宽限后仍无帧为 `ERROR`，收帧为 `OK`，曾收到帧而超时为 `STALE`。超时与宽限可通过 `monitor_config` 指定的 ROS1 私有参数 YAML 调整。

无需相机的测试：

```bash
catkin_make run_tests_gemini335_camera
catkin_test_results build/test_results/gemini335_camera
```

## YOLO11 C++ 检测

该节点将 [ros2_yolos_cpp](https://github.com/DDerer/ros2_yolos_cpp) 的检测适配层和 ROS 节点移植至 ROS1，直接调用相同的 YOLOs-CPP 推理库和 ONNX Runtime；不依赖 ROS2。只移植目标检测，不将上游基于固定平面假设的距离输出当作 Gemini 335 的实测距离。

在 Noetic 构建环境中安装 `cv_bridge`、`image_transport`、`vision_msgs` 和 OpenCV 开发包。若 Noetic 的软件源没有 `vision_msgs`，可把 ROS1 源码放到同一工作空间（与 `Gemini335` 同级）：

```bash
# 已安装 vision_msgs 时跳过此行
git clone -b noetic-devel https://github.com/ros-perception/vision_msgs.git src/vision_msgs
python3 src/Gemini335/scripts/setup_yolo_deps.py --prefix .yolo-deps
catkin_make -j4 -DBUILD_GEMINI335_YOLO=ON \
  -DYOLOS_CPP_ROOT="$PWD/.yolo-deps/YOLOs-CPP" \
  -DONNXRUNTIME_ROOT="$PWD/.yolo-deps/onnxruntime"
source devel/setup.bash
```

依赖脚本固定 YOLOs-CPP 提交、ONNX Runtime CPU 1.20.1 及归档校验和；支持 Linux x86_64/aarch64。默认 CPU；如需 `use_gpu: true`，必须改用与目标系统 CUDA/cuDNN 兼容的 ONNX Runtime GPU C++ 发行版。CMake 不联网下载依赖；只使用相机可保留 `BUILD_GEMINI335_YOLO=OFF`。

在已安装 PyTorch、Ultralytics 和 ONNX 的训练/导出环境（建议独立 Python 环境）中，从可信本地权重导出：

```bash
python src/Gemini335/scripts/export_yolo.py src/Gemini335/best.pt
```

脚本生成 batch=1、FP32、未内置 NMS 的 `best.onnx` 与按类别 ID 排列的 `best.names`。将模型放到检测进程可访问的位置。以绝对路径启动：

```bash
roslaunch gemini335_camera yolo.launch tensorrt:=false model_path:="$PWD/src/Gemini335/best.onnx" \
  labels_path:="$PWD/src/Gemini335/best.names"
```

默认启动 Gemini 335 并订阅 `/camera/color/image_raw`；已启动相机或重放 rosbag 时加 `start_camera:=false image_topic:=/你的RGB话题`。`labels_path` 可省略，此时优先从 ONNX 元数据读取类别名称。修改 `config/yolo.yaml` 或用 `config:=` 传入自己的 YAML 配置版本（`v11` 或 `v8`）、置信度阈值、NMS 和输出选项。当前只接受标准检测头：固定尺寸、单张、FP32、无内置 NMS。

| 接口 | 用途 |
| --- | --- |
| `/yolos_detector/detections` | `vision_msgs/Detection2DArray`；按原图像素表示框中心和宽高，带类别 ID、置信度和原图时间戳；无目标时为空数组 |
| `/yolos_detector/image_annotated` | 可选标注图，有订阅者时绘制；模型或标签提供类别名时优先显示名称 |
| `/yolos_detector/detect` | 对最近一帧按需推理。`continuous: false` 时仅在调用服务后推理。无新鲜图像时 `success: false`，有图但无目标时返回成功和空数组 |
| `/yolos_detector/class_names` | 参数服务器中的类别名称数组（存在标签或元数据时） |

检测框默认开启时序平滑。`config/yolo.yaml` 的 `box_smoothing_alpha` 是当前框的权重（越小越稳、移动时滞后越大），`box_match_iou` 是同类别框的跨帧匹配阈值，`box_track_max_gap_sec` 是关联历史的有效期。需要原始框时设置 `box_smoothing_enabled: false` 并重启节点。只平滑框坐标，类别和置信度保持当前帧结果；漏检帧不会发布旧框，按需重复检测同一帧也不会重复推进平滑状态。

### 自定义 YOLO 识别区域（ROI）

在 `src/Gemini335/config/yolo.yaml` 中把 `roi.enabled` 改为 `true`，填写 `x_min`、`y_min`、`x_max`、`y_max` 后重启检测节点。四个值都是原图比例（0～1），原点在左上；例如 `0.2, 0.2, 0.8, 0.8` 表示中央区域。也可用 `config:=/绝对路径/my_yolo.yaml` 按场景切换。节点在推理前裁剪图像，连续和 `~detect` 按需推理均使用同一区域；检测框仍为原图坐标。启用标注图并订阅 `~image_annotated` 时，原图上的橙色边框表示识别区域。区域操作不改变相机图像或 ONNX 输入尺寸；模型仍按原尺寸推理。

检测集成测试不需要真实相机或训练权重。用 Python 3 运行 `src/Gemini335/test/generate_yolo_fixture.py` 生成测试模型（不需要安装机器学习库），然后重新配置 `catkin_make -DYOLO_TEST_MODEL=/绝对路径/yolo_fixture.onnx`，再运行 `catkin_make run_tests_gemini335_camera`。

## 许可

相机启动和监测代码为 MIT。移植的 YOLO 代码保留上游署名，采用 AGPL-3.0（`src/Gemini335/LICENSE.yolo`）；第三方库与模型各有其许可。
