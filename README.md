# ros_detect · Jetson YOLO 检测节点接入指南

在 ROS1 Noetic 下，`/yolos_detector` 接收彩色图像，用 TensorRT FP16 在 Jetson GPU 上检测病害。**连续获取检测框请订阅 `/yolos_detector/detections`，只查一次请调用 `/yolos_detector/detect`，查看画面请订阅 `/yolos_detector/image_annotated`。**

[启动与联调](#启动与联调) · [接口速查](#接口速查) · [读取检测框](#读取检测框) · [服务调用](#服务调用) · [Python 示例](#python-示例) · [类别和阈值](#类别和阈值) · [排查问题](#排查问题) · [恢复 Jetson](JETSON_RESTORE.md)

## 启动与联调

以下命令适用于已部署的 Jetson。新机器需先按[恢复说明](JETSON_RESTORE.md)准备编译环境、模型和引擎。模型保存在独立离线包里。只接收结果的客户端无需安装 TensorRT 或复制模型。

**每个新终端先加载 ROS 工作空间。** 在其他电脑上联调时，改用本机已编译的工作空间路径，连接同一 ROS Master，并确保两台机器能相互访问各自通告的地址。

```bash
source /opt/ros/noetic/setup.bash
source /home/nvidia/yolo_ws/devel/setup.bash
rosnode info /yolos_detector
```

**如果上面的命令能列出检测节点，直接接收结果，无需再次启动。** 如果还没启动，在 Jetson 的终端 A 执行以下命令，并保持终端打开。启动脚本会校验模型文件，再启动 Gemini 335 和检测器。

```bash
cd /home/nvidia/yolo_ws
./run-tomato.sh
```

按实际情况选择一条启动命令，避免多个进程占用同一相机或使用相同节点名。

| 场景 | 在工作空间根目录执行 |
| --- | --- |
| 已有相机发布默认彩色图 | `./run-tomato.sh start_camera:=false` |
| 使用其他相机或回放话题 | `./run-tomato.sh start_camera:=false image_topic:=/uav/rgb/image_raw` |
| 调试单张图片，关闭多帧确认 | `./run-tomato.sh start_camera:=false image_topic:=/test/image multiframe:=false` |
| 切换原五类番茄模型 | `./run-tomato.sh pv12:=false` |

**终端 B 检查输出。** 先加载环境。前两条命令查看当前类别和一帧结果，最后一条打开标注图。按需模式下，先订阅输出，再从另一终端调用服务。

```bash
rosparam get /yolos_detector/class_names
rostopic echo -n 1 /yolos_detector/detections
rqt_image_view /yolos_detector/image_annotated
```

## 接口速查

下表采用 [yolo.launch](src/Gemini335/launch/yolo.launch) 的默认命名空间。节点所属包为 `gemini335_camera`，默认可执行文件为 `yolos_detector_trt_node`。程序里的 `~` 表示节点私有命名空间。若使用命名空间或重映射，以 `rosnode info` 列出的实际名称为准。

| 方向 | 默认名称 | ROS1 类型 | 使用方式 |
| --- | --- | --- | --- |
| 订阅 | `/camera/color/image_raw` | `sensor_msgs/Image` | 相机提供的彩色图，默认使用 raw 传输。可用 `image_topic:=` 改名 |
| 发布 | `/yolos_detector/detections` | `vision_msgs/Detection2DArray` | 每次成功推理发布一条消息，可包含零个或多个框 |
| 发布 | `/yolos_detector/image_annotated` | `sensor_msgs/Image` | 原分辨率 `bgr8` 图。启用 `publish_annotated` 且有订阅者时才绘制并发布 |
| 服务 | `/yolos_detector/detect` | `gemini335_camera/DetectImage` | 空请求，对最近收到的有效帧执行推理 |
| 参数 | `/yolos_detector/class_names` | 字符串数组 | 用 `rosparam get` 或 `rospy.get_param` 读取。模型提供标签时存在，按类别 ID 索引 |

用以下命令核对本机安装的消息和服务定义。

```bash
rostopic type /yolos_detector/detections
rosmsg show vision_msgs/Detection2DArray
rosservice type /yolos_detector/detect
rossrv show gemini335_camera/DetectImage
```

## 读取检测框

收到 `vision_msgs/Detection2DArray` 后遍历 `msg.detections`。下表中的 `d` 是其中一个 `vision_msgs/Detection2D`。节点为每个框写入一个分类结果。

| 字段 | 含义 |
| --- | --- |
| `msg.header.stamp`、`msg.header.frame_id` | 输入图像的时间戳和坐标系，可用于匹配原图 |
| `d.results[0].id` | 从 0 开始的类别 ID。同类目标可共用此值，不能用它跨帧追踪个体 |
| `d.results[0].score` | 当前帧置信度，范围 0～1 |
| `d.bbox.center.x`、`d.bbox.center.y` | 框中心 `(cx, cy)`，单位为原图像素，左上角为原点，向右为 x 正方向，向下为 y 正方向 |
| `d.bbox.size_x`、`d.bbox.size_y` | 框宽 `w` 和框高 `h`，单位为原图像素 |

左上角为 `(cx - w/2, cy - h/2)`，右下角为 `(cx + w/2, cy + h/2)`。例如原图 1280×720，中心为 (640, 360)，宽高为 (120, 80)，两角就是 (580, 320) 和 (700, 400)。**即使启用了 ROI，输出也已经换回原图坐标。无需再加裁剪偏移或按 640×640 缩放。**

节点只提供二维框。`results[0].pose` 未估计三维位置，不能据此读出距离或飞行坐标。若需要测距，应另行匹配对齐的深度图与相机内参。

## 服务调用

```bash
rosservice call /yolos_detector/detect "{}"
```

[DetectImage.srv](src/Gemini335/srv/DetectImage.srv) 的请求为空。服务直接使用节点缓存的最新图像。要检测指定图片，先将其作为 `sensor_msgs/Image` 发布到配置的输入话题，等待节点收到后再调用。

```text
---
bool success
string message
vision_msgs/Detection2DArray detections
```

| `success` | `message` | 客户端处理 |
| --- | --- | --- |
| `true` | `OK` | 遍历 `resp.detections.detections` 获取目标 |
| `true` | `No target detected` | 推理成功，本帧没有通过筛选的框，数组为空 |
| `false` | `No fresh image available` | 尚未收到有效图像，或距节点上次收图已超过默认 2 秒，检查输入流 |
| `false` | 其他错误信息 | 本次处理失败，记录 `message` 并检查节点日志 |

- **连续模式**默认开启。节点收到图像就推理。调用服务会对缓存帧再次运行检测，并沿用多帧确认规则。反复调用同一帧不会增加确认次数。
- **按需模式**在所用 YAML 中设置 `continuous: false` 后重启。节点只缓存图像，收到请求才推理，不要求多帧确认。若还需要未经平滑的框，同时设置 `box_smoothing_enabled: false`。
- 两种模式下服务推理成功都会发布检测话题。需要统计帧数时避免将服务响应和同帧话题重复计数。持续取结果优先使用订阅，避免轮询服务。

## Python 示例

下面的脚本可以持续订阅，也可以只调用一次服务。保存为 `yolo_client.py`，在已加载 ROS 环境的终端执行 `python3 yolo_client.py`。需要单次检测时执行 `python3 yolo_client.py --once`。示例采用 ROS1 Noetic 的消息字段。

```python
#!/usr/bin/env python3
import sys

import rospy
from vision_msgs.msg import Detection2DArray


def show(msg, names):
    if not msg.detections:
        rospy.loginfo_throttle(2.0, "No confirmed target")
        return
    for d in msg.detections:
        if not d.results:
            continue
        result = d.results[0]
        i = result.id
        label = names[i] if 0 <= i < len(names) else str(i)
        b = d.bbox
        rospy.loginfo(
            "t=%.6f id=%d label=%s score=%.3f center=(%.1f,%.1f) size=(%.1f,%.1f)",
            msg.header.stamp.to_sec(), i, label, result.score,
            b.center.x, b.center.y, b.size_x, b.size_y,
        )


def main():
    rospy.init_node("yolo_client", anonymous=True)
    ns = rospy.get_param("~detector", "/yolos_detector").rstrip("/")
    if "--once" in rospy.myargv()[1:]:
        from gemini335_camera.srv import DetectImage
        service = ns + "/detect"
        rospy.wait_for_service(service, timeout=5.0)
        response = rospy.ServiceProxy(service, DetectImage)()
        if not response.success:
            rospy.logerr("Detection failed: %s", response.message)
            return 1
        show(response.detections, rospy.get_param(ns + "/class_names", []))
    else:
        names = rospy.get_param(ns + "/class_names", [])
        rospy.Subscriber(ns + "/detections", Detection2DArray, show,
                         callback_args=names, queue_size=1)
        rospy.spin()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (rospy.ROSException, rospy.ServiceException) as exc:
        rospy.logerr("ROS error: %s", exc)
        sys.exit(1)
```

若节点位于 `/uav1/yolos_detector`，可加参数 `_detector:=/uav1/yolos_detector`。订阅示例在启动时读取一次类别表，建议先启动检测器。切换模型后请重启客户端，未加载标签时显示数字 ID。

## 类别和阈值

默认模型为 [PlantVillage 12 类](profiles/pv12-640.names)，输入 640×640。下面的 ID 只适用于这套模型。切换模型后按 `/yolos_detector/class_names` 的实际顺序解码。

| ID | 配置中使用的标签 | 中文含义 |
| --- | --- | --- |
| 0 | `tomato_bacterial_spot` | 番茄细菌性斑点病 |
| 1 | `tomato_early_blight` | 番茄早疫病 |
| 2 | `tomato_late_blight` | 番茄晚疫病 |
| 3 | `tomato_leaf_mold` | 番茄叶霉病 |
| 4 | `tomato_septoria_leaf_spot` | 番茄斑枯病 |
| 5 | `tomato_spider_mite_damage` | 番茄叶螨危害 |
| 6 | `tomato_target_spot` | 番茄靶斑病 |
| 7 | `tomato_yellow_leaf_curl_virus` | 番茄黄化曲叶病毒病 |
| 8 | `tomato_mosaic_virus` | 番茄花叶病毒病 |
| 9 | `potato_early_blight` | 马铃薯早疫病 |
| 10 | `potato_late_blight` | 马铃薯晚疫病 |
| 11 | `strawberry_leaf_scorch` | 草莓叶焦病 |

默认配置见 [pv12_640.yaml](src/Gemini335/config/pv12_640.yaml)。全局置信度和 NMS IoU 均为 0.30。连续模式要求同类框在最近 5 帧命中至少 3 次，且当前帧命中。平滑系数为 0.30，未命中时不补发旧框。默认只检测宽高各 20%～80% 的中心区域，标注图上的橙色矩形表示这个区域。

临时调整全局阈值可在启动命令后加 `confidence:=0.50`。若只想提高番茄叶霉病的阈值，在使用的 YAML 中启用以下配置，其他类别保持全局阈值。下列数值仅作示例，默认配置未启用分类别覆盖。

```yaml
class_conf_thresholds:
  tomato_leaf_mold: 0.75
```

标签需与当前模型完全一致，阈值需为 0～1 的数字。**节点在启动时读取配置。** 可复制默认 YAML 后修改，用 `./run-tomato.sh config:=/绝对路径/my_yolo.yaml` 加载。若与相机一起启动，重启整套 launch 会中断相机，请先与其他使用者协调。

## 排查问题

| 现象 | 先检查什么 |
| --- | --- |
| 找不到节点或服务 | 用 `rosnode list` 和 `rosservice list` 检查 ROS Master、命名空间和启动日志。默认节点名是 `yolos_detector`，注意 `yolos` 中的 `s` |
| 有话题但一直收不到消息 | 用 `rostopic hz /camera/color/image_raw` 检查实际输入频率，再用 `rosparam get /yolos_detector/continuous` 确认是否只在调用服务时推理 |
| 能收到消息，但 `detections: []` | 检查目标是否在橙框内、置信度和多帧确认条件。静态测试可用 `multiframe:=false`，勿将空数组当作通信故障 |
| 能收到框，看不到标注图 | 检查 `/yolos_detector/publish_annotated`，先打开图像订阅，再提供新帧或调用服务 |
| 无法导入消息或服务 | 订阅需 ROS1 `vision_msgs`。调用服务还需编译生成的 `gemini335_camera.srv`。确认客户端加载了正确的 `devel/setup.bash`，能用 `rossrv show gemini335_camera/DetectImage` 查看定义 |

接口实现可对照[检测节点源码](src/Gemini335/src/nodes/yolos_detector_node.cpp)和[接口测试](src/Gemini335/test/test_yolo_detection.py)。

## 其他入口与开发资料

小麦赤霉病分析使用 [独立入口](wheat_fhb/GUIDE.md) 和 [单独配置](wheat_fhb/class_conf.yaml)，移植自 [The Zhou Lab 的 Wheat_FHB_analytic_platform](https://github.com/The-Zhou-Lab/Wheat_FHB_analytic_platform)，保留[上游许可](wheat_fhb/LICENSE.upstream)。

[历史测试摘要](JETSON_TEST_RESULTS.json) 汇总了原机取流、图像回放、类别阈值测试和小麦样例结果。不同测试使用各自当时的参数，结果不能代表当前配置的实飞精度。以下内容为通用开发参考，Jetson 以回档说明为准。

<details>
<summary>展开查看通用开发环境、相机配置和 ONNX Runtime 编译步骤</summary>

## 通用开发环境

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

另开终端并加载同一个工作空间后检查相机。最后一条诊断命令需要启用 `monitor_streams`，使用 `yolo.launch` 时该选项默认关闭。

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

## YOLO11 C++ 检测（可选 ONNX Runtime 后端）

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

依赖脚本固定 YOLOs-CPP 提交、ONNX Runtime CPU 1.20.1 及归档校验和；支持 Linux x86_64/aarch64。此后端默认使用 CPU。如需 `use_gpu: true`，必须改用与目标系统 CUDA/cuDNN 兼容的 ONNX Runtime GPU C++ 发行版。CMake 不联网下载依赖；只使用相机可保留 `BUILD_GEMINI335_YOLO=OFF`。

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

检测框默认开启时序平滑。`config/yolo.yaml` 的 `box_smoothing_alpha` 是当前框的权重（越小越稳、移动时滞后越大），`box_match_iou` 是同类别框的跨帧匹配阈值，`box_track_max_gap_sec` 是关联历史的有效期。需要原始框时设置 `box_smoothing_enabled: false` 并重启节点。只平滑框坐标，类别和置信度保持当前帧结果；漏检帧不会发布旧框，按需重复检测同一帧也不会重复推进平滑状态。

### 自定义 YOLO 识别区域（ROI）

在 `src/Gemini335/config/yolo.yaml` 中把 `roi.enabled` 改为 `true`，填写 `x_min`、`y_min`、`x_max`、`y_max` 后重启检测节点。四个值都是原图比例（0～1），原点在左上；例如 `0.2, 0.2, 0.8, 0.8` 表示中央区域。也可用 `config:=/绝对路径/my_yolo.yaml` 按场景切换。节点在推理前裁剪图像，连续和 `~detect` 按需推理均使用同一区域；检测框仍为原图坐标。启用标注图并订阅 `~image_annotated` 时，原图上的橙色边框表示识别区域。区域操作不改变相机图像或 ONNX 输入尺寸；模型仍按原尺寸推理。

检测集成测试不需要真实相机或训练权重。用 Python 3 运行 `src/Gemini335/test/generate_yolo_fixture.py` 生成测试模型（不需要安装机器学习库），然后重新配置 `catkin_make -DYOLO_TEST_MODEL=/绝对路径/yolo_fixture.onnx`，再运行 `catkin_make run_tests_gemini335_camera`。

</details>

## 许可

相机启动和监测代码为 MIT。移植的 YOLO 代码保留上游署名，采用 AGPL-3.0（`src/Gemini335/LICENSE.yolo`）；第三方库与模型各有其许可。
