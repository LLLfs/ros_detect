# Jetson ROS1 工作空间恢复说明

存档标签为 `jetson-yolo-class-conf-20261225`。原机使用 Ubuntu 20.04 ARM64、JetPack 5.1.6、ROS Noetic、CUDA 11.4 和 TensorRT 8.5.2。默认模型为 PlantVillage 12 类 YOLO11n，输入 640×640。

## 恢复范围

保留工程源码、实际使用的构建脚本、头文件优先级配置和 SDK 相对软链接。下表固定三个外部仓库的版本。开发包按 SHA256SUMS 核验后重新提取。需要原机已有的系统依赖和 OpenCV 4.2.0 ARM64 运行库。归档不含编译产物、模型、开发包二进制、系统环境或其他工作空间。

| 位置 | 提交 |
|---|---|
| /home/nvidia/OrbbecSDK_ROS1 | 3be4b7f0c2eed8c2537d8980442e47f70e2a9931 |
| src/vision_msgs | 0c916da414830456bd7d011af08ba150d1dc5627 |
| src/backward_ros | 36f68aa00e17b20d26da955ce0feb5536cb7cf6b |

## 需要回档时

先将旧工程另行保留。构建脚本固定使用 `/home/nvidia/yolo_ws`。下列步骤只用于该路径空缺、同级 SDK 仍为上表版本的情况。缺失 SDK 时可从 https://github.com/orbbec/OrbbecSDK_ROS1.git 的 v2.10.6 单独恢复。请勿在其他工作空间运行编译脚本。

```bash
(
set -eo pipefail
cd /home/nvidia
test ! -e yolo_ws && test ! -L yolo_ws || exit 1
test "$(git -C OrbbecSDK_ROS1 rev-parse HEAD)" = 3be4b7f0c2eed8c2537d8980442e47f70e2a9931
git clone --branch jetson-yolo-class-conf-20261225 https://github.com/LLLfs/ros_detect.git yolo_ws
cd yolo_ws
git clone --depth 1 -b 0.0.2 https://github.com/ros-perception/vision_msgs.git src/vision_msgs
git clone --depth 1 -b 0.1.7 https://github.com/pal-robotics/backward_ros.git src/backward_ros
test "$(git -C src/vision_msgs rev-parse HEAD)" = 0c916da414830456bd7d011af08ba150d1dc5627
test "$(git -C src/backward_ros rev-parse HEAD)" = 36f68aa00e17b20d26da955ce0feb5536cb7cf6b
root="$PWD/.yolo-deps/opencv-4.2"
mkdir -p "$root"/{archives,tmp,home,ros-home/log,prefix}
cd "$root/archives"
while read -r hash deb; do
  curl -fsSL --retry 3 "https://ports.ubuntu.com/ubuntu-ports/pool/universe/o/opencv/$deb" -o "$deb"
done < ../SHA256SUMS
sha256sum -c ../SHA256SUMS
for f in *.deb; do
  dpkg-deb --fsys-tarfile "$f" | tar -C "$root/prefix" --no-same-owner --no-same-permissions --exclude='./usr/share' --exclude='*.so' --exclude='*.a' --exclude='./usr/bin' -xf -
done
for lib in /usr/lib/aarch64-linux-gnu/libopencv_*.so.4.2.0; do
  test -f "$lib"
  ln -s "$lib" "$root/prefix/usr/lib/aarch64-linux-gnu/"
done
cd /home/nvidia/yolo_ws
python3 src/Gemini335/scripts/setup_yolo_deps.py --prefix .yolo-deps --archives .yolo-deps/archives
bash .yolo-deps/build-gpu.sh
)
```

如果 Ubuntu 镜像不可用，可以从保留的原机 archives 目录复制同名文件，再从校验步骤继续。编译成功后在新终端执行 `source /home/nvidia/yolo_ws/devel/setup.bash`，再运行 `roslaunch --nodes gemini335_camera camera.launch` 检查节点列表。

## 恢复权重与引擎

将单独保存的 `jetson-yolo-20261225-models.tar.gz` 放到新工作空间根目录，确认没有同名旧模型后执行以下命令。校验失败请停止恢复。

```bash
(
set -eo pipefail
cd /home/nvidia/yolo_ws
sha256sum -c OFFLINE_PACKAGE.sha256
tar -xzkf jetson-yolo-20261225-models.tar.gz
sha256sum -c JETSON_MODEL_SHA256SUMS
./run-tomato.sh
)
```

引擎与设备和软件环境相关。若环境改变而导致 YOLO 引擎无法加载，在目标 Jetson 上运行 `bash .yolo-deps/build-engine.sh pv12-640`。脚本还支持 `pv12-ms`、`pv12-competition` 和 `tomato-uav`，仅重建所选引擎并更新其 model.sha256。重建后的摘要可能与存档不同。启动与分类别阈值设置见 [README](README.md)。

## 可选的小麦分析

模型包包含上游 v1.15 源码、模型、样例及部分 ARM64 Python 3.8 依赖。需要原机已有的 CUDA 版 PyTorch、TensorRT、OpenCV、NumPy 等运行环境。在兼容原机引擎的环境下，进入 `/home/nvidia/yolo_ws/wheat_fhb` 后执行以下命令。

```bash
python3 -m pip install --no-index --no-deps --target ./deps wheels/*.whl
./run.sh
```

实时检测和离线分级见 [小麦使用说明](wheat_fhb/GUIDE.md)。历史测试记录见 [测试摘要](JETSON_TEST_RESULTS.json)。本次存档未在空白系统上重新编译和实飞验证。
